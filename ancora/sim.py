"""Forward-only spring-mass simulation of many twins at once.

Why not PhysTwin's own class: it stores all 667 substeps plus gradients for training.
We only need predictions, so we keep two states and swap them. The physics kernels
(springs, drag, gravity, ground contact) are imported from PhysTwin unchanged, so a twin
behaves the same here as there. Batching = put every twin's points in one big array with
no springs between twins, so one GPU launch advances them all.

Units are PhysTwin's: each point has mass 1, spring force = Y * (length/rest - 1).
"""
from dataclasses import dataclass

import numpy as np
import torch
import warp as wp

from qqtt.model.diff_simulator.spring_mass_warp import (
    eval_springs,
    integrate_ground_collision,
    set_control_points,
    update_vel_from_force,
)


########################################################################################################################
#                                                   Twin Description                                                   #
# ==================================================================================================================== #
#              One object and the hand that moves it. Spring indices >= len(points) refer to hand points               #
########################################################################################################################
@dataclass
class Twin:
    """One object plus the hand that moves it. Spring indices >= len(points) are hand points."""
    points: np.ndarray       # (N,3)
    springs: np.ndarray      # (S,2)
    rest: np.ndarray         # (S,)
    spring_Y: np.ndarray     # (S,)
    n_controllers: int


########################################################################################################################
#                                            Batched Spring-Mass Simulation                                            #
# ==================================================================================================================== #
#          All twins go into one big array with no springs between them, so one GPU launch advances them all           #
#          The physics kernels are PhysTwin's, unchanged. Only two states are kept: no gradients, no history           #
#             One frame is 667 substeps of 5e-5 s, recorded once as a CUDA graph and replayed every frame              #
########################################################################################################################
class BatchedSim:
    def __init__(self, twins, drag_damping, dashpot_damping, collide_elas, collide_fric,
                 dt=5e-5, substeps=667, reverse_z=True, device="cuda:0"):
        self.device, self.substeps, self.dt = device, substeps, dt
        self.sizes = [len(t.points) for t in twins]
        self.offsets = np.cumsum([0] + self.sizes)
        self.n = int(self.offsets[-1])
        self.nc = twins[0].n_controllers
        assert all(t.n_controllers == self.nc for t in twins)
        springs = []
        for b, t in enumerate(twins):
            s = t.springs.astype(np.int64).copy()
            hand = s >= len(t.points)
            s[~hand] += self.offsets[b]
            s[hand] += self.n + b * self.nc - len(t.points)  # hands of all twins come last
            springs.append(s)
        arr = lambda x, ty: wp.array(x, dtype=ty, device=device)
        self.springs = arr(np.concatenate(springs).astype(np.int32), wp.vec2i)
        self.rest = arr(np.concatenate([t.rest for t in twins]), wp.float32)
        self.n_springs = self.springs.shape[0]
        self.log_Y = arr(np.log(np.concatenate([t.spring_Y for t in twins])).astype(np.float32), wp.float32)
        self.x0 = arr(np.concatenate([t.points for t in twins]).astype(np.float32), wp.vec3)
        self.mass = wp.ones(self.n, dtype=wp.float32, device=device)
        self.elas, self.fric = arr([collide_elas], wp.float32), arr([collide_fric], wp.float32)
        self.drag, self.dashpot = float(drag_damping), float(dashpot_damping)
        self.sign = -1.0 if reverse_z else 1.0
        self.x = [wp.zeros(self.n, dtype=wp.vec3, device=device) for _ in range(2)]
        self.v = [wp.zeros(self.n, dtype=wp.vec3, device=device) for _ in range(2)]
        self.v_mid = wp.zeros(self.n, dtype=wp.vec3, device=device)
        self.f = wp.zeros(self.n, dtype=wp.vec3, device=device)
        nc = max(1, self.nc * len(twins))
        self.c_from = wp.zeros(nc, dtype=wp.vec3, device=device)
        self.c_to = wp.zeros(nc, dtype=wp.vec3, device=device)
        self.c_x = wp.zeros(nc, dtype=wp.vec3, device=device)
        self.c_v = wp.zeros(nc, dtype=wp.vec3, device=device)  # PhysTwin leaves this at zero too
        with wp.ScopedCapture(device=device) as cap:
            self._frame()
        self.graph = cap.graph

    def _frame(self):
        for i in range(self.substeps):
            a, b = i % 2, (i + 1) % 2
            self.f.zero_()
            wp.launch(set_control_points, dim=self.c_x.shape[0],
                      inputs=[self.substeps, self.c_from, self.c_to, i], outputs=[self.c_x], device=self.device)
            wp.launch(eval_springs, dim=self.n_springs,
                      inputs=[self.x[a], self.v[a], self.c_x, self.c_v, self.n, self.springs, self.rest,
                              self.log_Y, self.dashpot, 0.0, 1e5], outputs=[self.f], device=self.device)
            wp.launch(update_vel_from_force, dim=self.n,
                      inputs=[self.v[a], self.f, self.mass, self.dt, self.drag, self.sign],
                      outputs=[self.v_mid], device=self.device)
            wp.launch(integrate_ground_collision, dim=self.n,
                      inputs=[self.x[a], self.v_mid, self.elas, self.fric, self.dt, self.sign],
                      outputs=[self.x[b], self.v[b]], device=self.device)
        if self.substeps % 2 == 1:
            wp.copy(self.x[0], self.x[1])
            wp.copy(self.v[0], self.v[1])

    def rollout(self, controllers):
        """controllers: (B,T,C,3). Returns a list of B arrays (T, N_b, 3) on the CPU."""
        c = torch.as_tensor(np.asarray(controllers), dtype=torch.float32, device=self.device)
        B, T, C, _ = c.shape
        assert B == len(self.sizes) and C == self.nc
        c = c.permute(1, 0, 2, 3).reshape(T, B * C, 3).contiguous()
        wp.copy(self.x[0], self.x0)
        self.v[0].zero_()
        out = torch.empty((T, self.n, 3), device=self.device)
        out[0] = wp.to_torch(self.x[0])
        for t in range(1, T):
            wp.copy(self.c_from, wp.from_torch(c[t - 1].contiguous(), dtype=wp.vec3))
            wp.copy(self.c_to, wp.from_torch(c[t].contiguous(), dtype=wp.vec3))
            wp.capture_launch(self.graph)
            out[t] = wp.to_torch(self.x[0])
        out = out.cpu().numpy()
        return [out[:, self.offsets[b]:self.offsets[b + 1]] for b in range(B)]
