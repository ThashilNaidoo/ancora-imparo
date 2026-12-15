"""GPU depth images of many point sets from one camera, sensor noise, and view distance."""
import numpy as np
import torch

from . import camera


########################################################################################################################
#                                                   GPU Depth Camera                                                   #
# ==================================================================================================================== #
#        Same z-buffer of discs as camera.splat, run on the GPU for many point sets (a test checks they agree)         #
#               Pixels behind the occluder read 0. roi crops the image to the window the object moves in               #
########################################################################################################################
class Camera:
    """Depth camera on the GPU. `splat` gives the same image as camera.splat (tested)."""
    def __init__(self, K, w2c, wh, occluder=None, scale=0.5, radius=0.004, ref_depth=0.7, device="cuda:0",
                 roi=None):
        self.K = np.asarray(K, float).copy()
        self.K[:2] *= scale
        self.w2c, self.wh, self.device = np.asarray(w2c, float), (int(wh[0] * scale), int(wh[1] * scale)), device
        if roi is not None:                      # (u0, v0, u1, v1): keep only this pixel window
            self.K[0, 2] -= roi[0]
            self.K[1, 2] -= roi[1]
            self.wh = (roi[2] - roi[0], roi[3] - roi[1])
        r = max(1, int(np.ceil(self.K[0, 0] * radius / ref_depth)))
        self.disc = r
        self.offs = torch.tensor([(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                                  if dx * dx + dy * dy <= r * r], device=device)
        self._K = torch.tensor(self.K, device=device, dtype=torch.float64)
        self._E = torch.tensor(self.w2c, device=device, dtype=torch.float64)
        m = np.zeros((self.wh[1], self.wh[0]), bool) if occluder is None else \
            camera.rectangle_mask(occluder, self.K, self.w2c, self.wh)
        self.blocked = torch.tensor(m, device=device)

    def depth(self, points, occlude=True):
        """(H,W) depth in metres; 0 where nothing is seen (or the screen is in front)."""
        W, H = self.wh
        p = torch.as_tensor(np.asarray(points), device=self.device, dtype=torch.float64)
        X = p @ self._E[:3, :3].T + self._E[:3, 3]
        uvw = X @ self._K.T
        px = torch.round(uvw[:, :2] / uvw[:, 2:3]).long()
        px = (px[:, None] + self.offs[None]).reshape(-1, 2)
        z = X[:, 2].repeat_interleave(len(self.offs))
        ok = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H) & (z > 0)
        img = torch.full((H * W,), float("inf"), device=self.device, dtype=torch.float64)
        img.scatter_reduce_(0, (px[ok, 1] * W + px[ok, 0]), z[ok], "amin")
        img = torch.where(torch.isinf(img), 0.0, img).reshape(H, W).float()
        return torch.where(self.blocked, 0.0, img) if occlude else img


########################################################################################################################
#                                                     Sensor Noise                                                     #
# ==================================================================================================================== #
#               2 mm Gaussian depth error and 5% missing pixels. These values are assumed, not measured                #
########################################################################################################################
def add_noise(depth, rng, sigma=0.002, dropout=0.05):
    """Depth sensor noise: Gaussian error (2 mm) and missing pixels (5%). ASSUMED values.
    rng: a numpy Generator, or a torch.Generator on the image's device (much faster for many images)."""
    if isinstance(rng, torch.Generator):
        n = sigma * torch.randn(depth.shape, generator=rng, device=depth.device, dtype=depth.dtype)
        keep = torch.rand(depth.shape, generator=rng, device=depth.device) >= dropout
    else:
        n = torch.as_tensor(rng.normal(0, sigma, tuple(depth.shape)), device=depth.device, dtype=depth.dtype)
        keep = torch.as_tensor(rng.random(tuple(depth.shape)) >= dropout, device=depth.device)
    return torch.where((depth > 0) & keep, depth + n, torch.zeros_like(depth))


########################################################################################################################
#                                                View Distance (Eq. 1)                                                 #
# ==================================================================================================================== #
#              Mean depth difference over pixels where either image sees the object, each capped at 3 cm               #
#               A pixel that only one image sees costs the full 3 cm, so a missing or extra limb counts                #
########################################################################################################################
TRUNC = 0.03


def distance(a, b, trunc=TRUNC):
    """Mean truncated depth difference (mm) over pixels where either image sees the object.

    Where only one of them sees it, the pixel costs the full truncation (3 cm). a, b are
    (..., H, W) and broadcast together, so stacks of images can be compared at once.
    """
    A, B = a > 0, b > 0
    d = (a - b).abs().clamp(max=trunc)
    d = torch.where(A & B, d, torch.full_like(d, trunc))
    u = A | B
    return 1e3 * (d * u).sum((-1, -2)) / u.sum((-1, -2)).clamp(min=1)
