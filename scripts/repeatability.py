"""Run the authors' fitted twins several times on identical inputs and measure the spread.
Contact with a hand or the ground makes rollouts sensitive to floating-point order on the GPU."""
import numpy as np

from ancora.data import load_case
from ancora.sim import BatchedSim, Twin
from ancora.springs import controller_springs, object_springs


########################################################################################################################
#                                                    Repeatability                                                     #
# ==================================================================================================================== #
#                            Each trained twin is rolled out three times on the same input                             #
#         The spread is the largest distance of a point between runs. single_push_sloth spreads by up to 72 mm         #
########################################################################################################################
for name in ("single_lift_sloth", "double_stretch_sloth", "single_push_sloth"):
    c = load_case(name); p = c.params
    so, ro = object_springs(c.points, p["object_radius"], p["object_max_neighbours"])
    sc, rc = controller_springs(c.points, c.controllers[0], p["controller_radius"], p["controller_max_neighbours"])
    t = Twin(c.points, np.r_[so, sc], np.r_[ro, rc], c.spring_Y, c.controllers.shape[1])
    sim = BatchedSim([t], p["drag_damping"], p["dashpot_damping"], c.collide_elas, c.collide_fric)
    runs = [sim.rollout(c.controllers[None])[0] for _ in range(3)]
    d = np.max([np.linalg.norm(runs[0] - r, axis=-1) for r in runs[1:]], 0)
    print(f"{name:22s} frames {len(d)}  max spread {1e3 * d.max():.2f} mm  mean {1e3 * d.mean():.3f} mm  "
          f"last frame mean {1e3 * d[-1].mean():.3f} mm", flush=True)
