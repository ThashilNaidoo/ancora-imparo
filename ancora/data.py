"""Load one PhysTwin case: geometry, cameras, hand motion and fitted parameters.

World frame (PhysTwin's): metres, ground is z=0 and UP IS NEGATIVE z.
"""
import glob
import json
import os
import pickle
from dataclasses import dataclass

import numpy as np

PHYSTWIN = os.environ.get("PHYSTWIN_ROOT", os.path.expanduser("~/PhysTwin"))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


########################################################################################################################
#                                                    PhysTwin Case                                                     #
# ==================================================================================================================== #
#           Everything we load for one recorded object: its points, cameras, hand motion and fitted settings           #
#      Points are ordered observed, then completed surface, then interior. Up is negative z, the ground is z = 0       #
########################################################################################################################
@dataclass
class Case:
    name: str
    points: np.ndarray        # (N,3) twin vertices at rest: observed, surface, interior
    n_observed: int
    n_surface: int            # observed + completed surface points (interior excluded)
    controllers: np.ndarray   # (T,C,3) tracked hand points
    K: np.ndarray             # (cams,3,3)
    c2w: np.ndarray           # (cams,4,4)
    wh: tuple
    params: dict              # stage-1 (CMA-ES) parameters, shared by the whole object
    spring_Y: np.ndarray      # stage-2 stiffness, one value per spring
    collide_elas: float
    collide_fric: float

    def w2c(self, cam):
        return np.linalg.inv(self.c2w[cam])


########################################################################################################################
#                                                     Load a Case                                                      #
# ==================================================================================================================== #
#               Reads PhysTwin's data folder, its first-stage parameters and its best trained checkpoint               #
#                    spring_Y in the checkpoint is ordered object springs first, then hand springs                     #
########################################################################################################################
def load_case(name):
    import torch

    d = f"{PHYSTWIN}/data/different_types/{name}"
    with open(f"{d}/final_data.pkl", "rb") as f:
        data = pickle.load(f)
    with open(f"{d}/calibrate.pkl", "rb") as f:
        c2w = np.array(pickle.load(f))
    with open(f"{d}/metadata.json") as f:
        meta = json.load(f)
    with open(f"{PHYSTWIN}/experiments_optimization/{name}/optimal_params.pkl", "rb") as f:
        params = {k: float(v) for k, v in pickle.load(f).items()}
    ck = torch.load(
        glob.glob(f"{PHYSTWIN}/experiments/{name}/train/best_*.pth")[0],
        map_location="cpu", weights_only=False,
    )
    obs, surf, inner = data["object_points"][0], data["surface_points"], data["interior_points"]
    return Case(
        name=name,
        points=np.concatenate([obs, surf, inner]).astype(np.float32),
        n_observed=len(obs),
        n_surface=len(obs) + len(surf),
        controllers=data["controller_points"].astype(np.float32),
        K=np.array(meta["intrinsics"]),
        c2w=c2w,
        wh=tuple(meta["WH"]),
        params=params,
        spring_Y=ck["spring_Y"].numpy(),
        collide_elas=float(ck["collide_elas"]),
        collide_fric=float(ck["collide_fric"]),
    )


########################################################################################################################
#                                                    Completed Mesh                                                    #
# ==================================================================================================================== #
#           The full mesh PhysTwin sampled its hidden points from (TRELLIS output, aligned to the recording)           #
########################################################################################################################
def load_mesh(name):
    """The completed mesh PhysTwin sampled its hidden points from (TRELLIS + alignment)."""
    import trimesh

    return trimesh.load(
        f"{PHYSTWIN}/data/different_types/{name}/shape/matching/final_mesh.glb", force="mesh"
    )
