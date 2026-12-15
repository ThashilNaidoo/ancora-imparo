"""Candidate pokes, defined only from what the single camera sees.

A poke grabs a patch of visible surface (30 hand points, as in PhysTwin) and moves it along
a straight line, then holds. The hand points come from the OBSERVED depth image, so every
twin and the oracle get exactly the same hand motion and no hypothesis is favoured.
"""
from dataclasses import dataclass

import numpy as np

DIRECTIONS = {"lift": (0, 0, -1), "push+x": (1, 0, 0), "push-x": (-1, 0, 0),
              "push+y": (0, 1, 0), "push-y": (0, -1, 0)}  # up is -z


@dataclass
class Poke:
    name: str
    hand: np.ndarray      # (C,3) hand points at rest
    traj: np.ndarray      # (T,C,3)


########################################################################################################################
#                                                   Back-projection                                                    #
# ==================================================================================================================== #
#                    Turns every measured pixel of a depth image into a 3D point in the world frame                    #
########################################################################################################################
def backproject(depth, K, w2c):
    v, u = np.nonzero(depth)
    z = depth[v, u]
    cam = np.c_[(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]
    c2w = np.linalg.inv(w2c)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def farthest_points(p, k, rng):
    idx = [int(rng.integers(len(p)))]
    d = np.linalg.norm(p - p[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(p - p[idx[-1]], axis=1))
    return p[idx]


########################################################################################################################
#                                                      Poke Menu                                                       #
# ==================================================================================================================== #
#                       8 grab points spread over the visible surface by farthest point sampling                       #
#           Each grab takes 30 visible points near it as the hand, then lifts or pushes 8 cm in 5 directions           #
#             The hand moves for 30 frames and holds for 15. Every twin and the oracle get the same motion             #
########################################################################################################################
def poke_menu(visible, n_grabs=8, n_hand=30, distance=0.08, move=30, hold=15, seed=0):
    rng = np.random.default_rng(seed)
    menu = []
    for g, centre in enumerate(farthest_points(visible, n_grabs, rng)):
        d = np.linalg.norm(visible - centre, axis=1)
        near = np.argsort(d)[: n_hand * 4]
        hand = visible[rng.choice(near, n_hand, replace=False)]
        ramp = np.r_[np.linspace(0, 1, move + 1), np.ones(hold)][:, None, None]
        for name, u in DIRECTIONS.items():
            menu.append(Poke(f"g{g}_{name}", hand, hand[None] + ramp * distance * np.array(u)))
    return menu
