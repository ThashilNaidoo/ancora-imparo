"""Controlled shape hypotheses for one hidden limb.

A hypothesis is a deformation of the completed mesh that only moves the hidden limb. The
limb is described by s (metres along its axis from the shoulder) and t (sideways). Beyond
a start s0 each hypothesis changes s/t; the body is never touched.

Separation from ground truth: the oracle is PhysTwin's own trained twin (tracked points,
per-spring stiffness). Hypotheses are RE-SAMPLED from the mesh with another random seed, so
even the "true" hypothesis has different points, springs and (one) stiffness.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

MIN_SPACING = 0.002  # metres
NAMES = ["true", "missing", "short", "long", "curled"]


########################################################################################################################
#                                                     Hidden Limb                                                      #
# ==================================================================================================================== #
#                The limb is described in its own frame: s along its axis from the shoulder, t sideways                #
#                    Only points past s0 along the limb are ever edited, so the body never changes                     #
########################################################################################################################
@dataclass
class Limb:
    shoulder: np.ndarray   # (2,) x,y of the limb's root
    tip: np.ndarray        # (2,) x,y of its end
    t_min: float           # sideways range of the limb; t_min is the head side, which is
    t_max: float           # tighter so that the head is never edited
    y_min: float           # points on the body side of this line are not limb
    s0: float              # edits start this far along the limb

    @property
    def length(self):
        return float(np.linalg.norm(self.tip - self.shoulder))

    def frame(self):
        a = (self.tip - self.shoulder) / self.length
        return a, np.array([-a[1], a[0]])

    def coords(self, p):
        a, n = self.frame()
        d = p[:, :2] - self.shoulder
        return d @ a, d @ n

    def mask(self, p):
        s, t = self.coords(p)
        return (s > 0) & (t > self.t_min) & (t < self.t_max) & (p[:, 1] > self.y_min)


# The arm at small x, large y of double_stretch_sloth: the limb camera 1 sees least.
SLOTH_LIMB = Limb(np.array([0.130, 0.165]), np.array([0.005, 0.312]), -0.04, 0.03, 0.155, 0.035)


########################################################################################################################
#                                                   Shape Hypotheses                                                   #
# ==================================================================================================================== #
#                    true: unchanged. missing: limb removed. short / long: limb length x0.5 / x1.4                     #
#                         curled: the limb axis bent into a 150 degree arc of the same length                          #
########################################################################################################################
def deform(p, name, limb, short=0.5, long=1.4, curl_angle=np.deg2rad(150)):
    """Return (deformed points, keep mask) for hypothesis `name`."""
    q, keep = p.copy(), np.ones(len(p), bool)
    if name == "true":
        return q, keep
    s, t = limb.coords(p)
    m = limb.mask(p) & (s > limb.s0)
    if name == "missing":
        keep = ~m
        return q, keep
    u, v = s[m] - limb.s0, t[m]
    if name in ("short", "long"):
        u = u * (short if name == "short" else long)
    elif name == "curled":
        # Bend the straight axis into a circular arc: arc length is kept, so is the volume
        # roughly; R = length / angle.
        R = (limb.length - limb.s0) / curl_angle
        th = u / R
        u, v = (R - v) * np.sin(th), R - (R - v) * np.cos(th)
    a, n = limb.frame()
    q[m, :2] = limb.shoulder + (limb.s0 + u)[:, None] * a + v[:, None] * n
    return q, keep


def voxel_thin(p, size, rng):
    """Indices of one random point per cell, like PhysTwin's volume sampling."""
    order = rng.permutation(len(p))
    _, i = np.unique(np.floor((p[order] - p.min(0)) / size).astype(int), axis=0, return_index=True)
    return order[i]


########################################################################################################################
#                                                   Minimum Spacing                                                    #
# ==================================================================================================================== #
#                             Removes the later point of any pair closer than dmin (2 mm)                              #
#                 Two points closer than that make a spring so stiff that the time step goes unstable                  #
########################################################################################################################
def min_spacing(p, dmin):
    """Keep-mask that leaves no two points closer than dmin (the later of each pair goes).

    Without this, two points can land 0.1 mm apart. A spring that short is so stiff that
    PhysTwin's time step is unstable and the twin blows up.
    """
    from scipy.spatial import cKDTree

    keep = np.ones(len(p), bool)
    for i, j in sorted(map(tuple, cKDTree(p).query_pairs(dmin))):
        if keep[i] and keep[j]:
            keep[max(i, j)] = False
    return keep


########################################################################################################################
#                                            Sampling a Shape from the Mesh                                            #
# ==================================================================================================================== #
#          Dense random samples of the surface and the inside, deformed, then thinned to one point per voxel           #
#         Used for the controlled oracle and the first, fully sampled hypotheses (scripts/make_hypotheses.py)          #
########################################################################################################################
def sample(mesh, name, limb, seed, surface_voxel=0.006, interior_voxel=0.0135, dense=60000):
    """Dense samples of the true mesh -> deform -> thin to an even spacing."""
    rng = np.random.default_rng(seed)
    surf, _ = trimesh.sample.sample_surface(mesh, dense, seed=seed)
    box = rng.uniform(mesh.bounds[0], mesh.bounds[1], (dense * 4, 3))
    inner = box[mesh.contains(box)]
    out, labels = [], []
    for pts, size in ((surf, surface_voxel), (inner, interior_voxel)):
        pts = np.asarray(pts, float)
        q, keep = deform(pts, name, limb)
        edit = limb.mask(pts) & (limb.coords(pts)[0] > limb.s0)
        q, edit = q[keep], edit[keep]
        q[:, 2] = np.minimum(q[:, 2], 0.0)  # stay above the table
        i = voxel_thin(q, size, rng)
        out.append(q[i].astype(np.float32))
        labels.append(edit[i])
    k = min_spacing(np.concatenate(out), MIN_SPACING)
    n = len(out[0])
    out, labels = [out[0][k[:n]], out[1][k[n:]]], [labels[0][k[:n]]]
    return out[0], out[1], labels[0]  # surface, interior, "surface point is on the limb"
