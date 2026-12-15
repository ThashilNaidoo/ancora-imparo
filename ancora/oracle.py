"""The controlled "real" object (the user's choice, Dec 2).

It shares ONE thing with the hypotheses: the true shape (the completed mesh, limb unedited).
It differs from every hypothesis in four ways, each a knob we set and report:
  points     sampled from the mesh with its own seed (hypotheses are partly measured from the
             camera, partly sampled with other seeds)
  settings   drag, dashpot damping, ground friction and bounce moved by SHIFT from PhysTwin's
             defaults (the hypotheses use the defaults)
  stiffness  a smooth field over the body: log Y(x) = log Y0 + sigma * f(x). f is a random smooth
             function with mean 0 and spread 1 over the springs, varying over about 4 cm.
             sigma is the main knob: 0 = one stiffness everywhere, 0.7 = as uneven as the
             trained PhysTwin twin of this sloth (its log-stiffness spread is 0.71).
  Y0         halfway (in log scale) between two stiffnesses of the hypotheses' grid, so no
             hypothesis ever has the right value.
The rungs of the "gap ladder" switch these on one at a time (y0 on the grid, shift off, sigma 0).
Before we look at it, it settles under gravity in the shape of the mesh ("unload", as for the
hypotheses), so the camera sees the true shape at rest.
"""
import numpy as np

from . import twins as tw
from .hypotheses import sample
from .springs import object_springs

########################################################################################################################
#                                                   Oracle Settings                                                    #
# ==================================================================================================================== #
#               SHIFT: drag, damping, friction and bounce moved 20% from the defaults the hypotheses use               #
#            Y0: halfway (in log scale) between two grid stiffnesses, so no hypothesis has the right value             #
########################################################################################################################
SHIFT = dict(drag_damping=3.6, dashpot_damping=120.0, collide_elas=0.4, collide_fric=0.36)  # defaults 3, 100, 0.5, 0.3
Y0 = float(np.sqrt(tw.STIFFNESS[2] * tw.STIFFNESS[3]))   # about 26,800: between grid values 17,300 and 41,600
LENGTH = 0.04                                            # metres over which the stiffness changes
Y_MAX = 1e5                                              # PhysTwin's own upper limit


########################################################################################################################
#                                                Smooth Stiffness Field                                                #
# ==================================================================================================================== #
#                    Random Fourier features: a sum of 64 cosines with a length scale of about 4 cm                    #
#                   Rescaled to mean 0 and spread 1, so sigma alone sets how uneven the stiffness is                   #
########################################################################################################################
def smooth_field(x, rng, length=LENGTH, k=64):
    """Random smooth function of position (random Fourier features), rescaled to mean 0, spread 1."""
    w = rng.normal(0, 1 / length, (k, 3))
    b = rng.uniform(0, 2 * np.pi, k)
    f = np.cos(x @ w.T + b).sum(1)
    return (f - f.mean()) / f.std()


########################################################################################################################
#                                                  Controlled Oracle                                                   #
# ==================================================================================================================== #
#               The true shape, sampled with its own seed, with stiffness log Y = log Y0 + sigma * f(x)                #
#                       Settled with the inverse sag, so the camera sees the true shape at rest                        #
########################################################################################################################
def controlled(mesh, limb, sigma, seed=101, y0=Y0, shift=True):
    """A settled oracle Body. Same seed => the same stiffness pattern for every sigma, and nearly the
    same points: trimesh's inside-the-mesh test is not exactly repeatable (measured: 26,472-26,481 of
    the same 200,000 test points), so about 10 of ~6,440 points differ between builds."""
    rng = np.random.default_rng(seed)
    surface, interior, _ = sample(mesh, "true", limb, seed)
    p = np.concatenate([surface, interior]).astype(np.float32)
    s, r = object_springs(p, tw.DEFAULT["object_radius"], tw.DEFAULT["object_max_neighbours"])
    mid = 0.5 * (p[s[:, 0]] + p[s[:, 1]])
    Y = np.minimum(y0 * np.exp(sigma * smooth_field(mid, rng)), Y_MAX).astype(np.float32)
    assert tw.stability(s, r, Y, len(p)) < 1.8, "this oracle would be numerically unstable"
    body = tw.Body(p, len(surface), s, r, Y, {**tw.DEFAULT, **(SHIFT if shift else {})})
    tw.unload([body])
    return body


########################################################################################################################
#                                                     Oracle Files                                                     #
# ==================================================================================================================== #
#           An oracle body is stored as one .npz file, so every build of the hypotheses sees the same object           #
########################################################################################################################
def save(body, path, **extra):
    np.savez(path, points=body.points, n_surface=body.n_surface, springs=body.springs, rest=body.rest,
             spring_Y=body.spring_Y, start=body.start, cfg_keys=list(body.cfg), cfg_values=list(body.cfg.values()),
             hand_Y=body.spring_Y if body.hand_Y is None else body.hand_Y, **extra)


def load(path):
    d = np.load(path)
    cfg = {str(k): float(v) for k, v in zip(d["cfg_keys"], d["cfg_values"])}
    b = tw.Body(d["points"], int(d["n_surface"]), d["springs"], d["rest"], d["spring_Y"], cfg, d["hand_Y"])
    b.start = d["start"]
    return b
