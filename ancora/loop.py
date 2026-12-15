"""The interaction loop: choose a poke, observe, update belief, prune, refit. Plain numpy.

It runs on numbers computed beforehand (scripts/loop_cache.py), because the object is reset
between pokes: what a poke shows does not depend on earlier pokes, so each poke is simulated once.
  pair[j]     (T,T) how much the T twins' predictions of poke j differ (mm); predictions only
  obs[s, j]   (T,)  distance (mm) from the noisy observation of poke j in seed s to each twin
  err[j]      (T,)  distance from the NOISE-FREE real object to each twin (only for scoring)

Belief: one weight per twin (shape x stiffness), uniform at the start. After observing poke j
    w_i <- w_i * exp(-obs_ij / tau)
so every extra tau mm of mismatch makes a twin e (2.7) times less believable. tau is the noise
level, estimated without the real object (see loop_cache.py).
Prune: a twin whose weight falls below PRUNE x the best weight is removed for good.
Refit: the stiffness of each shape is its surviving twin with the highest weight (the grid of
stiffnesses is the fit; one stiffness per shape, as decided).
"""
import numpy as np

from .score import all_twins, shapes

PRUNE = 1e-3


########################################################################################################################
#                                                Belief Update (Eq. 3)                                                 #
# ==================================================================================================================== #
#            w_i <- w_i * exp(-d_i / tau): every extra tau mm of mismatch makes a twin e times less likely             #
#          A twin below PRUNE x the best weight is removed for good. Computed in log space to avoid underflow          #
########################################################################################################################
def update(w, d, tau, prune=PRUNE):
    logw = np.log(np.maximum(w, 1e-300)) - d / tau
    w = np.where(w > 0, np.exp(logw - logw[w > 0].max()), 0.0)
    w[w < prune * w.max()] = 0.0
    return w / w.sum()


def shape_mass(w, shape, names):
    return np.array([w[shape == n].sum() for n in names])


########################################################################################################################
#                                                       Policies                                                       #
# ==================================================================================================================== #
#               Each policy takes (unused poke indices, weights, rng, context) and returns the next poke               #
#              chosen: most disagreement. random: uniform. fixed: lifts first, then pushes, in menu order              #
#          chosen_shapes: the shapes-only ablation. peek: looks at the outcome first, an upper reference only          #
########################################################################################################################
def chosen(free, w, rng, c):
    """Most disagreement among the twins we still believe in (the proposal's rule)."""
    return max(free, key=lambda j: all_twins(c["pair"][j], w))


def chosen_shapes(free, w, rng, c):
    """Ablation: disagreement between SHAPES only, after stiffness tries to hide it."""
    return max(free, key=lambda j: shapes(c["pair"][j], w, c["shape"]))


def random(free, w, rng, c):
    return int(rng.choice(free))


def fixed(free, w, rng, c):
    """A protocol decided before any result: lift at every grab point in grab order, then the
    pushes in menu order."""
    return min(free, key=lambda j: c["fixed_rank"][j])


def peek(free, w, rng, c):
    """NOT a method: cheats by looking at the observation first and taking the poke that puts the
    most weight on the true shape. Only an upper reference for what any choice could reach."""
    s = c["seed"]
    return max(free, key=lambda j: shape_mass(update(w, c["obs"][s, j], c["tau"]), c["shape"], c["names"])[0])


POLICIES = dict(chosen=chosen, random=random, fixed=fixed, chosen_shapes=chosen_shapes, peek=peek)


########################################################################################################################
#                                                     One Episode                                                      #
# ==================================================================================================================== #
#          Starts from a uniform belief over all twins and takes one poke per step, never the same one twice           #
#        Records after every step: weight on the true shape, whether it is the most likely, and the twin error         #
#       Twin error: the mean error over all pokes of the most likely twin, so its shape and its refit stiffness        #
########################################################################################################################
def run(policy, seed, c, steps):
    """One episode. Returns per step 0..steps: weight on the true shape, best shape is the truth,
    error of the refit twin we would hand over, poke taken."""
    rng = np.random.default_rng(10_000 + seed)
    T = c["pair"].shape[1]
    w, free = np.ones(T) / T, list(range(len(c["pair"])))
    out = dict(p_true=[], map_true=[], twin_err=[], poke=[])
    for k in range(steps + 1):
        m = shape_mass(w, c["shape"], c["names"])
        out["p_true"].append(m[0])
        out["map_true"].append(bool(m.argmax() == 0 and m[0] > m[1:].max()))   # ties count as wrong
        out["twin_err"].append(float(c["err_mean"][int(w.argmax())]))
        if k == steps:
            break
        j = POLICIES[policy](free, w, rng, {**c, "seed": seed})
        free.remove(j)
        out["poke"].append(j)
        w = update(w, c["obs"][seed, j], c["tau"])
    return out
