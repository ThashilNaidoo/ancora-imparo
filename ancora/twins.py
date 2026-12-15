"""Build the oracle and the hypothesis twins, let them settle, and poke them.

ORACLE ("the real object"): PhysTwin's own trained twin: its tracked points, its springs, a
different stiffness for every spring, and its own drag, damping, ground friction and hand grip.
HYPOTHESIS: points sampled from an edited mesh, PhysTwin's DEFAULT settings, and one stiffness
shared by all springs. No hypothesis is given any of the oracle's fitted values.

Settling: PhysTwin's springs are unstretched in the first frame, so a twin released there drops
by several millimetres under gravity. A real object has already done that before we look at it.
Every twin therefore settles first, and pokes start from the settled pose at zero velocity.
"""
from dataclasses import dataclass

import numpy as np

from .sim import BatchedSim, Twin
from .springs import controller_springs, object_springs

########################################################################################################################
#                                                 Hypothesis Settings                                                  #
# ==================================================================================================================== #
#      Five stiffnesses from PhysTwin's starting value (3e3) to its upper limit (1e5), evenly spaced in log scale      #
#             Everything else uses PhysTwin's default settings. None of these values come from the oracle              #
########################################################################################################################
STIFFNESS = np.geomspace(3e3, 1e5, 5)
DEFAULT = dict(object_radius=0.02, object_max_neighbours=30, controller_radius=0.04,
               controller_max_neighbours=50, drag_damping=3.0, dashpot_damping=100.0,
               collide_elas=0.5, collide_fric=0.3)
N_HAND = 30
REST_FRAMES = 45
FAR = np.full((N_HAND, 3), -5.0, np.float32)  # hand parked away from the object while settling


########################################################################################################################
#                                                         Body                                                         #
# ==================================================================================================================== #
#              A shape with its springs, before any hand touches it. start holds the pose after settling               #
########################################################################################################################
@dataclass
class Body:
    """A shape with its springs, before any hand touches it."""
    points: np.ndarray
    n_surface: int          # the first n_surface points can be seen by a camera
    springs: np.ndarray
    rest: np.ndarray
    spring_Y: np.ndarray
    cfg: dict
    hand_Y: np.ndarray = None   # oracle: fitted hand-spring stiffness (median is used)
    start: np.ndarray = None    # settled points


########################################################################################################################
#                                                   Stability Check                                                    #
# ==================================================================================================================== #
#                       dt times the highest vibration frequency of the springs (an upper bound)                       #
#                        Explicit integration blows up above 2, so we refuse any twin above 1.8                        #
########################################################################################################################
def stability(springs, rest, spring_Y, n, dt=5e-5):
    """dt * highest vibration frequency (upper bound). Explicit integration needs < 2."""
    k = np.zeros(n)
    np.add.at(k, springs[:, 0], spring_Y / rest)
    np.add.at(k, springs[:, 1], spring_Y / rest)
    return float(dt * np.sqrt(2 * k.max()))


########################################################################################################################
#                                                   Hypothesis Body                                                    #
# ==================================================================================================================== #
#                        PhysTwin's default settings and one stiffness Y shared by every spring                        #
########################################################################################################################
def hypothesis_body(surface, interior, Y, springs=None):
    p = np.concatenate([surface, interior]).astype(np.float32)
    s, r = springs or object_springs(p, DEFAULT["object_radius"], DEFAULT["object_max_neighbours"])
    Ys = np.full(len(s), Y, np.float32)
    assert stability(s, r, Ys, len(p)) < 1.8, "this twin would be numerically unstable"
    return Body(p, len(surface), s, r, Ys, DEFAULT)


########################################################################################################################
#                                                  Trained Twin Body                                                   #
# ==================================================================================================================== #
#      PhysTwin's own trained twin of the sloth: its tracked points, fitted settings and one stiffness per spring      #
#             This is the hard-case oracle. The checkpoint stores object springs first, then hand springs              #
########################################################################################################################
def oracle_body(case):
    p = case.params
    s, r = object_springs(case.points, p["object_radius"], int(p["object_max_neighbours"]))
    cfg = {k: p[k] for k in DEFAULT if k in p}
    cfg["collide_elas"], cfg["collide_fric"] = case.collide_elas, case.collide_fric
    # checkpoint order is object springs first, then hand springs of the recorded motion
    return Body(case.points, case.n_surface, s, r, case.spring_Y[:len(s)], cfg, case.spring_Y[len(s):])


def _sim(twins, cfg):
    return BatchedSim(twins, cfg["drag_damping"], cfg["dashpot_damping"], cfg["collide_elas"], cfg["collide_fric"])


########################################################################################################################
#                                                       Settling                                                       #
# ==================================================================================================================== #
#              A twin is built unstretched, so it sags when released. A real object has already done that              #
#          Every body rests for 45 frames with the hand parked far away, and pokes start from the final pose           #
########################################################################################################################
def settle(bodies):
    """Fill body.start for bodies that share one cfg."""
    twins = [Twin(b.points, b.springs, b.rest, b.spring_Y, N_HAND) for b in bodies]
    traj = np.repeat(FAR[None], REST_FRAMES + 1, 0)
    for b, o in zip(bodies, _sim(twins, bodies[0].cfg).rollout(np.stack([traj] * len(bodies)))):
        b.start, b.settle_speed = o[-1], float(np.linalg.norm(o[-1] - o[-2], axis=1).mean() * 30)


########################################################################################################################
#                                                         Grab                                                         #
# ==================================================================================================================== #
#                           Attach the hand with springs to the settled points within reach                            #
#            Hand springs get the median of the oracle's fitted hand stiffness, or the twin's own stiffness            #
########################################################################################################################
def grab(body, hand):
    """Attach the hand with springs to the settled points near it."""
    cfg = body.cfg
    s, r = controller_springs(body.start, hand, cfg["controller_radius"], int(cfg["controller_max_neighbours"]))
    Y = float(np.median(body.hand_Y if body.hand_Y is not None else body.spring_Y))
    return Twin(body.start, np.concatenate([body.springs, s]), np.concatenate([body.rest, r]),
                np.concatenate([body.spring_Y, np.full(len(s), Y, np.float32)]), len(hand)), len(s)


########################################################################################################################
#                                                         Poke                                                         #
# ==================================================================================================================== #
#               Grab, then move the hand along the poke's path. All bodies run in one batched simulation               #
########################################################################################################################
def poke(bodies, pk):
    """Roll one poke for bodies sharing a cfg. Returns list of (T,N,3) and hand-spring counts."""
    built = [grab(b, pk.hand) for b in bodies]
    sim = _sim([t for t, _ in built], bodies[0].cfg)
    return sim.rollout(np.stack([pk.traj] * len(bodies))), [n for _, n in built]


########################################################################################################################
#                                                     Inverse Sag                                                      #
# ==================================================================================================================== #
#                          Find the unstretched shape that sags into the pose the camera saw                           #
#          Settle, measure where each point ended up, shift the unstretched shape against that error, repeat           #
#             Keeps the iteration with the smallest error. Springs keep the topology of the observed pose              #
########################################################################################################################
def unload(bodies, iterations=4, step=0.8):
    """Choose each body's unstretched shape so that, after settling, it sits in the pose we SAW.

    The twin must be at rest in the observed pose. Starting unstretched there, it would sag ~1 cm.
    Fixed-point search: settle, see where each point ended up, shift the unstretched shape by
    the opposite of that error, repeat (the usual 'inverse sag' trick). Spring rest lengths
    come from the shifted shape. Topology stays that of the observed pose.
    """
    target = [b.points.copy() for b in bodies]
    errors = []
    for it in range(iterations + 1):
        settle(bodies)
        errors.append([float(1e3 * np.linalg.norm(b.start - t, axis=1).mean()) for b, t in zip(bodies, target)])
        best = it == 0
        for n, (b, t) in enumerate(zip(bodies, target)):
            if best or errors[-1][n] < b._best[0]:
                b._best = (errors[-1][n], b.points.copy(), b.rest.copy(), b.start.copy())
            if it < iterations:
                p = b.points + step * (t - b.start)
                p[:, 2] = np.minimum(p[:, 2], 0.0)       # not below the table
                b.points = p.astype(np.float32)
                b.rest = np.maximum(np.linalg.norm(p[b.springs[:, 0]] - p[b.springs[:, 1]], axis=1),
                                    0.5 * 0.002).astype(np.float32)
    for b in bodies:
        _, b.points, b.rest, b.start = b._best
        b.settle_error = b._best[0]
    return errors
