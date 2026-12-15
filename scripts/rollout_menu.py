"""Roll every poke for every twin and store 3 frames each (resumable: one file per poke).

Twins: 5 shapes x 5 stiffnesses (built by make_hypotheses_partial.py, sag-corrected), the true
shape with the hidden part sampled AGAIN (the sampling noise floor), and the oracle three
times (its run-to-run spread). Writes outputs/menu/sloth_v2/{setup.npz, poke_XX.npz}.
"""
import argparse
import os
import time

import numpy as np
import torch

from ancora.data import ROOT, load_case
from ancora.hypotheses import NAMES
from ancora.menu import camera
from ancora.partial import core
from ancora.pokes import backproject, poke_menu
from ancora import twins as tw


########################################################################################################################
#                                                      Arguments                                                       #
# ==================================================================================================================== #
#            The defaults reproduce the experiment: 8 cm pokes, friction 0.3 and the five grid stiffnesses             #
#                 --hyp names the hypothesis folder, --out the menu folder the rollouts are written to                 #
########################################################################################################################
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="sloth_v2")
ap.add_argument("--distance", type=float, default=0.08)      # metres; hand speed is always 8 cm/s
ap.add_argument("--friction", type=float, nargs="+", default=[0.3])
ap.add_argument("--stiffness", type=float, nargs="+", default=list(tw.STIFFNESS))
ap.add_argument("--hyp", default="sloth_partial", help="hypothesis folder; uses its oracle.npz if it has one")
ap.add_argument("--pilot", action="store_true", help="16 pokes: every lift, one push per grab")
a_ = ap.parse_args()


########################################################################################################################
#                                                        Setup                                                         #
# ==================================================================================================================== #
#           Three frames are stored per poke: halfway, at the end of the motion, and after the 15 frame hold           #
#                    The oracle is rolled out three times per poke to measure its run-to-run spread                    #
########################################################################################################################
MOVE = round(30 * a_.distance / 0.08)
CASE, FRAMES, REPEATS = "double_stretch_sloth", [MOVE // 2, MOVE, MOVE + 15], 3
OUT = f"{ROOT}/outputs/menu/{a_.out}"
os.makedirs(OUT, exist_ok=True)
case = load_case(CASE)
HYP = f"{ROOT}/outputs/hypotheses/{a_.hyp}"
H = {n: np.load(f"{HYP}/{n}.npz") for n in NAMES + ["true_again"]}
shapes = {n: (z["surface"], z["interior"]) for n, z in H.items()}
screen = H["true"]["screen"]
cam = camera(screen)


########################################################################################################################
#                                                        Bodies                                                        #
# ==================================================================================================================== #
#               The oracle, settled. Then one body per shape and stiffness, sharing that shape's springs               #
#                             Every body gets the inverse sag correction, in batches of 10                             #
########################################################################################################################
t0 = time.time()
if os.path.exists(f"{HYP}/oracle.npz"):          # controlled oracle, already settled
    from ancora import oracle as oc
    oracle = oc.load(f"{HYP}/oracle.npz")
    oracle.settle_speed = float("nan")    # not stored
else:                                              # PhysTwin's trained twin
    oracle = tw.oracle_body(case)
    tw.settle([oracle])
bodies, keys, params = [], [], []
for fr in a_.friction:                      # bodies that share a friction are simulated together
    for n, (s, i) in shapes.items():
        base = tw.hypothesis_body(s, i, 1.0)
        for Y in a_.stiffness:
            b = tw.hypothesis_body(s, i, Y, (base.springs, base.rest))
            b.cfg = {**b.cfg, "collide_fric": fr}
            bodies.append(b); keys.append(n); params.append((Y, fr))
G = len(bodies) // len(a_.friction)
batches = [(g * G + x, min(g * G + x + 10, (g + 1) * G)) for g in range(len(a_.friction)) for x in range(0, G, 10)]
count = {}
keys = [(n, count.setdefault(n, []).append(0) or len(count[n]) - 1) for n in keys]
for a, b in batches:
    tw.unload(bodies[a:b])
assert all(np.isfinite(b.start).all() for b in bodies), 'a twin blew up while settling'


########################################################################################################################
#                                                      Poke Menu                                                       #
# ==================================================================================================================== #
#                     The 40 pokes come only from the noise-free camera view of the settled oracle                     #
#                         setup.npz stores the menu, the settled poses and the settings, once                          #
########################################################################################################################
depth = cam.depth(oracle.start[:oracle.n_surface]).cpu().numpy()
depth = np.where(core(depth, cam.blocked.cpu().numpy(), cam.disc), depth, 0.0)
menu = poke_menu(backproject(depth, cam.K, cam.w2c).astype(np.float32), distance=a_.distance, move=MOVE)
if a_.pilot:
    menu = [menu[5 * g + d] for g in range(8) for d in (0, 1 + g % 4)]
if not os.path.exists(f"{OUT}/setup.npz"):
    np.savez(f"{OUT}/setup.npz", screen=screen, hyp=a_.hyp, params=params, distance=a_.distance, stiffness=a_.stiffness, frames=FRAMES,
             names=[f"{n}/{k}" for n, k in keys], n_surface=[b.n_surface for b in bodies],
             settle_error=[b.settle_error for b in bodies], oracle_start=oracle.start, oracle_n_surface=oracle.n_surface,
             pokes=[p.name for p in menu], hands=np.stack([p.hand for p in menu]),
             **{f"start_{i}": b.start for i, b in enumerate(bodies)})
print(f"setup {time.time()-t0:.1f}s; settle mean displacement mm: oracle "
      f"{1e3*np.linalg.norm(oracle.start-oracle.points,axis=1).mean():.1f}; residual speed mm/s "
      f"{1e3*oracle.settle_speed:.2f}", flush=True)
for (n, k), b in zip(keys, bodies):
    print(f"  {n}/{k} settles {b.settle_error:.1f} mm from the observed pose")


########################################################################################################################
#                                                       Rollouts                                                       #
# ==================================================================================================================== #
#        One file per poke, written under a temporary name and renamed when complete, so a stopped run resumes         #
#                                              Stops if any twin blows up                                              #
########################################################################################################################
for j, pk in enumerate(menu):
    f = f"{OUT}/poke_{j:02d}.npz"
    if os.path.exists(f):
        continue
    t = time.time()
    o, no = tw.poke([oracle] * REPEATS, pk)
    out, nh = [], []
    for a, b in batches:
        r, n = tw.poke(bodies[a:b], pk)
        out += [x[FRAMES].astype(np.float32) for x in r]; nh += n
    d = {f"h{i}": x for i, x in enumerate(out)}
    assert all(np.isfinite(x).all() for x in out), f"a twin blew up in {pk.name}"
    np.savez(f + ".tmp.npz", oracle=np.stack([x[FRAMES] for x in o]).astype(np.float32),
             hand_springs=nh, oracle_hand_springs=no, **d)
    os.rename(f + ".tmp.npz", f)
    print(f"{j:02d} {pk.name} {time.time()-t:.1f}s finite={all(np.isfinite(x).all() for x in out)} "
          f"oracle moved {1e3*np.linalg.norm(o[0][MOVE]-o[0][0],axis=1).mean():.1f} mm, "
          f"repeat spread max {1e3*max(np.abs(o[0]-o[q]).max() for q in (1,2)):.2f} mm", flush=True)
print("done", time.time() - t0)
