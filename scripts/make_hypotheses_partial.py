"""Build the five hypotheses from ONE noisy camera-1 depth image of the settled real object plus
the mesh where the camera has no information. Writes outputs/hypotheses/OUT/.

  (no arguments)              real object = PhysTwin's trained twin, OUT = sloth_partial (as on Nov 24)
  --sigma S --out NAME        real object = the controlled oracle (ancora/oracle.py) with stiffness
                              spread S; it is saved as OUT/oracle.npz for rollout_menu.py
  --oracle-from NAME --seed K another BUILD of the hypotheses for the SAME real object: its oracle.npz is
                              copied (not rebuilt), the same noisy image is used, only the random points
                              (seed K; true_again K+1) change. Used to average out sampling noise (Dec 6).
"""
import argparse, json, os, sys
import cv2
import numpy as np
from ancora import twins as tw
from ancora.data import ROOT, load_case, load_mesh
from ancora.hypotheses import NAMES, SLOTH_LIMB as LIMB
from ancora.partial import build
from ancora.menu import camera
from ancora.views import add_noise, distance

from ancora import oracle as oc


########################################################################################################################
#                                                      Arguments                                                       #
# ==================================================================================================================== #
#     No arguments: the oracle is PhysTwin's trained twin. --sigma: a controlled oracle with that stiffness spread     #
#                    --oracle-from with --seed: another build of the hypotheses for the same oracle                    #
########################################################################################################################
ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=None)
ap.add_argument("--y0", type=float, default=oc.Y0, help="oracle's typical stiffness")
ap.add_argument("--no-shift", action="store_true", help="oracle uses PhysTwin's default settings")
ap.add_argument("--out", default="sloth_partial")
ap.add_argument("--seed", type=int, default=5, help="random points of the hypotheses; true_again uses seed+1")
ap.add_argument("--oracle-from", default=None, help="hypothesis folder whose oracle.npz to reuse")
a_ = ap.parse_args()


########################################################################################################################
#                                                        Oracle                                                        #
# ==================================================================================================================== #
#          Reuse an existing oracle, settle PhysTwin's trained twin, or build a controlled oracle and save it          #
########################################################################################################################
CASE = "double_stretch_sloth"
OUT = f"{ROOT}/outputs/hypotheses/{a_.out}"; os.makedirs(OUT, exist_ok=True)
c = load_case(CASE)
screen = np.load(f"{ROOT}/outputs/hypotheses/sloth/true.npz")["screen"]
cam = camera(screen)
if a_.oracle_from:
    import shutil
    src = f"{ROOT}/outputs/hypotheses/{a_.oracle_from}/oracle.npz"
    if os.path.abspath(src) != os.path.abspath(f"{OUT}/oracle.npz"):
        shutil.copy(src, f"{OUT}/oracle.npz")
    orc = oc.load(f"{OUT}/oracle.npz")
    print(f"reusing the real object of {a_.oracle_from}; hypothesis seed {a_.seed}", flush=True)
elif a_.sigma is None:
    orc = tw.oracle_body(c); tw.settle([orc])
else:
    orc = oc.controlled(load_mesh(CASE), LIMB, a_.sigma, y0=a_.y0, shift=not a_.no_shift)
    oc.save(orc, f"{OUT}/oracle.npz", sigma=a_.sigma, y0=a_.y0, shift=not a_.no_shift, settle_error=orc.settle_error)
    print(f"controlled oracle sigma={a_.sigma}: {len(orc.points)} points, {len(orc.springs)} springs, "
          f"stiffness median {np.median(orc.spring_Y):.0f} p5-p95 {np.percentile(orc.spring_Y, 5):.0f}-"
          f"{np.percentile(orc.spring_Y, 95):.0f}, rests {orc.settle_error:.1f} mm from the mesh shape", flush=True)


########################################################################################################################
#                                           Hypotheses from One Noisy Image                                            #
# ==================================================================================================================== #
#              The settled oracle seen by camera 1 with sensor noise (fixed seed 2024) is the only input               #
#          Builds the five hypotheses, and true_again: the true shape with other random points (used for tau)          #
########################################################################################################################
truth = cam.depth(orc.start[:orc.n_surface])
obs = add_noise(truth, np.random.default_rng(2024))
H = build(load_mesh(CASE), NAMES, LIMB, obs.cpu().numpy(), cam, seed=a_.seed)
H["true_again"] = build(load_mesh(CASE), ["true"], LIMB, obs.cpu().numpy(), cam, seed=a_.seed + 1)["true"]


########################################################################################################################
#                                                        Checks                                                        #
# ==================================================================================================================== #
#        Per hypothesis: point and spring counts, connected pieces, the stability number, and how far its rest         #
#                   view is from the oracle's and from the true hypothesis's. Saved in summary.json                    #
########################################################################################################################
imgs, rep = {}, {}
limb = lambda p: LIMB.mask(p) & (LIMB.coords(p)[0] > LIMB.s0)
for n, (s, i, l) in H.items():
    np.savez(f"{OUT}/{n}.npz", surface=s, interior=i, limb=l, screen=screen)
    d = cam.depth(s); imgs[n] = d
    b = tw.hypothesis_body(s, i, 1.0)
    cnt = np.bincount(b.springs.ravel(), minlength=len(b.points))
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    g = sp.coo_matrix((np.ones(len(b.springs)), b.springs.T), shape=(len(b.points),) * 2)
    nc, lab = connected_components(g, directed=False)
    rep[n] = dict(surface=len(s), interior=len(i), limb_surface=int(l.sum()), springs=len(b.springs),
                  pieces=int(nc), biggest=float(np.bincount(lab).max() / len(lab)),
                  stab=tw.stability(b.springs, b.rest, b.spring_Y * 1e5, len(b.points)),
                  rest_vs_oracle_mm=float(distance(truth, d)))
for n in H:
    rep[n]["rest_vs_true_mm"] = float(distance(imgs["true"], imgs[n]))
    print(n, rep[n], flush=True)
json.dump(rep, open(f"{OUT}/summary.json", "w"), indent=1)


########################################################################################################################
#                                                       Picture                                                        #
# ==================================================================================================================== #
#                 Top view and camera 1 depth image of the oracle and of every hypothesis, limb in red                 #
########################################################################################################################
rows = []
for n in ["oracle"] + list(H):
    p, l = (orc.start[:orc.n_surface], limb(orc.start[:orc.n_surface])) if n == "oracle" else (H[n][0], H[n][2])
    top = np.full((360, 460, 3), 255, np.uint8)
    for k in np.argsort(-p[:, 2]):
        cv2.circle(top, (int((p[k, 1] + 0.13) * 850), int((p[k, 0] + 0.09) * 850)), 2, (40, 40, 220) if l[k] else (150, 150, 150), -1)
    d = cam.depth(p).cpu().numpy(); v = np.where(d > 0, np.clip(255 * (1.3 - d), 30, 255), 255).astype(np.uint8)
    v = cv2.resize(v[90:270, 130:450], (460, 260), interpolation=cv2.INTER_NEAREST); v = cv2.copyMakeBorder(v, 50, 50, 0, 0, cv2.BORDER_CONSTANT, value=255)
    r = np.hstack([top, cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)]); cv2.putText(r, n, (8, 24), 0, 0.8, (0, 0, 0), 2); rows.append(r)
cv2.imwrite(f"{OUT}/hypotheses.png", np.vstack([np.hstack(rows[:3] ), np.hstack(rows[3:6]) ] + ([np.hstack(rows[6:7] + [np.full_like(rows[0], 255)] * 2)] if len(rows) > 6 else [])))
