"""Is the shape effect larger than the model gap (oracle vs the true-shape twin)?

For each poke (all distances in mm, see views.distance, averaged over the 3 stored frames):
  gap    distance from the oracle to the best true-shape twin (best stiffness)
  shape  distance from that twin to each WRONG shape's best stiffness
  floor  same, to the true shape sampled again with another seed (sampling noise)
  win    distance(oracle, best wrong shape) - distance(oracle, true); positive = truth fits best
Only the oracle's noise-free view is used here. This is a diagnostic: it looks at the answer.
"""
import json
import sys

import numpy as np

from ancora.data import ROOT
from ancora.hypotheses import NAMES
from ancora.menu import Menu, open_menu
from ancora.views import distance


########################################################################################################################
#                                                         Menu                                                         #
# ==================================================================================================================== #
#              MENU is one build, or A+B+C to average builds. sloth is the first menu, at half resolution              #
########################################################################################################################
V = sys.argv[1] if len(sys.argv) > 1 else "sloth_v2"
if V == "sloth":
    m, D = Menu(f"{ROOT}/outputs/menu/{V}", scale=0.5), f"{ROOT}/outputs/menu/{V}"
else:
    m, D = open_menu(V)      # A+B+C averages builds, writes to A_avg3
WRONG = [n for n in NAMES if n != "true"]
idx = lambda n: np.where(m.shape == n)[0]


########################################################################################################################
#                                                    One Comparison                                                    #
# ==================================================================================================================== #
#                    Distance from the observation to every twin, each shape at its best stiffness                     #
#           gap: the true shape's fit. floor: true against true_again. win > 0 when the true shape fits best           #
########################################################################################################################
def row(obs, pred):
    """obs (F,H,W), pred (30,F,H,W)"""
    obs, pred = obs.cuda(), pred.cuda()
    d = distance(obs[None], pred).mean(-1).cpu().numpy()
    best = {n: idx(n)[d[idx(n)].argmin()] for n in NAMES + ["true_again"]}
    between = distance(pred[best["true"]][None], pred).mean(-1).cpu().numpy()
    fit = {n: float(d[idx(n)].min()) for n in NAMES + ["true_again"]}
    return {"fit": fit, "gap": fit["true"],
            "shape": {n: float(between[idx(n)].min()) for n in WRONG},
            "floor": float(between[idx("true_again")].min()),
            "win": min(fit[n] for n in WRONG) - fit["true"],
            "winner": min(NAMES, key=lambda n: fit[n]),
            "best_stiffness_index": {n: int(m.stiff[best[n]]) for n in NAMES}}


########################################################################################################################
#                                                      All Pokes                                                       #
# ==================================================================================================================== #
#                                The rest view and every poke, saved in gap_check.json                                 #
#                  Identifiability in the report is the number of pokes on which the true shape wins                   #
########################################################################################################################
out = {"rest": row(m.rest_truth[None], m.rest[:, None])}
for j in m.ids:
    img, tru = m.load(j)
    r = row(tru[0], img)
    r["oracle_repeat"] = float(distance(tru[0], tru[1:]).mean())
    r["change"] = float(distance(tru[0], m.rest_truth[None]).mean())
    out[m.pokes[j]] = r
json.dump(out, open(f"{D}/gap_check.json", "w"), indent=1)
print(f"{'poke':11s} change  gap floor | " + " ".join(f"{n:>7s}" for n in NAMES) + " | shape effect min  win  winner  repeat")
for p, r in out.items():
    print(f"{p:11s} {r.get('change', 0):5.1f} {r['gap']:5.2f} {r['floor']:5.2f} | "
          + " ".join(f"{r['fit'][n]:7.2f}" for n in NAMES)
          + f" | {min(r['shape'].values()):5.2f} {r['win']:6.2f} {r['winner']:8s} {r.get('oracle_repeat', 0):.2f} k={r['best_stiffness_index']['true']}")
P = [r for p, r in out.items() if p != "rest"]
print("pokes", len(P), "| truth fits best in", sum(r["winner"] == "true" for r in P),
      "| median gap %.2f floor %.2f weakest shape effect %.2f" % tuple(
          np.median([f(r) for r in P]) for f in (lambda r: r["gap"], lambda r: r["floor"], lambda r: min(r["shape"].values()))))
