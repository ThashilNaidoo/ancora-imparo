"""Chosen vs random vs fixed pokes on one menu. Usage: run_loop.py MENU [--steps 10]
Needs loop_cache.py first. Every policy sees the SAME noisy observations in a given seed, so the
comparison is paired. Writes outputs/menu/MENU/loop.json and prints the table.

Measures after k pokes (mean over seeds, 95% interval from resampling the seeds):
  p_true     belief on the true shape (chance 0.2)
  map_true   fraction of seeds where the most believed shape is the true one
  twin_err   mm error of the twin we would hand over (most believed twin), averaged over ALL pokes
             of the menu against the noise-free real object; lower is better
  to90       pokes until the belief on the true shape first reaches 0.9 (steps+1 if never)
"""
import argparse
import json

import numpy as np

from ancora.data import ROOT
from ancora.loop import POLICIES, run


########################################################################################################################
#                                                      Arguments                                                       #
# ==================================================================================================================== #
#                --cache loop_cache_true_again3 runs the easy control. --tau overrides the noise level                 #
########################################################################################################################
ap = argparse.ArgumentParser()
ap.add_argument("menu")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--cache", default="loop_cache", help="loop_cache_true_again3 = the easy control")
ap.add_argument("--tau", type=float, default=None, help="override the noise level (ablation)")
a = ap.parse_args()


########################################################################################################################
#                                                       Episodes                                                       #
# ==================================================================================================================== #
#                  Every policy runs once per seed, for --steps pokes, on the same noisy observations                  #
#                                 95% intervals come from 2,000 resamples of the seeds                                 #
########################################################################################################################
D = f"{ROOT}/outputs/menu/{a.menu}"
z = np.load(f"{D}/{a.cache}.npz")
c = dict(pair=z["pair"], obs=z["obs"], tau=a.tau or float(z["tau"]), shape=z["shape"], names=list(z["shape_names"]),
         fixed_rank=z["fixed_rank"], err_mean=z["err"].mean(0))
assert c["names"][0] == "true"
S, K = z["obs"].shape[0], a.steps
res = {p: [run(p, s, c, K) for s in range(S)] for p in POLICIES}
arr = {p: {k: np.array([r[k] for r in R], float) for k in ("p_true", "map_true", "twin_err")} for p, R in res.items()}
boot = np.random.default_rng(0).integers(0, S, (2000, S))
ci = lambda x: [float(x.mean()), *map(float, np.percentile(x[boot].mean(1), [2.5, 97.5]))]
to90 = {p: np.array([next((k for k, v in enumerate(r["p_true"]) if v >= 0.9), K + 1) for r in R]) for p, R in res.items()}


########################################################################################################################
#                                                       Summary                                                        #
# ==================================================================================================================== #
#               Reference twin errors, each policy's curves and first pokes, and the paired differences                #
#                           chosen minus random and chosen minus fixed. Written to loop.json                           #
########################################################################################################################
err = c["err_mean"]
ref = dict(best_twin=float(err.min()), best_twin_name=str(z["twin_names"][err.argmin()]),
           best_true_twin=float(err[c["shape"] == "true"].min()), uniform_pick=float(err.mean()), tau=c["tau"])
out = dict(menu=a.menu, cache=a.cache, seeds=S, steps=K, reference=ref, policies={})
for p in POLICIES:
    out["policies"][p] = {k: [ci(arr[p][k][:, t].astype(float)) for t in range(K + 1)] for k in arr[p]}
    out["policies"][p]["to90"] = ci(to90[p].astype(float))
    out["policies"][p]["first_pokes"] = {str(k): int(v) for k, v in zip(*np.unique(
        [z["pokes"][r["poke"][0]] for r in res[p]], return_counts=True))}
for p in ("random", "fixed"):        # paired: same seed, same noise
    out[f"chosen_minus_{p}"] = {k: [ci((arr["chosen"][k][:, t] - arr[p][k][:, t]).astype(float)) for t in range(K + 1)]
                                for k in ("p_true", "map_true", "twin_err")}
    out[f"chosen_minus_{p}"]["to90"] = ci((to90["chosen"] - to90[p]).astype(float))
json.dump(out, open(f"{D}/{a.cache.replace('loop_cache', 'loop')}.json", "w"), indent=1)


########################################################################################################################
#                                                        Table                                                         #
# ==================================================================================================================== #
#                                Prints the results after 1, 2, 3, 5 and --steps pokes                                 #
########################################################################################################################
print(f"{a.menu}: {S} seeds, tau {c['tau']:.2f} mm. Twin error references: best twin {ref['best_twin']:.2f} "
      f"({ref['best_twin_name']}), best true-shape twin {ref['best_true_twin']:.2f}, average twin {ref['uniform_pick']:.2f}")
show = [1, 2, 3, 5, K]
for k in ("p_true", "map_true", "twin_err"):
    print(f"\n{k} after k pokes: " + "  ".join(f"k={t:<2d}" for t in show))
    for p in POLICIES:
        print(f"  {p:14s}" + "  ".join(f"{out['policies'][p][k][t][0]:5.2f}" for t in show))
    for p in ("random", "fixed"):
        print(f"  chosen-{p:7s}" + "  ".join("{:+5.2f}[{:+.2f},{:+.2f}]".format(*out[f"chosen_minus_{p}"][k][t]) for t in show))
print("\npokes to reach 0.9 on the true shape (mean [95%]):")
for p in POLICIES:
    print(f"  {p:14s} {out['policies'][p]['to90'][0]:5.2f} [{out['policies'][p]['to90'][1]:.2f}, {out['policies'][p]['to90'][2]:.2f}]"
          f"  first poke: {out['policies'][p]['first_pokes']}" if p != "random" else
          f"  {p:14s} {out['policies'][p]['to90'][0]:5.2f} [{out['policies'][p]['to90'][1]:.2f}, {out['policies'][p]['to90'][2]:.2f}]")
