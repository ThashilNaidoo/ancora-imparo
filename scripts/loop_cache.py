"""Everything the loop needs, computed once per menu on the GPU. Usage: loop_cache.py MENU [--seeds 200]

For each poke j (the object is reset between pokes, so pokes are independent):
  pair[j]    (T,T) distances between the T twins' predictions          (predictions only)
  obs[s, j]  (T,)  noisy observation in seed s vs every twin. Seed s draws its own sensor noise and
                   which of the 3 stored runs of the real object it sees (run-to-run spread).
  err[j]     (T,)  noise-free real object vs every twin                 (scoring only)
  tau              noise level for the belief update, estimated WITHOUT the real object: the
                   distance between a noisy view of the "true" hypothesis and the same shape built
                   again from other random points (true_again), same stiffness; median over pokes.
                   The method could compute this for any hypothesis, it only needs to resample one.
Twins = 5 shapes x 5 stiffnesses; true_again is only used for tau.
"""
import argparse

import numpy as np
import torch

from ancora.data import ROOT
from ancora.hypotheses import NAMES
from ancora.menu import open_menu
from ancora.score import pair_matrix
from ancora.views import add_noise, distance


########################################################################################################################
#                                                      Arguments                                                       #
# ==================================================================================================================== #
#          MENU is one build, or A+B+C to average builds. --observe puts a stored twin in place of the oracle          #
#                                                  (the easy control)                                                  #
########################################################################################################################
ap = argparse.ArgumentParser()
ap.add_argument("menu", help="a menu folder, or A+B+C: average over builds (writes A_avg3)")
ap.add_argument("--seeds", type=int, default=200)
ap.add_argument("--observe", default=None, help='e.g. "true_again/3": the observed object is this stored twin '
                '(the easy control: it shares the measured body with the hypotheses) instead of the oracle')
a = ap.parse_args()


########################################################################################################################
#                                                       Per Poke                                                       #
# ==================================================================================================================== #
#                 pair: disagreement between the twins. err: the noise-free oracle against every twin                  #
#         obs: a noisy oracle view per seed against every twin. Each seed also picks one of the 3 oracle runs          #
#                floor: the noisy true hypothesis against true_again. Its median over the pokes is tau                 #
########################################################################################################################
m, D = open_menu(a.menu)
use = np.where(m.shape != "true_again")[0]
again = np.where(m.shape == "true_again")[0]
true = np.where(m.shape == "true")[0]
gen = torch.Generator(device="cuda").manual_seed(742)
rng = np.random.default_rng(742)
J, T = len(m.ids), len(use)
pair, err, obs = np.zeros((J, T, T)), np.zeros((J, T)), np.zeros((a.seeds, J, T))
floor, run_used = np.zeros(J), np.zeros((a.seeds, J), int)
for q, j in enumerate(m.ids):
    img, tru = m.load(j)
    img, tru = img.cuda(), tru.cuda()
    if a.observe:
        tru = img[m.names.index(a.observe)][None]
    pred = img[use]
    pair[q] = pair_matrix(pred)
    err[q] = distance(tru[0][None], pred).mean(-1).cpu().numpy()
    floor[q] = np.mean([float(distance(add_noise(img[t], gen), img[g]).mean()) for t, g in zip(true, again)])
    for s in range(a.seeds):
        r = int(rng.integers(len(tru)))
        run_used[s, q] = r
        obs[s, q] = distance(add_noise(tru[r], gen)[None], pred).mean(-1).cpu().numpy()
    print(f"{m.pokes[j]:11s} floor {floor[q]:.2f} mm | best twin {m.names[use[err[q].argmin()]]} {err[q].min():.2f}", flush=True)


########################################################################################################################
#                                                         Save                                                         #
# ==================================================================================================================== #
#            Writes loop_cache.npz (loop_cache_<twin>.npz for the easy control) for run_loop.py and the app            #
#                 fixed_rank sets the fixed policy's order: every lift in grab order, then the pushes                  #
########################################################################################################################
names = np.array([m.names[i] for i in use])
pokes = np.array([m.pokes[j] for j in m.ids])
fixed_rank = np.array([(0 if p.endswith("lift") else 1) * 1000 + q for q, p in enumerate(pokes)])
np.savez(f"{D}/loop_cache{'_' + a.observe.replace('/', '') if a.observe else ''}.npz", observe=str(a.observe), pair=pair, err=err, obs=obs, tau=float(np.median(floor)), floor=floor,
         twin_names=names, shape=m.shape[use], stiff=m.stiff[use], shape_names=np.array(NAMES), pokes=pokes,
         fixed_rank=fixed_rank, run_used=run_used)
print("tau", float(np.median(floor)))
