"""How much do the twins disagree about a poke? Uses predictions only, never the observation.

pair[i, j] = view distance (mm) between the predictions of twin i and twin j for one poke.
`all_twins`  expected distance between two twins drawn from the current belief. This is the
             proposal's rule: shape disagreement and stiffness disagreement both count.
`shapes`     the same between two SHAPES, after letting each pair pick the stiffnesses that make
             them look most alike. A poke scores high only if no choice of stiffness can hide
             the shape difference. Kept as an ablation.
"""
import numpy as np
import torch

from .views import distance


########################################################################################################################
#                                                Pairwise Disagreement                                                 #
# ==================================================================================================================== #
#           pair[i, j]: view distance between twins i and j for one poke, averaged over the compared frames            #
#                               Uses the twins' predictions only, never the observation                                #
########################################################################################################################
def pair_matrix(pred, device="cuda:0"):
    """pred (N,F,H,W) -> (N,N) mean distance over the F frames."""
    p = pred.to(device)
    return torch.stack([distance(p[i:i + 1], p).mean(-1) for i in range(len(p))]).cpu().numpy()


########################################################################################################################
#                                            Expected Disagreement (Eq. 2)                                             #
# ==================================================================================================================== #
#                      Expected distance between two twins drawn from the current belief: w^T D w                      #
#                 Shape and stiffness differences both count. This is the rule the chosen policy uses                  #
########################################################################################################################
def all_twins(pair, weights):
    w = np.asarray(weights, float) / np.sum(weights)
    return float(w @ pair @ w)


########################################################################################################################
#                                         Shapes-Only Disagreement (Ablation)                                          #
# ==================================================================================================================== #
#         The same expectation between two shapes, after each pair picks the stiffnesses that look most alike          #
#                        A poke scores high only if no stiffness can hide the shape difference                         #
########################################################################################################################
def shapes(pair, weights, shape):
    w = np.asarray(weights, float) / np.sum(weights)
    names = list(dict.fromkeys(shape))
    idx = [np.where(np.asarray(shape) == n)[0] for n in names]
    W = np.array([w[i].sum() for i in idx])
    total = 0.0
    for a in range(len(names)):
        for b in range(len(names)):
            if a != b:
                total += W[a] * W[b] * pair[np.ix_(idx[a], idx[b])].min()
    return float(total)
