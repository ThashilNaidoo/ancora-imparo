"""Load the stored rollouts and turn them into depth images from the one camera."""
import glob
import os

import numpy as np
import torch

from .data import ROOT, load_case
from .views import Camera

CASE, CAM = "double_stretch_sloth", 1
ROI = (150, 0, 800, 480)  # pixel window; `load` complains if the object leaves it


def camera(screen, scale=1.0):
    c = load_case(CASE)
    return Camera(c.K[CAM], c.w2c(CAM), c.wh, screen, scale=scale, roi=ROI if scale == 1.0 else None)


########################################################################################################################
#                                                   Stored Rollouts                                                    #
# ==================================================================================================================== #
#             One folder of precomputed pokes: the points of every twin and of the oracle, for every poke              #
#          load(j) turns poke j into depth images from the single camera. The oracle images have no noise yet          #
########################################################################################################################
class Menu:
    """Twin i is `names[i]` ("shape/number"); params[i] = (stiffness, friction). The oracle has no sensor noise."""
    def __init__(self, dir=f"{ROOT}/outputs/menu/sloth_v2", scale=1.0):
        s = np.load(f"{dir}/setup.npz")
        self.cam = camera(s["screen"], scale)
        self.names = [str(x) for x in s["names"]]
        self.shape = np.array([n.split("/")[0] for n in self.names])
        self.stiff = np.array([int(n.split("/")[1]) for n in self.names])
        self.stiffness, self.pokes, self.hands = s["stiffness"], [str(x) for x in s["pokes"]], s["hands"]
        self.n_surface, self.on = s["n_surface"], int(s["oracle_n_surface"])
        view = lambda p: self.cam.depth(p).cpu()   # images live in normal memory, 4000 of them
        self.rest = torch.stack([view(s[f"start_{i}"][:n]) for i, n in enumerate(self.n_surface)])
        self.rest_truth = view(s["oracle_start"][:self.on])
        self.files = sorted(f for f in glob.glob(f"{dir}/poke_*.npz") if "tmp" not in f)
        self.ids = [int(os.path.basename(f)[5:7]) for f in self.files]
        self.params = s["params"] if "params" in s else None
        self.view = view

    def load(self, j):
        """(images (N,F,H,W), truth (repeats,F,H,W)) of poke j."""
        d = np.load(self.files[self.ids.index(j)])
        img = torch.stack([torch.stack([self.view(x[:n]) for x in d[f"h{i}"]]) for i, n in enumerate(self.n_surface)])
        tru = torch.stack([torch.stack([self.view(x[:self.on]) for x in r]) for r in d["oracle"]])
        e = tru[..., 0, :].any() | tru[..., -1, :].any() | tru[..., 0].any() | tru[..., -1].any()
        if e:
            print(f"warning: the object touches the image edge in {self.pokes[j]}")
        return img, tru


########################################################################################################################
#                                                   Averaging Builds                                                   #
# ==================================================================================================================== #
#               A pixel is object if at least half the builds see it there, and its depth is their mean                #
#                            Rule fixed on Dec 6, before any averaged result was looked at                             #
########################################################################################################################
def average_images(imgs):
    """imgs (R, ...) depth images of the same twin from R builds -> one image. A pixel is object if at
    least half the builds see it there; its depth is the mean over the builds that do. (Rule fixed on
    Dec 6 before any averaged result was looked at.)"""
    seen = imgs > 0
    cnt = seen.sum(0)
    mean = (imgs * seen).sum(0) / cnt.clamp(min=1)
    return torch.where(2 * cnt >= len(imgs), mean, torch.zeros_like(mean))


########################################################################################################################
#                                                    Averaged Menu                                                     #
# ==================================================================================================================== #
#                     Several builds of the same hypotheses for the same oracle, seen as one menu                      #
#               Every twin's image is the average over the builds, which cuts the twins' sampling noise                #
#                            Checks that all builds share the same twins, pokes and oracle                             #
########################################################################################################################
class Averaged:
    """Several builds of the same hypotheses for the SAME real object (make_hypotheses_partial.py
    --oracle-from), seen as one menu: every twin's prediction is the average over the builds. This cuts the
    sampling noise of the twins (the cause of the Dec 2 failure). Same interface as Menu."""
    def __init__(self, dirs):
        self.menus = [Menu(d) for d in dirs]
        m0 = self.menus[0]
        for m in self.menus[1:]:
            assert m.names == m0.names and m.pokes == m0.pokes and m.ids == m0.ids, "builds do not match"
            assert np.allclose(m.hands, m0.hands), "builds poke differently"
            assert torch.equal(m.rest_truth, m0.rest_truth), "builds see different real objects"
        for k in ("cam", "names", "shape", "stiff", "stiffness", "pokes", "hands", "ids", "params", "rest_truth"):
            setattr(self, k, getattr(m0, k))
        self.rest = average_images(torch.stack([m.rest for m in self.menus]))

    def load(self, j):
        out = [m.load(j) for m in self.menus]
        tru = out[0][1]      # the real object of the first build; the others are the same object, rolled out
        # again in another process: GPU rounding moves points by up to ~0.25 mm, views by up to 0.6 mm (median 0;
        # measured Dec 6 on ctrl_L0). Small next to the 3-5 mm sampling noise this class removes.
        from .views import distance
        gap = max(float(distance(t.cuda(), tru.cuda()).max()) for _, t in out[1:])
        assert gap < 1.0, f"the real object differs between builds by {gap:.2f} mm"
        return average_images(torch.stack([i for i, _ in out])), tru


########################################################################################################################
#                                                    Opening a Menu                                                    #
# ==================================================================================================================== #
#             'A' opens one build. 'A+B+C' opens the average of three builds, with results saved in A_avg3             #
########################################################################################################################
def open_menu(spec, root=None):
    """'NAME' -> (Menu, its folder). 'A+B+C' -> (Averaged over the builds, folder 'A_avgN')."""
    root = root or f"{ROOT}/outputs/menu"
    parts = spec.split("+")
    if len(parts) == 1:
        return Menu(f"{root}/{spec}"), f"{root}/{spec}"
    out = f"{root}/{parts[0]}_avg{len(parts)}"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/builds.txt", "w") as f:
        f.write("\n".join(parts) + "\n")
    return Averaged([f"{root}/{p}" for p in parts]), out
