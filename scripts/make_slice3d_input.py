"""Camera-1 RGBA crop of the sloth for Slice3D: background and the screened region are transparent.
Slice3D expects a centred square RGBA image. With --no-screen the screen is left out (control)."""
import glob
import json
import os
import sys

import cv2
import numpy as np

from ancora import camera
from ancora.data import PHYSTWIN, ROOT, load_case


########################################################################################################################
#                                                     Object Mask                                                      #
# ==================================================================================================================== #
#             The object pixels of camera 1's first colour frame, from PhysTwin's masks, without the hand              #
########################################################################################################################
CASE, CAM = "double_stretch_sloth", 1
c = load_case(CASE)
d = f"{PHYSTWIN}/data/different_types/{CASE}"
img = cv2.imread(f"{d}/color/{CAM}/0.png")
info = json.load(open(f"{d}/mask/mask_info_{CAM}.json"))
obj = [k for k, v in info.items() if "hand" not in v.lower()]
mask = np.zeros(img.shape[:2], bool)
for k in obj:
    mask |= cv2.imread(f"{d}/mask/{CAM}/{k}/0.png", 0) > 0


########################################################################################################################
#                                                       Occluder                                                       #
# ==================================================================================================================== #
#               Pixels behind the occluder become transparent, unless --no-screen is given (the control)               #
########################################################################################################################
screen = np.load(f"{ROOT}/outputs/hypotheses/sloth/true.npz")["screen"]
NO = "--no-screen" in sys.argv
if not NO:
    mask &= ~camera.rectangle_mask(screen, c.K[CAM], c.w2c(CAM), c.wh)


########################################################################################################################
#                                                     Square Crop                                                      #
# ==================================================================================================================== #
#                   A square centred on the object, 1.2 times its larger side, resized to 512 x 512                    #
########################################################################################################################
ys, xs = np.nonzero(mask)
cy, cx, half = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2, int(max(np.ptp(ys), np.ptp(xs)) * 0.6)
out = np.zeros((2 * half, 2 * half, 4), np.uint8)
rgba = np.dstack([img, (mask * 255).astype(np.uint8)])
y0, x0 = cy - half, cx - half
ya, xa = max(0, y0), max(0, x0)
yb, xb = min(img.shape[0], cy + half), min(img.shape[1], cx + half)
out[ya - y0:yb - y0, xa - x0:xb - x0] = rgba[ya:yb, xa:xb]
out = cv2.resize(out, (512, 512), interpolation=cv2.INTER_LINEAR)
os.makedirs(f"{ROOT}/outputs/slice3d_input", exist_ok=True)
cv2.imwrite(f"{ROOT}/outputs/slice3d_input/sloth_cam1{'_noscreen' if NO else ''}.png", out)
print("objects:", {k: info[k] for k in obj}, "pixels", int(mask.sum()))
