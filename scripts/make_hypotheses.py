"""Build the five sloth hypotheses, check that camera 1 cannot tell them apart at rest, and
render them. Writes outputs/hypotheses/sloth/."""
import json
import os

import cv2
import numpy as np

from ancora import camera
from ancora.data import ROOT, load_case, load_mesh
from ancora.hypotheses import NAMES, SLOTH_LIMB as LIMB, deform, sample
import trimesh


########################################################################################################################
#                                                        Setup                                                         #
# ==================================================================================================================== #
#              The PhysTwin sloth seen from camera 1, and five hypotheses sampled from its completed mesh              #
#             Writes outputs/hypotheses/sloth/. Its main product is the occluder, which later scripts read             #
########################################################################################################################
CASE, CAM, SEED = "double_stretch_sloth", 1, 1234
OUT = f"{ROOT}/outputs/hypotheses/sloth"
os.makedirs(OUT, exist_ok=True)
c, mesh = load_case(CASE), load_mesh(CASE)
K, w2c, wh = c.K[CAM], c.w2c(CAM), c.wh

hyps = {n: sample(mesh, n, LIMB, SEED + 10 * i) for i, n in enumerate(NAMES)}


########################################################################################################################
#                                                       Occluder                                                       #
# ==================================================================================================================== #
#       The pixel box, plus a 6 pixel margin, around every place where some hypothesis's limb shows in camera 1        #
#         It is pushed back into the world as a flat rectangle facing the camera, at 80% of the object's depth         #
########################################################################################################################
def limb_pixels(name):
    s, _ = trimesh.sample.sample_surface(mesh, 40000, seed=7)
    s = np.asarray(s, float)
    q, keep = deform(s, name, LIMB)
    sc, _ = LIMB.coords(s)
    edit = LIMB.mask(s) & (sc > LIMB.s0)
    depth, ids = camera.splat(q[keep], K, w2c, wh, radius=0.002)
    shown = np.isin(ids, np.where(edit[keep])[0]) & (ids >= 0)
    return np.argwhere(shown)

px = np.concatenate([limb_pixels(n) for n in NAMES if n != "missing"])
(v0, u0), (v1, u1) = px.min(0) - 6, px.max(0) + 6
obj_z = camera.project(c.points, K, w2c)[1].min()
D = 0.8 * obj_z
corners_cam = [np.linalg.inv(K) @ np.array([u, v, 1.0]) * D for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
c2w = np.linalg.inv(w2c)
screen = np.array([c2w[:3, :3] @ x + c2w[:3, 3] for x in corners_cam])


########################################################################################################################
#                                                   Rest View Check                                                    #
# ==================================================================================================================== #
#                With the occluder in place, every hypothesis must look the same to the camera at rest                 #
#         Silhouette overlap and depth difference against the true hypothesis and the oracle, in summary.json          #
########################################################################################################################
def view(p):
    return camera.observe(p, K, w2c, wh, occluder=screen, radius=0.004)

oracle_surface = c.points[:c.n_surface]
d_true, _, blocked = view(hyps["true"][0])
d_oracle, _, _ = view(oracle_surface)
rows = {}
for n, (surf, inner, lab) in hyps.items():
    d, _, _ = view(surf)
    a, b = d > 0, d_true > 0
    both = a & b
    rows[n] = {
        "surface_points": len(surf), "interior_points": len(inner),
        "silhouette_iou_vs_true": float((a & b).sum() / (a | b).sum()),
        "median_depth_diff_mm_vs_true": float(1e3 * np.median(np.abs(d[both] - d_true[both]))),
        "silhouette_iou_vs_oracle": float((a & (d_oracle > 0)).sum() / (a | (d_oracle > 0)).sum()),
    }
full, _, _ = camera.observe(hyps["true"][0], K, w2c, wh, radius=0.004)
limb_m = lambda p: LIMB.mask(p) & (LIMB.coords(p)[0] > LIMB.s0)
summary = {
    "case": CASE, "camera": CAM, "screen_px_box": [int(x) for x in (u0, v0, u1, v1)],
    "fraction_of_object_pixels_hidden_by_screen": float(((full > 0) & blocked).sum() / (full > 0).sum()),
    "oracle_points": int(len(c.points)), "oracle_limb_points": int(limb_m(c.points).sum()),
    "hypotheses": rows,
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
for n, (surf, inner, lab) in hyps.items():
    np.savez(f"{OUT}/{n}.npz", surface=surf, interior=inner, limb=lab, screen=screen)
print(json.dumps(summary, indent=1))


########################################################################################################################
#                                                       Pictures                                                       #
# ==================================================================================================================== #
#         Limb in red, body in grey: a top view, camera 1 with the occluder, camera 1 without it, and camera 2         #
########################################################################################################################
GREY, RED = np.array([150, 150, 150]), np.array([40, 40, 220])

def render(p, lab, k, occ):
    col = np.where(lab[:, None], RED, GREY)
    d, ids, bl = camera.observe(p, c.K[k], c.w2c(k), wh, occluder=occ, radius=0.004)
    im = np.full((wh[1], wh[0], 3), 255, np.uint8)
    shade = np.where(ids >= 0, np.clip(1.25 - 0.9 * (d - d[ids >= 0].min()) / np.ptp(d[ids >= 0]), .35, 1.0), 1)
    im[ids >= 0] = (col[ids[ids >= 0]] * shade[ids >= 0][:, None]).astype(np.uint8)
    if occ is not None:
        im[bl] = (60, 160, 212)
    return im

def top(p, lab):
    im = np.full((360, 460, 3), 255, np.uint8)
    col = np.where(lab[:, None], RED, GREY)
    for i in np.argsort(-p[:, 2]):
        cv2.circle(im, (int((p[i, 1] + 0.13) * 850), int((p[i, 0] + 0.09) * 850)), 2, col[i].tolist(), -1)
    return im

def crop(im):
    return cv2.resize(im[150:330, 300:620] if im.shape[1] == wh[0] else im, (460, 360))

lines = []
for n in ["oracle"] + NAMES:
    p, lab = (oracle_surface, limb_m(oracle_surface)) if n == "oracle" else (hyps[n][0], hyps[n][2])
    row = np.hstack([top(p, lab), crop(render(p, lab, 1, screen)), crop(render(p, lab, 1, None)), crop(render(p, lab, 2, None))])
    cv2.putText(row, n, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    lines.append(row)
head = np.full((40, lines[0].shape[1], 3), 255, np.uint8)
for i, t in enumerate(["top view", "camera 1 + screen (INPUT)", "camera 1, no screen", "camera 2 (not given)"]):
    cv2.putText(head, t, (460 * i + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
cv2.imwrite(f"{OUT}/hypotheses.png", np.vstack([head] + lines))


########################################################################################################################
#                                                     Noise Floor                                                      #
# ==================================================================================================================== #
#           The true shape sampled again with other seeds. The hypotheses must not differ from true by more            #
#                       than this at rest, or the rest view alone would show which one is right                        #
########################################################################################################################
def iou(a, b):
    return float(((a > 0) & (b > 0)).sum() / ((a > 0) | (b > 0)).sum())

floor = [iou(view(sample(mesh, "true", LIMB, 900 + k)[0])[0], d_true) for k in range(4)]
summary["noise_floor_iou_true_vs_true_resampled"] = floor
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
print("noise floor IoU (true vs true, new seeds):", [round(f, 4) for f in floor])
