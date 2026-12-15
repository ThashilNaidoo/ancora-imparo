"""Hypotheses built the way the method should build them: what the camera SEES is measured,
only what it cannot see is guessed.

  visible part = the noisy depth image at rest, back-projected. IDENTICAL in every hypothesis.
  hidden part  = the completed mesh (edited limb) wherever the camera has no information.
  carving      = a guessed point that the camera would have seen, but did not, is removed: it
                 projects onto background, or lies in front of a measured surface.

Body points use the same random numbers in every hypothesis, so two hypotheses differ only in
the hidden limb. With separate random points, sampling noise was as large as the shape effect.
"""
import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .camera import project
from .hypotheses import MIN_SPACING, deform, min_spacing
from .pokes import backproject


########################################################################################################################
#                                                  Inside the Outline                                                  #
# ==================================================================================================================== #
#                    Pixels at least one disc radius inside the object's outline in the rest image                     #
#           Outline pixels come from the disc drawing, not the surface. Pixels next to the occluder are kept           #
########################################################################################################################
def core(depth, blocked, disc):
    """Pixels at least one disc radius inside the outline. The image is drawn with discs, so an
    outline pixel is not a surface point, and re-drawing it would fatten the object twice.
    Pixels next to the screen are kept: the object simply continues behind it there."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * disc + 1,) * 2)
    m = cv2.morphologyEx((depth > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return (cv2.erode(m | blocked.astype(np.uint8), k) > 0) & ~blocked


########################################################################################################################
#                                                   Median Smoothing                                                   #
# ==================================================================================================================== #
#                    5 x 5 median over measured pixels only. Removes most of the 2 mm sensor noise                     #
########################################################################################################################
def smooth(depth):
    """5x5 median over measured pixels only (removes most of the 2 mm sensor noise)."""
    d = np.where(depth > 0, depth, np.nan)
    pad = np.pad(d, 2, constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(pad, (5, 5)).reshape(*d.shape, 25)
    out = np.zeros_like(d)
    m = depth > 0
    out[m] = np.nanmedian(win[m], axis=1)
    return out


def thin(p, size, priority):
    """Indices of one point per grid cell (lowest priority number wins); grid origin is fixed."""
    order = np.argsort(priority)
    _, i = np.unique(np.floor(p[order] / size).astype(int), axis=0, return_index=True)
    return order[i]


########################################################################################################################
#                                                       Carving                                                        #
# ==================================================================================================================== #
#                                Keeps a guessed point only if the rest image allows it                                #
#          It must project behind the occluder, or inside the outline and not in front of a measured surface           #
########################################################################################################################
def carve(p, depth, blocked, inside_outline, cam, margin=0.008):
    """True for points consistent with the rest image."""
    W, H = cam.wh
    uv, z = project(p, cam.K, cam.w2c)
    px = np.rint(uv).astype(int)
    in_image = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
    u, v = np.clip(px[:, 0], 0, W - 1), np.clip(px[:, 1], 0, H - 1)
    hidden = blocked[v, u]
    in_front = (depth[v, u] > 0) & (z < depth[v, u] - margin)
    return in_image & (hidden | (inside_outline[v, u] & ~in_front))


########################################################################################################################
#                                               Building the Hypotheses                                                #
# ==================================================================================================================== #
#                 Visible part: the smoothed rest image, back-projected. Identical in every hypothesis                 #
#       Hidden part: points sampled from the edited mesh, carved, and dropped if within 8 mm of a visible point        #
#           The body uses the same random numbers in every hypothesis, so hypotheses differ only in the limb           #
#              Points are ordered so that close-pair removal can only drop limb points, never body points              #
########################################################################################################################
def build(mesh, names, limb, depth, cam, seed, surface_voxel=0.006, interior_voxel=0.0135,
          merge=0.008, dense=60000):
    """depth: noisy rest image (H,W numpy, 0 = nothing). Returns {name: (surface, interior, limb)}."""
    rng = np.random.default_rng(seed)
    blocked = cam.blocked.cpu().numpy()
    depth = smooth(depth)
    inside = core(depth, blocked, cam.disc)
    vis = backproject(np.where(inside, depth, 0.0), cam.K, cam.w2c)
    vis[:, 2] = np.minimum(vis[:, 2], 0.0)
    vis = vis[thin(vis, surface_voxel, rng.permutation(len(vis)))]
    surf = np.asarray(trimesh.sample.sample_surface(mesh, dense, seed=seed)[0], float)
    box = rng.uniform(mesh.bounds[0], mesh.bounds[1], (dense * 4, 3))
    inner = box[mesh.contains(box)]
    prio = {id(a): rng.permutation(len(a)) for a in (surf, inner)}
    tree = cKDTree(vis)
    out = {}
    for name in names:
        parts = []
        for p, size in ((surf, surface_voxel), (inner, interior_voxel)):
            edit = limb.mask(p) & (limb.coords(p)[0] > limb.s0)
            for sel in (~edit, edit):      # body first, then limb, each thinned on its own
                q, keep = deform(p[sel], name, limb)
                q, pr = q[keep], prio[id(p)][sel][keep]
                q[:, 2] = np.minimum(q[:, 2], 0.0)
                ok = carve(q, depth, blocked, inside, cam)
                q, pr = q[ok], pr[ok]
                if len(q):
                    far = tree.query(q)[0] > merge
                    q, pr = q[far], pr[far]
                if len(q):
                    q = q[thin(q, size, pr)]
                parts.append(q.reshape(-1, 3))
        # order: visible, body surface, body interior, limb surface, limb interior; min_spacing
        # removes the LATER point of a close pair, so the limb can never change the body.
        groups = [(vis, True, False), (parts[0], True, False), (parts[2], False, False),
                  (parts[1], True, True), (parts[3], False, True)]
        p = np.concatenate([g[0] for g in groups])
        is_s = np.concatenate([np.full(len(g[0]), g[1]) for g in groups])
        is_l = np.concatenate([np.full(len(g[0]), g[2]) for g in groups])
        k = min_spacing(p, MIN_SPACING)
        p, is_s, is_l = p[k].astype(np.float32), is_s[k], is_l[k]
        out[name] = (p[is_s], p[~is_s], is_l[is_s])
    return out
