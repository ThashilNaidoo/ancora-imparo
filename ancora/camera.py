"""What ONE camera sees of a point-based object: a z-buffer of small discs.

Deliberately simple: no appearance, only depth and which point is in front. An optional
occluder is a rectangle in the world that blocks the view (it is visual only and does not
touch the object in the simulation).
"""
import numpy as np


def project(points, K, w2c):
    X = points @ w2c[:3, :3].T + w2c[:3, 3]
    uvw = X @ K.T
    return uvw[:, :2] / uvw[:, 2:3], X[:, 2]


########################################################################################################################
#                                               Depth Image by Splatting                                               #
# ==================================================================================================================== #
#              Each point is drawn as a small disc and the closest point wins at every pixel (a z-buffer)              #
#             The disc size uses a fixed reference depth, so the outline cannot change with the hypothesis             #
########################################################################################################################
def splat(points, K, w2c, wh, radius=0.004, ref_depth=0.7):
    """Return depth (H,W; inf where empty) and id (H,W; -1 where empty).

    The disc size in pixels uses a FIXED reference depth. If it depended on the points
    (e.g. their median depth) the outline would change with the hypothesis, and the system
    could tell shapes apart from a rendering artefact instead of from physics.
    """
    W, H = wh
    uv, z = project(points, K, w2c)
    depth, ids = np.full((H, W), np.inf), np.full((H, W), -1, np.int64)
    r = max(1, int(np.ceil(K[0, 0] * radius / ref_depth)))
    offs = [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if dx * dx + dy * dy <= r * r]
    px = np.rint(uv).astype(int)
    u = np.concatenate([px[:, 0] + dx for dx, _ in offs])
    v = np.concatenate([px[:, 1] + dy for _, dy in offs])
    zz = np.tile(z, len(offs))
    i = np.tile(np.arange(len(points)), len(offs))
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (zz > 0)
    u, v, zz, i = u[ok], v[ok], zz[ok], i[ok]
    order = np.lexsort((zz, v * W + u))
    key = (v * W + u)[order]
    first = np.ones(len(key), bool)
    first[1:] = key[1:] != key[:-1]
    sel = order[first]
    depth[v[sel], u[sel]], ids[v[sel], u[sel]] = zz[sel], i[sel]
    return depth, ids


########################################################################################################################
#                                                    Occluder Mask                                                     #
# ==================================================================================================================== #
#                   Pixels covered by a flat rectangle in the world, given by its 4 corners in order                   #
########################################################################################################################
def rectangle_mask(corners, K, w2c, wh):
    """Pixels covered by a flat world-space rectangle (4 corners, in order)."""
    import cv2

    uv, _ = project(np.asarray(corners, float), K, w2c)
    m = np.zeros((wh[1], wh[0]), np.uint8)
    cv2.fillConvexPoly(m, np.rint(uv).astype(np.int32), 1)
    return m.astype(bool)


########################################################################################################################
#                                              Single Camera Observation                                               #
# ==================================================================================================================== #
#                            Splats the points, then blanks every pixel behind the occluder                            #
#                      The occluder is only visual: it never touches the object in the simulation                      #
########################################################################################################################
def observe(points, K, w2c, wh, occluder=None, **kw):
    """Depth image as the single camera would record it (0 where nothing is seen)."""
    depth, ids = splat(points, K, w2c, wh, **kw)
    blocked = np.zeros(depth.shape, bool) if occluder is None else rectangle_mask(occluder, K, w2c, wh)
    seen = (ids >= 0) & ~blocked
    return np.where(seen, depth, 0.0), np.where(seen, ids, -1), blocked
