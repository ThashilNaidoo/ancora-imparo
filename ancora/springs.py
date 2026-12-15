"""Connect points with springs, following PhysTwin's rule (trainer_warp._init_start):
join each point to at most `max_neighbours` others within `radius`, once per pair.
A test checks that this reproduces the spring count stored in the authors' checkpoints.
"""
import numpy as np
import open3d as o3d


def _tree(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    return o3d.geometry.KDTreeFlann(pcd)


########################################################################################################################
#                                                    Object Springs                                                    #
# ==================================================================================================================== #
#                  Each point is joined to at most max_neighbours others within radius, once per pair                  #
#             Same rule as PhysTwin's trainer. A test checks that it reproduces the authors' spring counts             #
########################################################################################################################
def object_springs(points, radius, max_neighbours):
    points = points.astype(np.float64)
    tree = _tree(points)
    seen, springs, rest = set(), [], []
    for i in range(len(points)):
        _, idx, _ = tree.search_hybrid_vector_3d(points[i], radius, int(max_neighbours))
        for j in idx[1:]:
            key = (i, j) if i < j else (j, i)
            length = np.linalg.norm(points[i] - points[j])
            if key not in seen and length > 1e-4:
                seen.add(key)
                springs.append([i, j])
                rest.append(length)
    return np.array(springs, np.int32).reshape(-1, 2), np.array(rest, np.float32)


########################################################################################################################
#                                                     Hand Springs                                                     #
# ==================================================================================================================== #
#                                Each hand point is joined to the object points near it                                #
#        Hand points are numbered after the object points, so a spring [N + c, j] joins hand point c to point j        #
########################################################################################################################
def controller_springs(points, controllers, radius, max_neighbours):
    """Springs [N + controller index, object index]; N = len(points)."""
    points = points.astype(np.float64)
    tree = _tree(points)
    springs, rest = [], []
    for c, p in enumerate(controllers.astype(np.float64)):
        _, idx, _ = tree.search_hybrid_vector_3d(p, radius, int(max_neighbours))
        for j in idx:
            springs.append([len(points) + c, j])
            rest.append(np.linalg.norm(p - points[j]))
    return np.array(springs, np.int32).reshape(-1, 2), np.array(rest, np.float32)
