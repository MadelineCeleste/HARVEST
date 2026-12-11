import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _update_old_rows(self, x, old_ids, old_distances):
    n_old, k = old_ids.shape
    order = np.lexsort((old_ids, old_distances), axis=1)
    ids = np.take_along_axis(old_ids, order, axis=1)
    distances = np.take_along_axis(old_distances, order, axis=1)

    new_tree = cKDTree(x[n_old:])
    padding = 8 * (self.n_dim + 1) * np.finfo(np.float64).eps
    active = np.flatnonzero(distances[:, -1] > 0)
    for start in range(0, len(active), 256):
        rows = active[start:start + 256]
        radii = distances[rows, -1]
        search_radii = radii + padding * np.maximum(1.0, radii)
        hits = new_tree.query_ball_point(x[rows], search_radii,
                                         eps=0, return_sorted=False)

        for row, neighbors in zip(rows, hits):
            if not neighbors:
                continue
            incoming = np.asarray(neighbors, dtype=np.intp) + n_old
            measured = cdist(x[row:row+1], x[incoming])[0]
            candidates = np.concatenate((ids[row], incoming))
            lengths = np.concatenate((distances[row], measured))
            keep = np.lexsort((candidates, lengths))[:k]
            ids[row] = candidates[keep]
            distances[row] = lengths[keep]

    return ids, distances
