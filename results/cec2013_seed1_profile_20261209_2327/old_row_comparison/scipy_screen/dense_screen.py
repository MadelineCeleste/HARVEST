"""Blocked exact SciPy reference with the HARVEST candidate merge."""
import numpy as np
from scipy.spatial.distance import cdist


def exact_block_update(x, old_ids, old_distances):
    n_old, k = old_ids.shape
    order = np.lexsort((old_ids, old_distances), axis=1)
    ids = np.take_along_axis(old_ids, order, axis=1)
    distances = old_distances.copy()
    for old_start in range(0, n_old, 256):
        old = slice(old_start, min(old_start + 256, n_old))
        for new_start in range(n_old, len(x), 1024):
            new = slice(new_start, new_start + 1024)
            measured = cdist(x[old], x[new], metric="euclidean")
            possible = measured <= distances[old, -1, None]
            for offset in np.flatnonzero(possible.any(axis=1)):
                row = old_start + offset
                hits = np.flatnonzero(possible[offset])
                candidates = np.concatenate((ids[row], new_start + hits))
                lengths = np.concatenate((distances[row], measured[offset, hits]))
                keep = np.lexsort((candidates, lengths))[:k]
                ids[row] = candidates[keep]
                distances[row] = lengths[keep]
    return ids, distances
