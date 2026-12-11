"""One compiled box/point screen for old rows in every dimension."""
import numpy as np
from numba import njit
from sklearn.neighbors import KDTree


@njit(cache=True)
def _sort_ties(ids, distances):
    for row in range(len(ids)):
        for end in range(1, ids.shape[1]):
            point_id = ids[row, end]
            pos = end
            while (pos and distances[row, pos - 1] == distances[row, end]
                   and ids[row, pos - 1] > point_id):
                ids[row, pos] = ids[row, pos - 1]
                pos -= 1
            ids[row, pos] = point_id


@njit(cache=True, inline="always")
def _insert(ids, distances, candidate, distance):
    last = len(ids) - 1
    if distance > distances[last] or (distance == distances[last] and candidate >= ids[last]):
        return
    pos = last
    while pos and (distance < distances[pos - 1] or
                   (distance == distances[pos - 1] and candidate < ids[pos - 1])):
        ids[pos], distances[pos] = ids[pos - 1], distances[pos - 1]
        pos -= 1
    ids[pos], distances[pos] = candidate, distance


@njit(cache=True, inline="always")
def _cutoff(radius, slack):
    squared = radius * radius
    return squared + slack * max(squared, np.finfo(np.float64).tiny)


@njit(cache=True)
def _rows_touching_box(old, ids, distances, lower, upper, rows):
    slack = 128 * (old.shape[1] + 2) * np.finfo(np.float64).eps
    count = 0
    for row in range(len(old)):
        radius = distances[row, -1]
        if radius == 0 and ids[row, -1] < len(old):
            continue
        limit = _cutoff(radius, slack)
        squared = 0.0
        for j in range(old.shape[1]):
            gap = max(lower[j] - old[row, j], old[row, j] - upper[j], 0.0)
            squared += gap * gap
            if squared > limit:
                break
        if squared <= limit:
            rows[count] = row
            count += 1
    return count


@njit(cache=True)
def _screen(old, new, rows, new_ids, gram, old_norms, new_norms, ids, distances):
    d = old.shape[1]
    eps = 8 * (d + 2) * np.finfo(np.float32).eps
    floor = 8 * d * np.finfo(np.float32).tiny
    slack = 128 * (d + 2) * np.finfo(np.float64).eps
    for a in range(len(rows)):
        row = rows[a]
        for b in range(len(new)):
            radius = distances[row, -1]
            scale = old_norms[row] + new_norms[b]
            approx_sq = scale - 2 * np.float64(gram[a, b])
            if approx_sq > radius * radius + eps * scale + floor:
                continue
            limit = _cutoff(radius, slack)
            squared = 0.0
            for j in range(d):
                diff = old[row, j] - new[b, j]
                squared += diff * diff
                if squared > limit:
                    break
            if squared <= limit:
                _insert(ids[row], distances[row], new_ids[b], np.sqrt(squared))


def update_old_rows(x, old_ids, old_distances):
    n_old = len(old_ids)
    ids, distances = old_ids.copy(), old_distances.copy()
    _sort_ties(ids, distances)
    if not ids.size or n_old == len(x):
        return ids, distances

    tree = KDTree(x[n_old:], leaf_size=128)
    points, order, nodes, bounds = tree.get_arrays()
    old = x[:n_old]
    new = points[order]
    new_ids = n_old + order
    old32, new32 = old.astype(np.float32), new.astype(np.float32)
    old_norms = np.einsum("ij,ij->i", old, old)
    new_norms = np.einsum("ij,ij->i", new, new)
    rows = np.empty(n_old, dtype=np.intp)
    for leaf in np.flatnonzero(nodes["is_leaf"]):
        count = _rows_touching_box(old, ids, distances, bounds[0, leaf], bounds[1, leaf], rows)
        span = slice(nodes["idx_start"][leaf], nodes["idx_end"][leaf])
        for start in range(0, count, 256):
            batch = rows[start:min(start + 256, count)]
            gram = old32[batch] @ new32[span].T
            _screen(old, new[span], batch, new_ids[span], gram, old_norms, new_norms[span],
                    ids, distances)
    return ids, distances
