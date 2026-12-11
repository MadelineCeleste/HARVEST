"""Measure the two shipped old-row updates on the same recorded F18 restart."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy import __version__ as scipy_version
from scipy.spatial import cKDTree
import numba
from threadpoolctl import threadpool_info

output = Path(__file__).resolve().parent
repo = output.parents[2]
legacy = repo.parent / "HARVEST_deprecated"
sys.path[:0] = [str(repo), str(legacy)]
from harvest.DHNG import Tree
from FINAL_VERSION.HARVEST import blocked_update

database = legacy / "FINAL_VERSION/results/acceptance_floor_20261028_seeds1_50/runs/acceptance_00/F18/seed_001.sqlite"
db = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
bounds = dict(db.execute("SELECT restart, n_archive FROM restarts"))
dim, k = 10, 11
state = SimpleNamespace(n_dim=dim)


def starting_cache(points):
    distances, neighbors = cKDTree(points).query(points, k=k+1, workers=1)
    keep = neighbors != np.arange(len(points))[:, None]
    keep[keep.all(axis=1), -1] = False
    return (neighbors[keep].reshape(-1, k).astype(np.int32),
            distances[keep].reshape(-1, k))


def timed(func, *args):
    start = time.perf_counter()
    result = func(*args)
    return time.perf_counter() - start, result


def compare(restart, order):
    n_old, n = bounds[restart-1], bounds[restart]
    blobs = db.execute("SELECT x FROM evals WHERE idx < ? ORDER BY idx", (n,))
    x = np.frombuffer(b"".join(row[0] for row in blobs), dtype="<f8").reshape(n, dim).copy()
    ids, distances = starting_cache(x[:n_old])
    inputs = (x, ids, distances)
    for arr in inputs:
        arr.flags.writeable = False
    if restart == 1:
        warm_ids, warm_dist = starting_cache(x[:300])
        warm_inputs = (x[:400].copy(), warm_ids, warm_dist)
        for a in warm_inputs:
            a.flags.writeable = False
        for f in methods.values():
            f(*warm_inputs)
    seconds = {name: [] for name in methods}
    outputs = {}
    diagnostics = None
    for name in order:
        elapsed, result = timed(methods[name], *inputs)
        seconds[name].append(elapsed)
        outputs[name] = result[:2]
        if name == "deprecated":
            diagnostics = result[2]
        del result
        print(f"restart {restart}, {name}: {elapsed:.3f}s", flush=True)
    (ids_new, dist_new), (ids_old, dist_old) = outputs["rewrite"], outputs["deprecated"]
    row_difference = np.any(ids_new != ids_old, axis=1)
    max_delta = float(np.max(np.abs(dist_new - dist_old)))
    median = {key:float(np.median(v)) for key,v in seconds.items()}
    row = dict(restart=restart, n_old=n_old, n_new=n-n_old, n_pairs=n_old*(n-n_old),
               arrays_sha256=[hashlib.sha256(a).hexdigest() for a in inputs],
               pass_order=order, seconds=seconds, median_seconds=median,
               rewrite_over_deprecated=median["rewrite"]/median["deprecated"],
               rows_with_different_ids=int(row_difference.sum()),
               id_slots_different=int(np.count_nonzero(ids_new != ids_old)),
               distance_slots_different=int(np.count_nonzero(dist_new != dist_old)),
               max_absolute_distance_difference=max_delta,
               changed_rows=int(np.sum(np.any(ids_new != ids, axis=1))), deprecated_counters=diagnostics)
    print(json.dumps({key:row[key] for key in ("restart", "n_old", "n_new", "rows_with_different_ids", "max_absolute_distance_difference", "changed_rows")}),flush=True)
    return row


methods = {"rewrite": lambda x,i,d: Tree._update_old_rows(state,x,i,d),
           "deprecated": blocked_update}
results = dict(source=str(database), dimension=dim, k=k, threadpools=threadpool_info(),
               python=sys.version.split()[0], numpy=np.__version__, scipy=scipy_version, numba=numba.__version__,
               protocol="Recorded archived F18 seed 1 coordinates and restart boundaries. Exact previous kNN cache rebuilt via cKDTree, shared by both methods. Initialization, query, I/O and warm-up excluded. Wall times taken sequentially.",
               records=[])
for restart, order in [(1, ["deprecated","rewrite","rewrite","deprecated","deprecated","rewrite"]),
                       (7, ["rewrite","deprecated","deprecated","rewrite","rewrite","deprecated"]),
                       (23, ["deprecated","rewrite"])]:
    results["records"].append(compare(restart,order))
    tmp = output / "timings.tmp"
    tmp.write_text(json.dumps(results,indent=2)+"\n")
    tmp.replace(output / "timings.json")
