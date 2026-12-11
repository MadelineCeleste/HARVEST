"""Replay the three saved F18 cases with a common, single-thread numerical stack."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_info
from tree_screen import _update_old_rows as tree_update
from dense_screen import exact_block_update

out = Path(__file__).resolve().parent
repo = out.parents[3]
sys.path.insert(0, str(repo))
from harvest.DHNG import Tree
previous = json.loads((out.parent / "timings.json").read_text())
db = sqlite3.connect(Path(previous["source"]).as_uri() + "?mode=ro&immutable=1", uri=True)
d, k = previous["dimension"], previous["k"]
state = SimpleNamespace(n_dim=d)
methods = {"original": lambda x,i,r: Tree._update_old_rows(state,x,i,r),
           "tree": lambda x,i,r: tree_update(state,x,i,r),
           "dense": exact_block_update}
results = dict(dimension=d, k=k, numpy=np.__version__, scipy=scipy.__version__,
               pools=threadpool_info(), cases=[])

for case in previous["records"]:
    n_old, n_new = case["n_old"], case["n_new"]
    n = n_old + n_new
    data = db.execute("SELECT x FROM evals WHERE idx < ? ORDER BY idx", (n,))
    x = np.frombuffer(b"".join(row[0] for row in data), dtype="<f8").reshape(n,d).copy()
    old_d, old_i = cKDTree(x[:n_old]).query(x[:n_old], k=k+1, workers=1)
    keep = old_i != np.arange(n_old)[:, None]
    keep[keep.all(axis=1), -1] = False
    ids = old_i[keep].reshape(n_old,k).astype(np.int32)
    distances = old_d[keep].reshape(n_old,k)
    del old_i, old_d, keep
    inputs = (x, ids, distances)
    for arr in inputs:
        arr.flags.writeable = False
    digest = [hashlib.sha256(a).hexdigest() for a in inputs]
    assert digest == case["arrays_sha256"]
    print(f"Restart {case['restart']}: input SHA-256 digests verified",flush=True)
    order = ["tree","original","dense","dense","tree","original","original","dense","tree"] if case["restart"] < 23 else ["tree","dense","original"]
    seconds = {name: [] for name in methods}
    outputs = {}
    for name in order:
        start = perf_counter()
        values = methods[name](*inputs)
        elapsed = perf_counter() - start
        seconds[name].append(elapsed)
        outputs[name] = values
        print(f"{name:10s} {elapsed:.3f}s",flush=True)
    checks = {}
    old_ids, old_dist = outputs["original"]
    for name,(result_ids,result_dist) in outputs.items():
        checks[name] = dict(id_mismatches=int(np.count_nonzero(result_ids != old_ids)),
                            distance_bits_different=int(np.count_nonzero(result_dist.view(np.uint64) != old_dist.view(np.uint64))),
                            max_absolute_distance_difference=float(np.max(np.abs(result_dist-old_dist))))
    medians = {name:float(np.median(v)) for name,v in seconds.items()}
    row = dict(restart=case["restart"],n_old=n_old,n_new=n_new, input_sha256=digest, pass_order=order,
               seconds=seconds, medians=medians, reference_comparison=checks,
               speedup=medians["original"]/medians["tree"])
    results["cases"].append(row)
    (out/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(checks,flush=True)
