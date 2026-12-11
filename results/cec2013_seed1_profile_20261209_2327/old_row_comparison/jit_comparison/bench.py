"""Measure the shipped legacy blocked_update, switching only NUMBA_DISABLE_JIT."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import numba
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_info

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("restart", type=int)
p.add_argument("repeats", type=int)
args = p.parse_args()
out = Path(__file__).resolve().parent
repo = out.parents[3]
legacy = repo.parent / "HARVEST_deprecated"
sys.path.insert(0, str(legacy))
from FINAL_VERSION import HARVEST as legacy_harvest

jit = not numba.config.DISABLE_JIT
label = "jit" if jit else "python"
for helper in (legacy_harvest._screen_mixed, legacy_harvest._normalize_ties, legacy_harvest._insert):
    assert hasattr(helper, "py_func") == jit
prior = json.loads((out.parent / "timings.json").read_text())
k = prior["k"]
d = prior["dimension"]
db = sqlite3.connect(Path(prior["source"]).as_uri() + "?mode=ro&immutable=1", uri=True)
bounds = dict(db.execute("SELECT restart, n_archive FROM restarts"))
n_old, n = bounds[args.restart-1], bounds[args.restart]
data = db.execute("SELECT x FROM evals WHERE idx < ? ORDER BY idx", (n,))
x = np.frombuffer(b"".join(row[0] for row in data), dtype="<f8").reshape(n,d).copy()
db.close()
old_dist, old_ids = cKDTree(x[:n_old]).query(x[:n_old], k=k+1, workers=1)
keep = old_ids != np.arange(n_old)[:, None]
keep[keep.all(axis=1), -1] = False
ids = old_ids[keep].reshape(n_old,k).astype(np.int32)
distances = old_dist[keep].reshape(n_old,k)
inputs = (x, ids, distances)
def digest(arr):
    return hashlib.sha256(arr).hexdigest()
for a in inputs:
    a.flags.writeable = False
hashes = [digest(a) for a in inputs]
for r in prior["records"]:
    if r["restart"] == args.restart:
        assert r["arrays_sha256"] == hashes

warm_x = x[:52].copy()
warm_d, warm_i = cKDTree(warm_x[:40]).query(warm_x[:40], k=k+1, workers=1)
warm = (warm_x, warm_i[:,1:].astype(np.int32), np.ascontiguousarray(warm_d[:,1:]))
for a in warm:
    a.flags.writeable = False
legacy_harvest.blocked_update(*warm)
seconds = []
for repeat in range(args.repeats):
    start = time.perf_counter()
    idx, dist, counters = legacy_harvest.blocked_update(*inputs)
    elapsed = time.perf_counter() - start
    seconds.append(elapsed)
    print(f"Restart {args.restart} {label} {repeat+1}/{args.repeats}: {elapsed:.4f} s", flush=True)
actual = [digest(idx), digest(dist)]
rec = dict(restart=args.restart, jit_enabled=bool(jit), rows_old=n_old, rows_new=n-n_old,
           pairs=n_old*(n-n_old), seconds=seconds, median_seconds=float(np.median(seconds)),
           counters=counters, input_hashes=hashes, output_hashes=actual, numba=numba.__version__,
           numpy=np.__version__, python=sys.version.split()[0], pools=threadpool_info())
(out/f"restart_{args.restart}_{label}.json").write_text(json.dumps(rec,indent=2)+"\n")
