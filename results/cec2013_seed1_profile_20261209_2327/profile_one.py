"""Profile one run of the existing HARVEST benchmark runner in a fresh process."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import wraps
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import sys
import time
import traceback

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("function", type=int)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
tag = f"F{args.function:02d}"
raw_path = out / f"{tag}.json"
def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

from harvest import harvest_main as hm
from harvest.tests.run_cec2013 import CEC2013Function, run_one

inclusive, exclusive, calls = Counter(), Counter(), Counter()
active = None

def measure(obj, attr, name):
    original = getattr(obj, attr)
    @wraps(original)
    def measured(*a, **kw):
        global active
        parent, active = active, name
        start = time.perf_counter()
        try:
            return original(*a, **kw)
        finally:
            elapsed = time.perf_counter() - start
            inclusive[name] += elapsed
            exclusive[name] += elapsed
            if parent is not None:
                exclusive[parent] -= elapsed
            calls[name] += 1
            active = parent
    setattr(obj, attr, measured)

for obj, attr, name in (
    (hm.HarvestOptima, "_uniform", "sampling.draw"),
    (hm.hv, "hv_clustering", "hvc.cluster"),
    (hm.hv, "cKDTree", "index.oracle_tree"),
    (hm.hv, "affine_rank_check", "incubation.affine_rank"),
    (hm.in_le, "incubation", "incubation.companions"),
    (hm.cmaes.CMAES_opt, "optimize", "cma.optimize"),
    (hm.cmaes.CMAES_opt, "set_CMAEvolSetup", "cma.setup"),
    (hm.ells, "fit_MVEE", "fit.mvee"),
    (hm.ells, "quadratic_core", "fit.quadratic"),
    (hm.dhng.Tree, "update_ckdtree", "index.kd_update"),
    (hm.dhng.Tree, "update_hnsw", "index.hnsw_update"),
    (hm.dhng.Tree, "_update_old_rows", "index.hnsw_old_rows"),
    (hm.dhng.Tree, "_merge_new_kd", "index.kd_merge_old"),
    (hm.dhng.Tree, "_archive_neighbors", "index.query_neighbors"),
    (hm.dhng, "build_dhng", "dhng.successors"),
    (hm.dhng, "propagate_ownership", "mass.propagation"),
    (hm.ells, "shrink_and_assign_cores", "geometry.shrink_and_assign"),
    (hm.ells, "compute_pure_owners", "purity.labels"),
    (hm.Evaluator, "eval", "evaluation.batch"),
    (CEC2013Function, "find_optima", "scoring.recovery"),
):
    measure(obj, attr, name)

history = []
original_restart = hm.HarvestOptima.restart
progress_time = 0.
def record_restart(opt):
    global progress_time
    start = time.perf_counter()
    try:
        return original_restart(opt)
    finally:
        s = dict(attempt=len(history)+1, completed=opt.n_restarts, fe=opt.evaluate.func_evals,
                 elites=len(opt.archive.optima["y"]), seconds=time.perf_counter()-start)
        history.append(s)
        if time.perf_counter() - progress_time > 30:
            print(json.dumps(s), flush=True)
            progress_time = time.perf_counter()
hm.HarvestOptima.restart = record_restart

bench = CEC2013Function(args.function)
measure(bench, "f", "objective.cec")
begin = datetime.now(timezone.utc)
cpu = time.process_time()
try:
    result = run_one(bench, args.seed)
except Exception as error:
    write_json(raw_path, dict(status="error",function=args.function,seed=args.seed,
                              error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc(),
                              checkpoints=history))
    raise
cpu = time.process_time() - cpu
end = datetime.now(timezone.utc)
grouped = Counter()
for name, seconds in exclusive.items():
    grouped[name.split(".")[0]] += seconds
grouped["other"] = result["elapsed_seconds"] - sum(grouped.values())
assert min(grouped.values()) > -1e-5, grouped
assert calls["objective.cec"] == result["fe"], (calls["objective.cec"],result)
source = Path(hm.__file__).resolve().parent
result.update(status="complete",dimension=bench.get_n_dim(),started_utc=begin.isoformat(),
              finished_utc=end.isoformat(),cpu_seconds=cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              phase_seconds=dict(grouped), detail_exclusive_seconds=dict(exclusive),detail_inclusive_seconds=dict(inclusive),
              calls=dict(calls),checkpoints=history,
              source_sha256={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.rglob("*.py"))},
              python=sys.version.split()[0],versions={n:importlib.metadata.version(n) for n in ("numpy","scipy","cma","scikit-learn","hnswlib")})
write_json(raw_path,result)
print(json.dumps({k:result[k] for k in ("function","found","total","fe","elapsed_seconds","peak_rss_mib")}),flush=True)
