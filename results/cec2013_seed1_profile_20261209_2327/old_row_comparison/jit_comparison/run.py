"""Run each job in its own process, with a single active job and a single BLAS thread."""
import json
import os
from pathlib import Path
import subprocess
import sys
out = Path(__file__).resolve().parent
env = dict(os.environ, NUMBA_CACHE_DIR="/tmp/harvest-f18-update-numba", MPLCONFIGDIR="/tmp/harvest-matplotlib",
           PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
summary = []
for restart, jit_off_times in [(1,3),(5,1),(7,1)]:
    for mode,repeats in [("0",3),("1",jit_off_times)]:
        print(f"Starting restart {restart}, NUMBA_DISABLE_JIT={mode}", flush=True)
        subprocess.run([sys.executable,"-Bu",str(out/"bench.py"),str(restart),str(repeats)],
                       env=dict(env,NUMBA_DISABLE_JIT=mode),check=True)
    by_name = {mode:json.loads((out/f"restart_{restart}_{mode}.json").read_text())
               for mode in ("python","jit")}
    a,b = by_name["python"],by_name["jit"]
    for key in ("input_hashes","output_hashes","counters"):
        assert a[key] == b[key], (restart,key)
    summary.append(dict(restart=restart, n_old=a["rows_old"], n_new=a["rows_new"], pairs=a["pairs"],
                        jit_seconds=b["median_seconds"], python_seconds=a["median_seconds"],
                        speedup=a["median_seconds"]/b["median_seconds"], same_outputs_and_work=True,
                        exact_distance_checks=a["counters"]["verified"]))
    print(summary[-1],flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
