"""Run HARVEST on CEC2013 and print one JSON result per function and seed"""

##USAGE##
#>pythonn -m harvest.tests.run_cec2013 {1..20} --seeds {1..50} --workers 8 > rewrite_cec2013_w8.jsonl

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from time import perf_counter

from harvest.harvest_main import BudgetExceeded, HarvestOptima
from harvest.tests.cec2013 import CEC2013Function

def run_one(bench: CEC2013Function, seed: int):
    """Run one function and seed with the CEC2013 budget and peak tolerance"""
    budget = bench.get_fe_budget()
    total = bench.get_n_opt()
    accuracy = 1e-5

    def count_peaks(opt):
        elites = opt.archive.optima
        x_real = opt.evaluate.to_real_coords(elites["x"])
        found, _ = bench.find_optima(x_real, elites["y"], accuracy)
        return found

    started = perf_counter()
    opt = HarvestOptima(
        bench.get_n_dim(), bench.f, bench.get_bounds(), budget, master_seed=seed
    )
    found = 0
    reason = "budget"
    try:
        while opt.evaluate.func_evals < budget:
            opt.restart()
            found = count_peaks(opt)
            if found == total:
                reason = "all_optima_found"
                break
    except BudgetExceeded:
        found = count_peaks(opt)

    elapsed = perf_counter() - started
    return {
        "function": bench.n,
        "seed": seed,
        "accuracy": accuracy,
        "found": found,
        "total": total,
        "pr": found / total,
        "fe": opt.evaluate.func_evals,
        "fe_budget": budget,
        "completed_restarts": opt.n_restarts,
        "stopping_reason": reason,
        "elapsed_seconds": elapsed,
    }


def _run_pair(function, seed):
    return run_one(CEC2013Function(function), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("functions", type=int, nargs="+", choices=range(1, 21),
                        metavar="FUNCTION", help="CEC2013 function numbers (1–20)")
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", default=[1],
                        metavar="SEED", help="master seeds (default 1)")
    parser.add_argument("--workers", type=int, default=1,
                        help="maximum number of function/seed pairs to run at once (default 1)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    # Spawned workers inherit these limits before they import numerical libraries.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        runs = [pool.submit(_run_pair, function, seed)
                for function in args.functions for seed in args.seeds]
        for run in as_completed(runs):
            result = run.result()
            result["workers"] = args.workers
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
