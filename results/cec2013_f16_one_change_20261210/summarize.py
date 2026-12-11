import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
SEEDS = set(range(1, 51))
VARIANTS = ("hv_support", "mvee_floor", "volume_gate")
HISTORICAL = {
    "baseline": ROOT.parent / "cec2013_full_shared_box_20261210_0149" / "runs.jsonl",
    "all_three": ROOT.parent / "cec2013_f08_f20_hv_geometry_mvee_20261210_1031" / "runs.jsonl",
}


def load_runs(path, *, historical, require_complete):
    rows = {}
    if path.exists():
        with path.open() as stream:
            for lineno, line in enumerate(stream, start=1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not historical and not require_complete and not line.endswith("\n"):
                        break  # The running benchmark may still be appending its last record.
                    raise
                if historical and row["function"] != 16:
                    continue
                seed, found = row["seed"], row["found"]
                if (
                    row["function"] != 16 or type(seed) is not int or seed not in SEEDS
                    or seed in rows or type(found) is not int or not 0 <= found <= 6
                    or row["total"] != 6 or not math.isclose(row["pr"], found / 6)
                    or row["fe_budget"] != 400_000 or row["accuracy"] != 1e-5
                ):
                    raise ValueError(f"{path}:{lineno}: invalid or duplicate F16 run for seed {seed}")
                rows[seed] = row
    if historical and rows.keys() != SEEDS:
        raise ValueError(f"Historical reference {path} is missing seeds {sorted(SEEDS - rows.keys())}")
    return rows


def metrics(rows, seeds):
    runs = [rows[seed] for seed in sorted(seeds)]
    return {
        "runs": len(runs),
        "total_peaks": sum(r["found"] for r in runs),
        "peak_count_histogram": dict(sorted(Counter(r["found"] for r in runs).items())),
        "mean_pr": fmean(r["pr"] for r in runs) if runs else None,
        "mean_elapsed_seconds": fmean(r["elapsed_seconds"] for r in runs) if runs else None,
    }


def paired(before, after):
    seeds = sorted(before.keys() & after.keys())
    deltas = {s: after[s]["found"] - before[s]["found"] for s in seeds}
    gained = sum(max(0, d) for d in deltas.values())
    lost = sum(max(0, -d) for d in deltas.values())
    return {
        "matched_seeds": len(seeds),
        "better_seeds": [s for s, d in deltas.items() if d > 0],
        "worse_seeds": [s for s, d in deltas.items() if d < 0],
        "unchanged_seeds": sum(d == 0 for d in deltas.values()),
        "peaks_gained": gained,
        "peaks_lost": lost,
        "net_peaks": gained - lost,
        "baseline_mean_pr": fmean(before[s]["pr"] for s in seeds) if seeds else None,
        "variant_mean_pr": fmean(after[s]["pr"] for s in seeds) if seeds else None,
        "delta_mean_pr": (gained - lost) / (6 * len(seeds)) if seeds else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Summarize paired F16 one-change runs on seeds 1–50.")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    paths = {**HISTORICAL, **{name: ROOT / name / "runs.jsonl" for name in VARIANTS}}
    runs = {
        name: load_runs(path, historical=name in HISTORICAL, require_complete=args.require_complete)
        for name, path in paths.items()
    }
    new_runs = sum(len(runs[name]) for name in VARIANTS)
    common = set.intersection(*(set(rows) for rows in runs.values()))
    summary = {
        "function": 16,
        "expected_seeds_per_arm": 50,
        "new_runs_completed": new_runs,
        "new_runs_expected": 150,
        "complete": common == SEEDS,
        "arms": {
            name: {**metrics(rows, rows), "missing_seeds": sorted(SEEDS - rows.keys())}
            for name, rows in runs.items()
        },
        "paired_vs_baseline": {
            name: paired(runs["baseline"], runs[name]) for name in (*VARIANTS, "all_three")
        },
        "all_arms_common_seeds": {
            "seeds": sorted(common),
            "metrics": {name: metrics(rows, common) for name, rows in runs.items()},
        },
    }
    if common == SEEDS:
        comparisons = summary["paired_vs_baseline"]
        isolated_sum = sum(comparisons[name]["net_peaks"] for name in VARIANTS)
        observed = comparisons["all_three"]["net_peaks"]
        summary["combined_vs_single_changes"] = {
            "sum_of_isolated_net_peaks": isolated_sum,
            "all_three_net_peaks": observed,
            "all_three_minus_sum_of_isolated_net_peaks": observed - isolated_sum,
        }

    with NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as tmp:
        json.dump(summary, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, ROOT / "summary.json")
    print(f"F16: {new_runs}/150 new runs, {len(common)} seeds completed in every arm")
    if args.require_complete and common != SEEDS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
