#!/usr/bin/env python3
"""Collect the planning success rates of the runs in configs/runs.tsv.

Reads <evals>/<env>/<run>/job_<id>/<label>/metrics.json (written by eval.py through run_baseline.sh,
train_eval_daic.sbatch or train_eval_delftblue.sbatch) and timing.txt, and prints one CSV row per
(run, label, job): run, method, dataset, seed, label, success_rate, plan_time_per_call_s, job.
method, dataset and seed are the run's entries in configs/runs.tsv (method: pldm, dinowm,
lewam_nosigreg, inverse = SMWM, sigreg = LeWM, or policy, policy_goal, policy_delta, policy_delta_goal
= our model with its four head inputs). Run folders that are not in runs.tsv and results that cannot
be read are named on stderr and left out. Exit code 1 if --evals is not a folder or holds no result.
Read-only; stdlib only:
  python3 collect_baselines.py --evals $OUT/evals > baseline_evals.csv
(without --evals: the DAIC folder of our own baseline runs)
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = Path("/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines")


def main():
    ap = argparse.ArgumentParser(description="Collect the planning success rates of the runs in runs.tsv as CSV.")
    ap.add_argument("--evals", type=Path, default=B / "evals", help="the evals/ folder of an output root")
    ap.add_argument("--runs", type=Path, default=HERE / "configs" / "runs.tsv", help="run list (default: configs/runs.tsv)")
    args = ap.parse_args()
    if not args.evals.is_dir():
        sys.exit(f"collect_baselines: {args.evals} is not a folder (pass --evals <output root>/evals)")
    if not args.runs.is_file():
        sys.exit(f"collect_baselines: run list {args.runs} not found (pass --runs)")
    with open(args.runs, newline="") as f:
        runs = {row["run"]: row for row in csv.DictReader(f, delimiter="\t")}

    w = csv.writer(sys.stdout)
    w.writerow(["run", "method", "dataset", "seed", "label", "success_rate", "plan_time_per_call_s", "job"])
    n, unlisted, unreadable = 0, set(), []
    for metrics in sorted(args.evals.glob("*/*/job_*/*/metrics.json")):
        label_dir = metrics.parent
        job = label_dir.parent.name.removeprefix("job_")
        run = label_dir.parent.parent.name
        row = runs.get(run)
        if row is None:
            unlisted.add(run)
            continue
        try:
            sr = json.loads(metrics.read_text())["metrics"]["success_rate"]
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            unreadable.append(f"{metrics} ({type(e).__name__}: {e})")
            continue
        t = ""
        timing = label_dir / "timing.txt"
        if timing.exists():
            mt = re.search(r"plan_time_per_call: ([0-9.]+) s", timing.read_text())
            t = mt.group(1) if mt else ""
        w.writerow([run, row["method"], row["dataset"], row["seed"], label_dir.name, sr, t, job])
        n += 1

    for run in sorted(unlisted):
        print(f"collect_baselines: left out {run}: not in {args.runs}", file=sys.stderr)
    for item in unreadable:
        print(f"collect_baselines: left out unreadable {item}", file=sys.stderr)
    print(f"collect_baselines: {n} results from {args.evals}", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
