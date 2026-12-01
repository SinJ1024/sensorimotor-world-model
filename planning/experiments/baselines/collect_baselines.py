#!/usr/bin/env python3
"""Collect the planning success rates of the baseline runs on DAIC.

Reads <evals>/<env>/<run>/job_<id>/<label>/metrics.json (written by eval.py through
train_eval_daic.sbatch) and timing.txt, and prints one CSV row per (run, label, job):
run, method, dataset, seed, label, success_rate, plan_time_per_call_s, job.
Read-only; stdlib only. Run on the DAIC login node:
  python3 collect_baselines.py [--evals /tudelft.net/.../baselines/evals] > baseline_evals.csv
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

B = Path("/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines")
RUN_RE = re.compile(r"^(?P<dataset>.+?)_(?P<method>pldm|dinowm|lewam_nosigreg|lewam|sigreg|inverse_lambda_[0-9p]+"
                    r"|policy_mlp_c2k1_noact_goalfinal)_seed(?P<seed>\d+)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=Path, default=B / "evals")
    args = ap.parse_args()
    w = csv.writer(sys.stdout)
    w.writerow(["run", "method", "dataset", "seed", "label", "success_rate", "plan_time_per_call_s", "job"])
    for metrics in sorted(args.evals.glob("*/*/job_*/*/metrics.json")):
        label_dir = metrics.parent
        job = label_dir.parent.name.removeprefix("job_")
        run = label_dir.parent.parent.name
        m = RUN_RE.match(run)
        if not m:
            continue
        try:
            sr = json.loads(metrics.read_text())["metrics"]["success_rate"]
        except (KeyError, json.JSONDecodeError):
            continue
        t = ""
        timing = label_dir / "timing.txt"
        if timing.exists():
            mt = re.search(r"plan_time_per_call: ([0-9.]+) s", timing.read_text())
            t = mt.group(1) if mt else ""
        w.writerow([run, m["method"], m["dataset"], m["seed"], label_dir.name, sr, t, job])


if __name__ == "__main__":
    main()
