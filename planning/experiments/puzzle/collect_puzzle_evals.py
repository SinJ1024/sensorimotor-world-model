#!/usr/bin/env python3
"""Print the planning evals of the Puzzle runs as csv. Run it on DelftBlue.

Reads <root>/<run>/job_<id>/<label>/metrics.json and timing.txt, the files that
train_eval_puzzle.sbatch writes. An eval that has not finished has no metrics.json and is left out.

Labels: policy   the policy head alone
        cem<n>   plain CEM with n iterations
        mean<n>  CEM with n iterations, started from the head's proposal (warm-start)

Usage: collect_puzzle_evals.py [<root>] > puzzle_evals_delftblue.csv
       <root> defaults to /scratch/$USER/smwm-warmstart-eval/ogbpuzzle
"""
import json
import os
import re
import sys
from pathlib import Path

CLUSTER, GPU = "DelftBlue", "A100"  # every Puzzle run used the gpu-a100 partition
VARIANTS = ["noact", "noact_goalfinal", "noact_goal5", "noact_delta", "noact_delta_goalfinal", "noact_delta_goal5"]
KINDS = ["policy", "cem", "mean"]


def run_key(run):
    """Sort by seed, then by head input in the order of the tables."""
    m = re.match(r"puzzle_policy_mlp_c2k1_(.+)_seed(\d+)$", run)
    if not m or m.group(1) not in VARIANTS:
        return (10 ** 6, len(VARIANTS), run)
    return (int(m.group(2)), VARIANTS.index(m.group(1)), run)


def label_key(label):
    m = re.match(r"([a-z]+)(\d*)$", label)
    kind, n = (m.group(1), int(m.group(2) or 0)) if m else (label, 0)
    return (KINDS.index(kind) if kind in KINDS else len(KINDS), n, label)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1
                else f"/scratch/{os.environ['USER']}/smwm-warmstart-eval/ogbpuzzle")
    rows = []
    for metrics in root.glob("*/job_*/*/metrics.json"):
        folder = metrics.parent
        run, job, label = folder.parts[-3], folder.parts[-2][len("job_"):], folder.name
        rate = json.loads(metrics.read_text())["metrics"]["success_rate"]
        timing = folder / "timing.txt"
        text = timing.read_text() if timing.exists() else ""
        per_call = re.search(r"plan_time_per_call: ([\d.]+) s", text)
        wall = re.search(r"wall (\d+) s", text)
        rows.append((run_key(run), job, label_key(label), run, label, rate,
                     per_call.group(1) if per_call else "", wall.group(1) if wall else ""))
    rows.sort()
    print("cluster,gpu,run,job,label,success_rate,plan_time_per_call_s,wall_s")
    for _, job, _, run, label, rate, per_call, wall in rows:
        print(f"{CLUSTER},{GPU},{run},{job},{label},{rate:.1f},{per_call},{wall}")
    print(f"{len(rows)} evals of {len({r[3] for r in rows})} runs under {root}", file=sys.stderr)


if __name__ == "__main__":
    main()
