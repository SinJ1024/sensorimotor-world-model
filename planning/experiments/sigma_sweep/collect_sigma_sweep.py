#!/usr/bin/env python3
"""Read-only collector of the initial-sigma sweep (eval_sigma_sweep.sbatch): one CSV row per evaluated label.

For every label the first job (lowest job id) with a metrics.json counts, as in the other collectors. The
settings come from the sweep.json that the job wrote next to the label's eval.yaml (check_configs.py compared
the two before the eval ran). A summary goes to stderr: per run the success rate on the validation tasks
(rows: initial sigma, columns: CEM iterations) for the warm-start and for plain CEM, the check evals on the
paper's tasks next to the paper's numbers, and the GPU time the evals took.

Usage: python3 collect_sigma_sweep.py [out.csv] [--root /scratch/$USER/smwm-sigma-sweep]
From the Mac: ssh delftblue 'python3 -' < collect_sigma_sweep.py > sigma_sweep.csv   (not ssh -n: it empties stdin)
Standard library only.
"""
import argparse
import csv
import getpass
import json
import re
import sys
from pathlib import Path

# The paper's seed-0 results of the same runs on the paper's tasks at sigma 1: results/h1_evals_all.csv of the
# paper (Push-T, Cube: speed-bench jobs 1241942, 1241973) and experiments/puzzle/puzzle_evals_delftblue.csv
# (Puzzle: jobs 1555171, 1555173). Repeated evals of one run and label agree within 0-3 points (42 of the 55
# repeats in h1_evals_all.csv are identical), so a difference of more than 3 points means the pipeline differs.
PAPER = {
    "pusht_policy_mlp_c2k1_noact_goalfinal_seed0": {"mean5": 84.0, "cem5": 68.0},
    "cube_policy_mlp_c2k1_noact_goalfinal_seed0": {"mean5": 90.0, "cem5": 82.0},
    "puzzle_policy_mlp_c2k1_noact_goalfinal_seed0": {"mean5": 43.0, "cem5": 37.0},
    "puzzle_policy_mlp_c2k1_noact_delta_goalfinal_seed0": {"mean5": 29.0, "cem5": 38.0},
}
TOLERANCE = 3.0
COLUMNS = ["eval_env", "run", "training_seed", "task_set", "mode", "n_steps", "var_scale", "label", "success_rate",
           "job", "task_seed", "cem_seed", "plan_time_per_call", "wall_s", "valid_starts"]
TIMING = re.compile(r"plan_time_per_call: ([0-9.]+) s .*; wall (\d+) s")
VALID = re.compile(r"^(\d+) valid starting points found", re.M)


def read_label(label_dir):
    sweep = json.loads((label_dir / "sweep.json").read_text())
    metrics = json.loads((label_dir / "metrics.json").read_text())
    row = {key: sweep.get(key) for key in COLUMNS if key in sweep}
    row["success_rate"] = float(metrics["metrics"]["success_rate"])
    row["job"] = label_dir.parent.name[len("job_"):]
    timing = label_dir / "timing.txt"
    m = TIMING.search(timing.read_text()) if timing.is_file() else None
    row["plan_time_per_call"], row["wall_s"] = (float(m.group(1)), int(m.group(2))) if m else (None, None)
    log = label_dir / "eval.log"
    m = VALID.search(log.read_text(errors="replace")) if log.is_file() else None
    row["valid_starts"] = int(m.group(1)) if m else None
    return row


def collect(root):
    rows = {}
    for run_dir in sorted(p for p in root.glob("*/*") if p.is_dir()):
        jobs = [p for p in run_dir.glob("job_*") if p.name[len("job_"):].isdigit()]   # job_manual = dry runs
        for job in sorted(jobs, key=lambda p: int(p.name[len("job_"):])):
            for label_dir in sorted(p for p in job.iterdir() if p.is_dir()):
                key = (run_dir.parent.name, run_dir.name, label_dir.name)
                if key in rows or not (label_dir / "metrics.json").is_file() or not (label_dir / "sweep.json").is_file():
                    continue
                rows[key] = read_label(label_dir)
    return [rows[key] for key in sorted(rows)]


def grid(rows, mode, out):
    sub = [r for r in rows if r["mode"] == mode]
    if not sub:
        return
    iters = sorted({r["n_steps"] for r in sub})
    sigmas = sorted({r["var_scale"] for r in sub})
    cell = {(r["var_scale"], r["n_steps"]): r["success_rate"] for r in sub}
    name = "warm-start" if mode == "mean" else "plain CEM"
    print(f"  {name:<14}" + "".join(f"{'it ' + str(n):>7}" for n in iters), file=out)
    for s in sigmas:
        values = [cell.get((s, n)) for n in iters]
        print(f"  sigma {s:<8g}" + "".join("      -" if v is None else f"{v:7.0f}" for v in values), file=out)


def summary(rows, out):
    by_run = {}
    for r in rows:
        by_run.setdefault((r["eval_env"], r["run"]), []).append(r)
    for (env, run), rs in sorted(by_run.items()):
        val = [r for r in rs if r["task_set"] == "val"]
        print(f"\n{run} ({env})", file=out)
        if val:
            starts = sorted({r["valid_starts"] for r in val if r["valid_starts"]})
            overlap = f", expected overlap with the paper's 100 tasks {1e4 / (starts[0] - 1):.1f}" if starts else ""
            print(f" validation tasks (task seed {val[0]['task_seed']}, {starts[0] if starts else '?'} valid starts"
                  f"{overlap}), CEM seed {val[0]['cem_seed']}", file=out)
            grid(val, "mean", out)
            grid(val, "cem", out)
        for r in sorted((r for r in rs if r["task_set"] == "paper"), key=lambda r: r["label"]):
            ref = PAPER.get(run, {}).get(f"{r['mode']}{r['n_steps']}")
            verdict = "no paper number" if ref is None else (
                f"paper {ref:.0f}: " + ("same pipeline" if abs(r["success_rate"] - ref) <= TOLERANCE else "DIFFERS"))
            print(f" check on the paper's tasks {r['label']}: {r['success_rate']:.0f} ({verdict})", file=out)
        wall = [r["wall_s"] for r in rs if r["wall_s"] is not None]
        print(f" {len(rs)} evals, {sum(wall) / 3600:.1f} h of eval time", file=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", help="CSV file (default: stdout)")
    ap.add_argument("--root", type=Path, default=Path(f"/scratch/{getpass.getuser()}/smwm-sigma-sweep"),
                    help="holds <eval env>/<run>/job_<id>/<label>/")
    args = ap.parse_args()
    rows = collect(args.root)
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: ("" if r.get(k) is None else r[k]) for k in COLUMNS})
    if args.out:
        out.close()
    if not rows:
        print(f"no results under {args.root}", file=sys.stderr)
    summary(rows, sys.stderr)


if __name__ == "__main__":
    main()
