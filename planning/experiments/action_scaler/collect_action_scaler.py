#!/usr/bin/env python3
"""Collect the action-scaler check: one CSV row per (run, label), compared with the paper's numbers.

Reads <root>/<eval_env>/<run>/job_<id>/<label>/{metrics.json, scaler.json, eval.log, timing.txt} (written by
eval_action_scaler.sbatch). Of several jobs with a result for one label the first job is used (the smallest
job id, as in the paper's tables). The paper's numbers come from paper_reacher_mix.csv (this folder): the
evals behind the paper's tables, selected from h1_evals_all.csv with the paper's rule. CSV on stdout:
  run, method, seed, label, action_stats, mode, n_steps, success_rate, paper_label, paper_success_rate,
  difference, action_std, plan_time_per_call_s, job
On stderr, per run: each label against the paper; then the checks (paper_ labels, the paper's setting)
and the mean difference of the train_ labels (see the decision rule in README.md).
Read-only; standard library only:
  python3 collect_action_scaler.py [--root /scratch/$USER/smwm-action-scaler] > action_scaler.csv
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STD_RE = re.compile(r"action scaler from the (\w+) statistics: mean \[[^]]*\], std \[([^]]*)\]")


def job_order(job):
    return (0, int(job), "") if job.isdigit() else (1, 0, job)


def main():
    ap = argparse.ArgumentParser(description="Collect the action-scaler check as CSV.")
    ap.add_argument("--root", type=Path, default=Path(f"/scratch/{os.environ.get('USER', '')}/smwm-action-scaler"))
    ap.add_argument("--paper", type=Path, default=HERE / "paper_reacher_mix.csv")
    args = ap.parse_args()
    if not args.root.is_dir():
        sys.exit(f"collect_action_scaler: {args.root} is not a folder (pass --root)")
    paper, run_info = {}, {}
    with open(args.paper, newline="") as f:
        for r in csv.DictReader(f):
            paper[(r["run"], r["label"])] = float(r["success_rate"])
            run_info[r["run"]] = (r["method"], r["seed"])

    first = {}  # (env, run, label) -> (job, label dir)
    for metrics in args.root.glob("*/*/job_*/*/metrics.json"):
        d = metrics.parent
        env, run, job = d.parent.parent.parent.name, d.parent.parent.name, d.parent.name.removeprefix("job_")
        key = (env, run, d.name)
        if key not in first or job_order(job) < job_order(first[key][0]):
            first[key] = (job, d)
    if not first:
        sys.exit(f"collect_action_scaler: no results under {args.root}")

    cols = ["run", "method", "seed", "label", "action_stats", "mode", "n_steps", "success_rate", "paper_label",
            "paper_success_rate", "difference", "action_std", "plan_time_per_call_s", "job"]
    rows = []
    for (env, run, label), (job, d) in first.items():
        result = json.loads((d / "metrics.json").read_text())
        want = json.loads((d / "scaler.json").read_text()) if (d / "scaler.json").exists() else {}
        log = (d / "eval.log").read_text(errors="replace") if (d / "eval.log").exists() else ""
        m_std = STD_RE.search(log)
        timing = (d / "timing.txt").read_text() if (d / "timing.txt").exists() else ""
        m_t = re.search(r"plan_time_per_call: ([0-9.]+) s", timing)
        method, seed = run_info.get(run, ("", re.sub(r".*_seed", "", run)))
        paper_label = label.split("_", 1)[1] if "_" in label else label
        sr = float(result["metrics"]["success_rate"])
        ref = paper.get((run, paper_label))
        row = {"run": run, "method": method, "seed": seed, "label": label,
               "action_stats": result.get("action_stats", ""), "mode": want.get("mode", ""),
               "n_steps": want.get("n_steps", ""), "success_rate": sr, "paper_label": paper_label,
               "paper_success_rate": "" if ref is None else ref,
               "difference": "" if ref is None else round(sr - ref, 1),
               "action_std": m_std.group(2).replace(" ", "") if m_std else "",
               "plan_time_per_call_s": m_t.group(1) if m_t else "", "job": job}
        if row["action_stats"] != want.get("action_stats", row["action_stats"]):
            print(f"collect_action_scaler: {d}: planned with {row['action_stats']!r}, intended "
                  f"{want.get('action_stats')!r}; left out", file=sys.stderr)
            continue
        rows.append(row)
    # the job's order: per run the checks, then the train_ labels by iterations (plain CEM before warm-start)
    rows.sort(key=lambda r: (r["run"], not r["label"].startswith("paper_"),
                             -int(r["n_steps"] or 0), r["mode"] != "cem", r["label"]))
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow([r[c] for c in cols])

    print(f"{'run':<52} {'label':<13} {'stats':<5} {'rate':>5} {'paper':>5} {'diff':>5}  action std", file=sys.stderr)
    for r in rows:
        print(f"{r['run']:<52} {r['label']:<13} {r['action_stats']:<5} {r['success_rate']:>5g} "
              f"{r['paper_success_rate']:>5} {r['difference']:>5}  {r['action_std']}", file=sys.stderr)
    checks = [r for r in rows if r["label"].startswith("paper_") and r["difference"] != ""]
    if checks:
        worst = max(abs(r["difference"]) for r in checks)
        print(f"\nchecks (paper's setting): {len(checks)} evals, largest difference to the paper {worst:g} points "
              f"({'within' if worst <= 3 else 'OUTSIDE'} the 3 points of the decision rule)", file=sys.stderr)
    diffs = [r["difference"] for r in rows if r["label"].startswith("train_") and r["difference"] != ""]
    if diffs:
        print(f"train statistics: {len(diffs)} evals, mean difference to the paper {statistics.fmean(diffs):+.1f} "
              f"points (min {min(diffs):+g}, max {max(diffs):+g})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
