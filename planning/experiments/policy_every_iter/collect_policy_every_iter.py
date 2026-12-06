#!/usr/bin/env python3
"""Read-only collector of the policy-every-iteration evals (eval_policy_every_iter.sbatch).

CSV on stdout (or into out.csv): one row per evaluated label, the first job (lowest job id) with a
metrics.json counts, as in the other collectors. Each row has the success rate, the paper's seed-0 number of
the same label where there is one, and a summary of the CEM trace over the label's 200 plans (100 tasks x 2
planning calls): how much of the returned plan lies outside the action blocks of the training file, its
distance from the head's proposal, and how often the world model scores the returned plan below the proposal.

On stderr, per dataset:
  1. success rate (rows: label kind, columns: CEM iterations) and the check of the mean / cem labels against the
     paper's seed-0 numbers (more than 3 points apart: the job does not plan like the paper's evals);
  2. paired comparisons on the same tasks: the repeated warm-start (rep) against the warm-start (mean) at the
     same iterations, the tasks that change between two identical evals (the noise of these comparisons); every
     variant against the warm-start at the same iterations; and the warm-start at 30 iterations against its
     own best budget: tasks won, tasks lost and the exact two-sided sign test on the tasks that differ;
  3. the trace of the returned plans by iterations (the hypothesis: more blocks the model has not seen, a
     lower model cost than the proposal's, a lower success);
  4. for the warm-start's fall: the trace at 30 iterations of the tasks solved at its best budget and lost at 30,
     against the tasks solved at both (and how many of the lost tasks also change between mean30 and rep30).

Usage: python3 collect_policy_every_iter.py [out.csv] [--root /scratch/$USER/smwm-policy-every-iter]
From the Mac: ssh delftblue '<eval python> -' < collect_policy_every_iter.py > every_iter.csv
Needs numpy (cem_trace.npz).
"""
import argparse
import csv
import getpass
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

# The paper's seed-0 results of the same runs on the same tasks (results/h1_evals_all.csv of the paper, first
# job: Push-T 1241942, Cube 1241973, Reacher-PD 1121849). Repeated evals of one run and label agree within 0-3
# points (42 of the 55 repeats in h1_evals_all.csv are identical).
PAPER = {
    "pusht_policy_mlp_c2k1_noact_goalfinal_seed0": {
        "mean1": 71, "mean2": 77, "mean3": 78, "mean5": 84, "mean10": 87, "mean20": 83, "mean30": 80,
        "cem5": 68, "cem10": 80, "cem20": 79, "cem30": 79},
    "cube_policy_mlp_c2k1_noact_goalfinal_seed0": {
        "mean1": 77, "mean2": 82, "mean3": 82, "mean5": 90, "mean10": 92, "mean20": 91, "mean30": 89,
        "cem5": 82, "cem10": 86, "cem20": 82, "cem30": 77},
    "reacher_mix_policy_mlp_c2k1_noact_goalfinal_seed0": {
        "mean1": 72, "mean2": 67, "mean3": 72, "mean5": 73, "mean10": 73, "mean20": 62, "mean30": 59,
        "cem5": 75, "cem10": 68, "cem20": 62, "cem30": 65},
}
TOLERANCE = 3.0
LABEL_RE = re.compile(r"^(mean|cem|rep|inj\d+_|pull[0-9p]+_)(\d+)$")
PLAIN = ("mean", "rep", "cem")      # labels <kind><n>; the variants are <kind>_<n>
TIMING = re.compile(r"plan_time_per_call: ([0-9.]+) s .*; wall (\d+) s")
TRACE_COLUMNS = ["final_maha_over_q99", "final_out_of_range", "final_maha", "final_dist_policy",
                 "model_prefers_plan", "cost_final_median", "cost_policy_median", "policy_maha_over_q99",
                 "policy_in_elite_last", "policy_share_of_elite_last"]
COLUMNS = (["eval_env", "run", "training_seed", "label", "kind", "n_steps", "policy_samples", "policy_anchor",
            "success_rate", "paper", "job", "plan_time_per_call", "wall_s"] + TRACE_COLUMNS)


def kind_of(label):
    m = LABEL_RE.match(label)
    return (m.group(1).rstrip("_"), int(m.group(2))) if m else (label, None)


def label_of(kind, n):
    return f"{kind}{n}" if kind in PLAIN else f"{kind}_{n}"


def trace_summary(path):
    """Means over all plans (planning calls x tasks) of the returned plans' trace."""
    with np.load(path) as tr:
        t = {k: tr[k] for k in tr.files}
    out = {k: float(np.nanmean(t[k])) for k in ("final_maha_over_q99", "final_out_of_range", "final_maha",
                                                 "final_dist_policy", "policy_maha_over_q99") if k in t}
    if "cost_policy" in t:
        out["model_prefers_plan"] = float(np.mean(t["cost_final"] < t["cost_policy"]))
        out["cost_policy_median"] = float(np.median(t["cost_policy"]))
    out["cost_final_median"] = float(np.median(t["cost_final"]))
    for k in ("policy_in_elite", "policy_share_of_elite"):
        if k in t:
            out[f"{k}_last"] = float(np.nanmean(t[k][:, :, -1]))
    return out, t


def read_label(label_dir):
    variant = json.loads((label_dir / "variant.json").read_text())
    metrics = json.loads((label_dir / "metrics.json").read_text())
    kind, n = kind_of(label_dir.name)
    row = {"eval_env": variant["eval_env"], "run": variant["run"], "training_seed": variant["training_seed"],
           "label": label_dir.name, "kind": kind, "n_steps": variant["n_steps"],
           "policy_samples": variant["policy_samples"], "policy_anchor": variant["policy_anchor"],
           "success_rate": float(metrics["metrics"]["success_rate"]),
           "paper": PAPER.get(variant["run"], {}).get(label_dir.name), "job": label_dir.parent.name[len("job_"):]}
    timing = label_dir / "timing.txt"
    m = TIMING.search(timing.read_text()) if timing.is_file() else None
    row["plan_time_per_call"], row["wall_s"] = (float(m.group(1)), int(m.group(2))) if m else (None, None)
    success = np.array(json.loads((label_dir / "episodes.json").read_text())["success"], dtype=bool)
    summary, trace = trace_summary(label_dir / "cem_trace.npz")
    row.update(summary)
    return row, success, trace


def collect(root):
    found = {}
    for run_dir in sorted(p for p in root.glob("*/*") if p.is_dir() and p.parent.name != "code"):
        jobs = [p for p in run_dir.glob("job_*") if p.name[len("job_"):].isdigit()]   # job_manual = dry runs
        for job in sorted(jobs, key=lambda p: int(p.name[len("job_"):])):
            for label_dir in sorted(p for p in job.iterdir() if p.is_dir()):
                key = (run_dir.parent.name, run_dir.name, label_dir.name)
                if key in found or not (label_dir / "metrics.json").is_file():
                    continue
                try:
                    found[key] = read_label(label_dir)
                except (OSError, KeyError, ValueError) as exc:
                    print(f"skipped {label_dir}: {exc}", file=sys.stderr)
    return found


def sign_test(wins, losses):
    """Exact two-sided binomial test of wins vs losses (ties dropped)."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(v, spec="5.1f"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-".rjust(int(re.match(r"\d*", spec).group() or 0))
    return format(v, spec)


def report(found):
    by_run = {}
    for (env, run, label), item in found.items():
        by_run.setdefault((env, run), {})[label] = item
    for (env, run), labels in sorted(by_run.items()):
        err = lambda s="": print(s, file=sys.stderr)  # noqa: E731
        err(f"\n=== {run} ({env})")
        kinds, iters = {}, set()
        for label, (row, _, _) in labels.items():
            kind, n = kind_of(label)
            kinds.setdefault(kind, {})[n] = row
            iters.add(n)
        iters = sorted(i for i in iters if i is not None)
        order = sorted(kinds, key=lambda k: (k not in PLAIN, PLAIN.index(k) if k in PLAIN else 0, k))
        err("success rate (%)   " + "".join(f"{n:>7}" for n in iters) + "    paper's seed-0 number")
        bad = []
        for kind in order:
            cells = "".join(f"{fmt(kinds[kind].get(n, {}).get('success_rate'), '7.0f')}" for n in iters)
            paper = "".join(f"{fmt(kinds[kind].get(n, {}).get('paper'), '7.0f')}" for n in iters)
            err(f"  {kind:<16} {cells}   {paper if kind in ('mean', 'cem') else ''}")
            for n, row in kinds[kind].items():
                if row.get("paper") is not None and abs(row["success_rate"] - row["paper"]) > TOLERANCE:
                    bad.append(f"{row['label']} {row['success_rate']:.0f} vs paper {row['paper']}")
        err("  check against the paper: " + ("OK (all within 3 points)" if not bad else "DIFFERS: " + "; ".join(bad)))

        succ = {label: item[1] for label, item in labels.items()}
        n_tasks = len(next(iter(succ.values())))
        err(f"paired, same {n_tasks} tasks: tasks won / lost, exact sign test p")
        for kind in ["rep"] + [k for k in order if k not in PLAIN]:
            for n in iters:
                a, b = succ.get(label_of(kind, n)), succ.get(f"mean{n}")
                if a is None or b is None:
                    continue
                w, lo = int(np.sum(a & ~b)), int(np.sum(~a & b))
                note = "   (the same eval again: the noise of these comparisons)" if kind == "rep" else ""
                err(f"  {label_of(kind, n)} vs mean{n}: +{w} / -{lo}  p={sign_test(w, lo):.3f}{note}")
        means = {n: succ[f"mean{n}"] for n in iters if f"mean{n}" in succ}
        if len(means) > 1:
            last = max(means)
            peak = max((n for n in means if n != last), key=lambda n: means[n].sum())
            a, b = means[last], means[peak]
            w, lo = int(np.sum(a & ~b)), int(np.sum(~a & b))
            err(f"  warm-start's fall: mean{last} vs mean{peak} (its best): +{w} / -{lo}  p={sign_test(w, lo):.3f}")

        n_calls = next(iter(labels.values()))[2]["cost_final"].shape[0]
        err(f"trace of the returned plans (mean over {n_calls} calls x {n_tasks} tasks): blocks beyond the training "
            "blocks' 99th percentile | values outside the training range | RMS distance from the proposal | share "
            "of plans the model scores below the proposal")
        for kind in order:
            for n in sorted(kinds[kind]):
                row = kinds[kind][n]
                err(f"  {row['label']:<12} success {row['success_rate']:5.0f}   beyond q99 "
                    f"{fmt(row.get('final_maha_over_q99'), '5.3f')}   out of range {fmt(row.get('final_out_of_range'), '5.3f')}"
                    f"   dist {fmt(row.get('final_dist_policy'), '5.3f')}   model prefers plan "
                    f"{fmt(row.get('model_prefers_plan'), '5.2f')}"
                    + (f"   proposal an elite at the last iteration {row['policy_in_elite_last']:.2f}, "
                       f"policy share of the elites {row['policy_share_of_elite_last']:.2f}"
                       if row.get("policy_in_elite_last") is not None else ""))
        first = labels.get(f"mean{iters[0]}", next(iter(labels.values())))[0] if iters else None
        if first is not None:
            err(f"  the head's proposal itself ({first['label']}): beyond q99 "
                f"{fmt(first.get('policy_maha_over_q99'), '5.3f')}")

        if len(means) > 1:
            last = max(means)
            peak = max((n for n in means if n != last), key=lambda n: means[n].sum())
            lost = means[peak] & ~means[last]
            kept = means[peak] & means[last]
            tr = labels[f"mean{last}"][2]
            per_task = np.nanmean(tr["final_maha_over_q99"], axis=0)       # mean over the planning calls
            out_of_range = np.nanmean(tr["final_out_of_range"], axis=0)
            dist = np.nanmean(tr["final_dist_policy"], axis=0)
            prefers = np.mean(tr["cost_final"] < tr["cost_policy"], axis=0)
            rep = succ.get(f"rep{last}")
            for name, mask in (("lost from mean%d to mean%d" % (peak, last), lost),
                               ("solved at both", kept)):
                if mask.any():
                    noisy = (f", {int((mask & (rep != means[last])).sum())} of them change between mean{last} and "
                             f"rep{last}" if rep is not None else "")
                    err(f"  tasks {name} ({int(mask.sum())}): at {last} iterations beyond q99 "
                        f"{per_task[mask].mean():.3f}, out of range {out_of_range[mask].mean():.3f}, dist "
                        f"{dist[mask].mean():.3f}, model prefers plan {prefers[mask].mean():.2f}{noisy}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", nargs="?", help="CSV file (default: stdout)")
    parser.add_argument("--root", default=f"/scratch/{getpass.getuser()}/smwm-policy-every-iter")
    args = parser.parse_args()
    found = collect(Path(args.root))
    if not found:
        sys.exit(f"no results under {args.root}")
    rows = [found[k][0] for k in sorted(found)]
    out = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) and k in TRACE_COLUMNS else v)
                         for k, v in row.items()})
    if args.out:
        out.close()
    report(found)


if __name__ == "__main__":
    main()
