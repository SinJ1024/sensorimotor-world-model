#!/usr/bin/env python3
"""Write the list of baseline runs that are still to be done (handover/runs_todo.tsv).

Plan: every baseline on every task with five seeds (0-4), minus the runs that already have all three
evaluations (plain CEM at 30, 10 and 5 iterations) in the result files of this folder.
  PLDM, DINO-WM                     the paper's five datasets + PointMaze-Large + Puzzle
  LeWAM without SIGReg, SMWM, LeWM  PointMaze-Large + Puzzle only (their runs on the paper's five
                                    datasets exist: LeWAM here, SMWM / LeWM in the paper)
OGBench Scene is left out (its success rule is not settled); LeWAM with SIGReg is not part of the plan.

Tiers, in the order to run them:
  1  seed 0 of every (method, task) that has no result yet
  2  seeds 1-2: three seeds everywhere
  3  seeds 3-4: five seeds everywhere
Hours are GPU hours of one run, training plus the three evaluations: measured job durations where a
run of that method and dataset exists (PLDM / DINO-WM on DAIC's A40, LeWAM on DelftBlue's A100),
otherwise scaled from the number of training clips (marked "estimated").

Usage: python3 make_handover.py            # writes handover/runs_todo.tsv, prints the summary
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("cem30", "cem10", "cem5")
PAPER_SETS = ("tworoom", "pusht", "cube", "reacher", "reacher_mix")
NEW_SETS = ("pointmaze_large", "puzzle")
PLAN = {"pldm": PAPER_SETS + NEW_SETS, "dinowm": PAPER_SETS + NEW_SETS,
        "lewam_nosigreg": NEW_SETS, "inverse": NEW_SETS, "sigreg": NEW_SETS}
SEEDS = (0, 1, 2, 3, 4)
NAMES = {"pldm": "PLDM", "dinowm": "DINO-WM", "lewam_nosigreg": "LeWAM w/o SIGReg", "inverse": "SMWM", "sigreg": "LeWM",
         "tworoom": "TwoRoom", "pusht": "Push-T", "cube": "Cube", "reacher": "Reacher-Random", "reacher_mix": "Reacher-PD",
         "pointmaze_large": "PointMaze-Large", "puzzle": "Puzzle"}
# (hours, basis)
M, E = "measured", "estimated"
HOURS = {
    ("pldm", "tworoom"): (2.62, M), ("pldm", "pusht"): (6.90, M), ("pldm", "cube"): (8.38, M), ("pldm", "reacher"): (8.12, M),
    ("pldm", "reacher_mix"): (7.5, E), ("pldm", "pointmaze_large"): (3.5, E), ("pldm", "puzzle"): (8.4, E),
    ("dinowm", "tworoom"): (7.70, M), ("dinowm", "pusht"): (15.0, M), ("dinowm", "cube"): (13.0, M), ("dinowm", "reacher"): (13.7, M),
    ("dinowm", "reacher_mix"): (13.5, E), ("dinowm", "pointmaze_large"): (9.0, E), ("dinowm", "puzzle"): (13.0, E),
    ("lewam_nosigreg", "pointmaze_large"): (4.5, E), ("lewam_nosigreg", "puzzle"): (10.1, E),
    ("inverse", "pointmaze_large"): (3.5, E), ("inverse", "puzzle"): (8.8, E),
    ("sigreg", "pointmaze_large"): (3.5, E), ("sigreg", "puzzle"): (8.8, E),
}


def planning_file(env_slug):
    """The held-out file that the planning tasks of an eval environment are drawn from."""
    text = (HERE.parents[1] / "config" / "eval" / "env" / f"{env_slug}.yaml").read_text()
    return re.search(r"^  dataset_name: (\S+)$", text, re.M).group(1) + ".h5"


def main():
    runs = {}
    with open(HERE / "configs" / "runs.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            runs[(row["method"], row["dataset"], int(row["seed"]))] = row
    results = defaultdict(dict)  # run -> {label: success}
    for path in sorted(HERE.glob("baseline_evals*.csv")):
        with open(path) as f:
            for row in csv.DictReader(f):
                results[row["run"]][row["label"]] = float(row["success_rate"])

    rows, done = [], []
    for method, datasets in PLAN.items():
        for dataset in datasets:
            have = [s for s in SEEDS if all(l in results[runs[(method, dataset, s)]["run"]] for l in LABELS)]
            for seed in SEEDS:
                r = runs[(method, dataset, seed)]
                assert (HERE / "configs" / f"{r['run']}.yaml").is_file(), r["run"]
                hours, basis = HOURS[(method, dataset)]
                if seed in have:
                    res = results[r["run"]]
                    done.append((r["run"], NAMES[method], NAMES[dataset], seed) + tuple(f"{res[l]:.0f}" for l in LABELS))
                    continue
                tier = 1 if (not have and seed == 0) else (2 if seed <= 2 else 3)
                rows.append({"tier": tier, "run": r["run"], "method": NAMES[method], "task": NAMES[dataset], "seed": seed,
                             "eval_env": r["eval_env"], "train_file": r["train_file"] + ".h5",
                             "validation_file": r["train_file"].removesuffix("_train") + "_eval.h5",
                             "planning_file": planning_file(r["eval_env"]),
                             "gpu_hours": hours, "hours_basis": basis})
    order = {m: i for i, m in enumerate(NAMES[m] for m in PLAN)}
    rows.sort(key=lambda r: (r["tier"], r["gpu_hours"], order[r["method"]], r["task"], r["seed"]))
    out = HERE / "handover" / "runs_todo.tsv"
    out.parent.mkdir(exist_ok=True)
    cols = ["tier", "run", "method", "task", "seed", "eval_env", "train_file", "validation_file", "planning_file",
            "gpu_hours", "hours_basis"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "handover" / "runs_done.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["run", "method", "task", "seed", "cem30", "cem10", "cem5"])
        w.writerows(sorted(done))

    print(f"{len(rows)} runs to do, {sum(r['gpu_hours'] for r in rows):.0f} GPU hours; {len(done)} runs of the plan are done")
    print("| tier | runs | GPU hours | cumulative |\n|---|---:|---:|---:|")
    cum = 0.0
    for tier in (1, 2, 3):
        sel = [r for r in rows if r["tier"] == tier]
        cum += sum(r["gpu_hours"] for r in sel)
        print(f"| {tier} | {len(sel)} | {sum(r['gpu_hours'] for r in sel):.0f} | {cum:.0f} |")
    print("\n| method | runs | GPU hours | of which estimated |\n|---|---:|---:|---:|")
    for method in PLAN:
        sel = [r for r in rows if r["method"] == NAMES[method]]
        est = sum(r["gpu_hours"] for r in sel if r["hours_basis"] == E)
        print(f"| {NAMES[method]} | {len(sel)} | {sum(r['gpu_hours'] for r in sel):.0f} | {est:.0f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
