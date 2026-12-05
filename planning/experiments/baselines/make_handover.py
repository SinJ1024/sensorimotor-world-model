#!/usr/bin/env python3
"""Write the list of runs that are still to be done on the collaborator's side (handover/runs_todo.tsv).

Plan: every baseline on every task with five seeds (0-4), minus the runs that already have all three
evaluations (plain CEM at 30, 10 and 5 iterations) in the result files of this folder
(baseline_evals*.csv, written by collect_baselines.py; of several evaluations of one run and label the
first job's is used, see read_results).
  PLDM, DINO-WM                     the paper's five datasets + PointMaze-Large + Puzzle + Scene
  LeWAM without SIGReg, SMWM, LeWM  PointMaze-Large + Puzzle + Scene only (their runs on the paper's
                                    five datasets exist: LeWAM here, SMWM / LeWM in the paper)
  our model, four head inputs       Scene only (methods policy_goal = the paper's model, policy,
                                    policy_delta, policy_delta_goal; configs from
                                    experiments/scene/make_configs.py). Our runs on every other task are
                                    done on our side. A run of ours counts as done only with all 15
                                    evaluations of run_baseline.sh (plain and warm-started CEM at seven
                                    budgets, the head alone)
OGBench Scene was added on 2026-12-04 with LeWAM's end-effector success rule
(config/eval/env/ogbscene.yaml, planning/scene_env.py); its hours are Cube's measured ones (same arm,
action and data size), so they are marked "estimated". LeWAM with SIGReg is not part of the plan.

Tiers, in the order to run them:
  1  seed 0 of every (method, task) that has no result yet
  2  seeds 1-2: three seeds everywhere
  3  seeds 3-4: five seeds everywhere
Hours are GPU hours of one run, training plus its evaluations: measured job durations where a
run of that method and dataset exists (PLDM / DINO-WM on DAIC's A40, LeWAM on DelftBlue's A100),
otherwise scaled from the number of training clips or taken from Cube (marked "estimated"). Our runs on
Scene: the DelftBlue A100 durations of the same head input on Cube, training plus the 15 evaluations.

Usage: python3 make_handover.py            # writes handover/runs_todo.tsv, prints the summary
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("cem30", "cem10", "cem5")
# our model: run_baseline.sh's default labels for the policy methods
OURS = ("policy_goal", "policy", "policy_delta", "policy_delta_goal")
POLICY_LABELS = tuple(f"{k}{n}" for n in (30, 10, 5, 20, 3, 2, 1) for k in ("cem", "mean")) + ("policy",)
PAPER_SETS = ("tworoom", "pusht", "cube", "reacher", "reacher_mix")
NEW_SETS = ("pointmaze_large", "puzzle", "scene")
PLAN = {"pldm": PAPER_SETS + NEW_SETS, "dinowm": PAPER_SETS + NEW_SETS,
        "lewam_nosigreg": NEW_SETS, "inverse": NEW_SETS, "sigreg": NEW_SETS,
        **{m: ("scene",) for m in OURS}}
SEEDS = (0, 1, 2, 3, 4)
NAMES = {"pldm": "PLDM", "dinowm": "DINO-WM", "lewam_nosigreg": "LeWAM w/o SIGReg", "inverse": "SMWM", "sigreg": "LeWM",
         "policy_goal": "Ours (endpoint + goal)", "policy": "Ours (endpoint)", "policy_delta": "Ours (displacement)",
         "policy_delta_goal": "Ours (displacement + goal)",
         "tworoom": "TwoRoom", "pusht": "Push-T", "cube": "Cube", "reacher": "Reacher-Random", "reacher_mix": "Reacher-PD",
         "pointmaze_large": "PointMaze-Large", "puzzle": "Puzzle", "scene": "Scene"}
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
    # Scene: Cube's measured hours of the same method
    ("pldm", "scene"): (8.4, E), ("dinowm", "scene"): (13.0, E), ("lewam_nosigreg", "scene"): (10.1, E),
    ("inverse", "scene"): (8.8, E), ("sigreg", "scene"): (8.8, E),
    # our model on Scene: DelftBlue A100 jobs of the same head input on Cube (the goal-frame runs train slower)
    ("policy_goal", "scene"): (16.5, E), ("policy", "scene"): (9.9, E),
    ("policy_delta", "scene"): (9.6, E), ("policy_delta_goal", "scene"): (15.3, E),
}


def planning_file(env_slug):
    """The held-out file that the planning tasks of an eval environment are drawn from."""
    text = (HERE.parents[1] / "config" / "eval" / "env" / f"{env_slug}.yaml").read_text()
    return re.search(r"^  dataset_name: (\S+)$", text, re.M).group(1) + ".h5"


def job_order(job):
    """Slurm job ids in numeric order; other attempt labels (run_baseline.sh's date and time) after them."""
    return (0, int(job), "") if job.isdigit() else (1, 0, job)


def read_results(paths):
    """run -> {label: success rate} from collect_baselines.py's CSV files.

    One (run, label) can have several evaluations: the same job collected into two files, or a
    repeated evaluation. As in the paper's tables (make_results_tables.py: "among several evals of one
    source the first job"), the first job's result is used; results of later jobs that differ from
    it are named on stderr. A row without a success rate counts as no result.
    """
    evals = defaultdict(dict)  # (run, label) -> {job: (success, file)}
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["success_rate"] in ("", "None"):
                    print(f"make_handover: {path.name}: {row['run']} {row['label']} job {row['job']} has no "
                          f"success rate; counted as not evaluated", file=sys.stderr)
                    continue
                key, value = (row["run"], row["label"]), float(row["success_rate"])
                seen = evals[key].setdefault(row["job"], (value, path.name))
                if seen[0] != value:
                    print(f"make_handover: {row['run']} {row['label']} job {row['job']}: {seen[1]} gives {seen[0]:g}, "
                          f"{path.name} gives {value:g}; {seen[1]} is used", file=sys.stderr)
    results = defaultdict(dict)
    for (run, label), by_job in sorted(evals.items()):
        jobs = sorted(by_job, key=job_order)
        first, (success, _) = jobs[0], by_job[jobs[0]]
        results[run][label] = success
        for job in jobs[1:]:
            if by_job[job][0] != success:
                print(f"make_handover: {run} {label}: job {job} ({by_job[job][1]}) gives {by_job[job][0]:g}, "
                      f"job {first} gives {success:g}; the first job's result is used", file=sys.stderr)
    return results


def main():
    runs = {}
    with open(HERE / "configs" / "runs.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            runs[(row["method"], row["dataset"], int(row["seed"]))] = row
    results = read_results(sorted(HERE.glob("baseline_evals*.csv")))

    rows, done = [], []
    for method, datasets in PLAN.items():
        need = POLICY_LABELS if method in OURS else LABELS
        for dataset in datasets:
            have = [s for s in SEEDS if all(l in results[runs[(method, dataset, s)]["run"]] for l in need)]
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
