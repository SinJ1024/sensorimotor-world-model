#!/usr/bin/env python3
"""Training configs of our model on OGBench Scene: the four head inputs of the paper's ablation.

The base of every config is the + goal config of the same seed that experiments/baselines/make_configs.py
wrote (experiments/baselines/configs/scene_policy_mlp_c2k1_noact_goalfinal_seed<S>.yaml): the saved
config of the paper's Cube seed-0 run of our model with the dataset scene_single_expert_train,
"cube" -> "scene" in the names and final_training.environment OGBench-Scene. Scene has the arm,
camera, 5-D action and data size of Cube, so every other setting is Cube's, including the weight (1):
it is NOT tuned for Scene. The Scene file has Cube's `observation` / `proprio` columns, so the data
keys stay as they are.

The four head inputs differ in two fields only (as in experiments/puzzle/make_configs.py, checked
there against the saved configs of the paper's Cube runs):
    naive          loss.policy.input endpoints, goal_source offset (goal_offset 0 = no goal)
    goal           loss.policy.input endpoints, goal_source final   (the base itself)
    delta          loss.policy.input delta,     goal_source offset
    delta_goal     loss.policy.input delta,     goal_source final
Besides those, only subdir and wandb.config.name change. The text of the base is edited in place
(the Hydra header and the layout stay), then the result is compared with the base as parsed YAML:
any other difference is an error. An existing config with other content is never overwritten.

Usage: python make_configs.py [--out configs] [--seeds 0 1 2 3 4] [--variants naive goal delta delta_goal]
                              [--manifest <runs.tsv of experiments/baselines/configs>]
Writes <out>/<run>.yaml and <out>/runs.tsv (run, variant, seed). With --manifest the runs are merged
into that manifest instead (the six columns of experiments/baselines/make_configs.py, method names
policy, policy_goal, policy_delta, policy_delta_goal), so that run_baseline.sh can run them: the
collaborator's runs of 2026-12-04 come from
    python make_configs.py --out ../baselines/configs --manifest ../baselines/configs/runs.tsv
"""
import argparse
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent / "baselines" / "configs"
BASE_STEM = "scene_policy_mlp_c2k1_noact_goalfinal"
VARIANTS = {  # variant -> (run name stem, policy input, goal source)
    "naive": ("scene_policy_mlp_c2k1_noact", "endpoints", "offset"),
    "goal": ("scene_policy_mlp_c2k1_noact_goalfinal", "endpoints", "final"),
    "delta": ("scene_policy_mlp_c2k1_noact_delta", "delta", "offset"),
    "delta_goal": ("scene_policy_mlp_c2k1_noact_delta_goalfinal", "delta", "final"),
}
CHANGED = {("loss", "policy", "input"), ("loss", "policy", "goal_source"), ("subdir",), ("wandb", "config", "name")}
# variant -> method name in experiments/baselines/configs/runs.tsv (policy_goal is that file's name for the base)
METHOD = {"naive": "policy", "goal": "policy_goal", "delta": "policy_delta", "delta_goal": "policy_delta_goal"}
MANIFEST_HEADER = "run\tmethod\tdataset\teval_env\tseed\ttrain_file"


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def sub_once(pattern, repl, text):
    new, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        raise SystemExit(f"pattern found {n} times, expected once: {pattern}")
    return new


def build(variant, seed):
    stem, policy_input, goal_source = VARIANTS[variant]
    base_run = f"{BASE_STEM}_seed{seed}"
    path = BASE_DIR / f"{base_run}.yaml"
    if not path.is_file():
        raise SystemExit(f"no base config {path}: run experiments/baselines/make_configs.py --methods policy_goal "
                         f"--datasets scene --seeds {seed} first")
    text = path.read_text()
    base = yaml.safe_load(text)
    pol = base["loss"]["policy"]
    assert base["seed"] == seed and base["final_training"]["seed"] == seed, path
    assert base["data"]["dataset"]["name"] == "scene_single_expert_train", path
    assert (pol["input"], pol["goal_source"], pol["goal_offset"], pol["use_action"]) == ("endpoints", "final", 0, False), path
    run = f"{stem}_seed{seed}"
    text = sub_once(r"^(    input: )endpoints$", r"\g<1>" + policy_input, text)
    text = sub_once(r"^(    goal_source: )final$", r"\g<1>" + goal_source, text)
    text = sub_once(rf"^(subdir: ){base_run}$", r"\g<1>" + run, text)
    text = sub_once(rf"^(    name: )train_{base_run}$", r"\g<1>train_" + run, text)
    cfg = yaml.safe_load(text)
    a, b = flatten(base), flatten(cfg)
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert diff <= CHANGED, f"{run}: unexpected changes {sorted(diff - CHANGED)}"
    assert (cfg["loss"]["policy"]["input"], cfg["loss"]["policy"]["goal_source"]) == (policy_input, goal_source)
    assert cfg["subdir"] == run and cfg["wandb"]["config"]["name"] == f"train_{run}"
    return run, text, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--manifest", type=Path, default=None,
                    help="merge the runs into this runs.tsv of experiments/baselines/configs instead of writing <out>/runs.tsv")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in args.variants:
        for seed in args.seeds:
            run, text, cfg = build(variant, seed)
            dest = args.out / f"{run}.yaml"
            if dest.exists() and dest.read_text() != text:
                raise SystemExit(f"{dest} exists with other content: not overwritten")
            dest.write_text(text)
            rows.append((run, variant, seed))
            pol = cfg["loss"]["policy"]
            print(f"{run}: policy weight {pol['weight']}, input {pol['input']}, goal_source {pol['goal_source']}, "
                  f"goal_offset {pol['goal_offset']}, use_action {pol['use_action']}, data {cfg['data']['dataset']['name']}")
    if args.manifest is not None:
        lines = args.manifest.read_text().splitlines()
        if lines[0] != MANIFEST_HEADER:
            raise SystemExit(f"{args.manifest}: unexpected header {lines[0]!r}")
        old = {line.split("\t")[0]: line for line in lines[1:]}
        for run, variant, seed in rows:
            new = "\t".join([run, METHOD[variant], "scene", "ogbscene", str(seed), "scene_single_expert_train"])
            if run in old and old[run] != new:
                raise SystemExit(f"{args.manifest}: {run} has another row: {old[run]!r}")
            old[run] = new
        args.manifest.write_text(MANIFEST_HEADER + "\n" + "\n".join(old[k] for k in sorted(old)) + "\n")
        print(f"{len(rows)} configs in {args.out}; {args.manifest} has {len(old)} rows")
        return
    with open(args.out / "runs.tsv", "w") as f:
        f.write("run\tvariant\tseed\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"{len(rows)} configs in {args.out}")


if __name__ == "__main__":
    main()
