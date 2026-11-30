#!/usr/bin/env python3
"""Training configs for OGBench Puzzle: the paper's Cube config with the dataset swapped.

templates/ holds the saved config.yaml of the paper's Cube seed-0 run of our model (DelftBlue
/scratch/$USER/smwm-runs/cube_policy_mlp_c2k1_noact_goalfinal_seed0: policy head on
(z_t, z_t+1, z_goal), goal = last frame of the episode, weight 1). Cube is the closest task we have
(same arm, camera, 5-D action, scripted expert, 2.0 M frames), so every setting is kept, including
the weight: it is NOT tuned for the puzzle.

The four head inputs of the paper's ablation differ in two fields only (checked against the saved
configs of the Cube runs):
    naive          loss.policy.input endpoints, goal_source offset (goal_offset 0 = no goal)
    goal           loss.policy.input endpoints, goal_source final
    delta          loss.policy.input delta,     goal_source offset
    delta_goal     loss.policy.input delta,     goal_source final
Besides those, only these fields change: seed, data.dataset.name, data.dataset.keys_to_load /
keys_to_cache / keys_to_merge (the puzzle file has other state columns), subdir,
wandb.config.name, final_training.

Usage: python make_configs.py [--out configs] [--seeds 0] [--variants naive goal delta delta_goal]
Writes <out>/<run>.yaml and <out>/runs.tsv (run, variant, seed).
"""
import argparse
import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TEMPLATE = "cube_policy_mlp_c2k1_noact_goalfinal_seed0"
DATASET = "puzzle_expert_train"
# columns of the puzzle file that training loads; `observation` and `proprio` of the Cube file do not
# exist here and no loss uses them (they only fed validation probes)
KEYS_TO_LOAD = ["pixels", "action"]
KEYS_TO_CACHE = ["action"]
VARIANTS = {  # variant -> (run name stem, policy input, goal source)
    "naive": ("puzzle_policy_mlp_c2k1_noact", "endpoints", "offset"),
    "goal": ("puzzle_policy_mlp_c2k1_noact_goalfinal", "endpoints", "final"),
    "delta": ("puzzle_policy_mlp_c2k1_noact_delta", "delta", "offset"),
    "delta_goal": ("puzzle_policy_mlp_c2k1_noact_delta_goalfinal", "delta", "final"),
}
CHANGED = {("seed",), ("data", "dataset", "name"), ("data", "dataset", "keys_to_load"),
           ("data", "dataset", "keys_to_cache"), ("data", "dataset", "keys_to_merge", "proprio"),
           ("subdir",), ("wandb", "config", "name"), ("final_training", "environment"),
           ("final_training", "seed"), ("final_training", "method"),
           ("loss", "policy", "input"), ("loss", "policy", "goal_source"),
           ("wm", "observation_dim"), ("wm", "proprio_dim")}


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def build(variant, seed):
    stem, policy_input, goal_source = VARIANTS[variant]
    base = yaml.safe_load((HERE / "templates" / f"{TEMPLATE}.yaml").read_text())
    assert base["data"]["dataset"]["name"] == "cube_single_expert_train" and base["seed"] == 0
    pol = base["loss"]["policy"]
    assert (pol["input"], pol["goal_source"], pol["goal_offset"], pol["use_action"]) == ("endpoints", "final", 0, False)
    run = f"{stem}_seed{seed}"
    cfg = copy.deepcopy(base)
    cfg["seed"] = seed
    ds = cfg["data"]["dataset"]
    ds["name"] = DATASET
    ds["keys_to_load"] = list(KEYS_TO_LOAD)
    ds["keys_to_cache"] = list(KEYS_TO_CACHE)
    ds.pop("keys_to_merge", None)
    # train.py fills wm.<column>_dim for the loaded columns; the Cube values would be stale
    cfg["wm"].pop("observation_dim", None)
    cfg["wm"].pop("proprio_dim", None)
    cfg["loss"]["policy"]["input"] = policy_input
    cfg["loss"]["policy"]["goal_source"] = goal_source
    cfg["subdir"] = run
    cfg["wandb"]["config"]["name"] = f"train_{run}"
    cfg["final_training"]["environment"] = "OGBench-Puzzle"
    cfg["final_training"]["seed"] = seed
    a, b = flatten(base), flatten(cfg)
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert diff <= CHANGED, f"{run}: unexpected changes {sorted(diff - CHANGED)}"
    return run, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in args.variants:
        for seed in args.seeds:
            run, cfg = build(variant, seed)
            (args.out / f"{run}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            rows.append((run, variant, seed))
            pol = cfg["loss"]["policy"]
            print(f"{run}: policy weight {pol['weight']}, input {pol['input']}, goal_source {pol['goal_source']}, "
                  f"use_action {pol['use_action']}, columns {cfg['data']['dataset']['keys_to_load']}")
    with open(args.out / "runs.tsv", "w") as f:
        f.write("run\tvariant\tseed\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"{len(rows)} configs in {args.out}")


if __name__ == "__main__":
    main()
