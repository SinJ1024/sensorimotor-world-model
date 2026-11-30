#!/usr/bin/env python3
"""Training configs for PointMaze-Large: the paper's TwoRoom configs with the dataset swapped.

templates/ holds the saved config.yaml of the paper's TwoRoom seed-0 runs (DelftBlue
/scratch/$USER/smwm-runs): SMWM (inverse dynamics, weight 0.1), LeWM (SIGReg, weight 0.09) and
the four inputs of our policy head (weight 0.1 each; names as in the paper's result files):
  policy             (z_t, z_t+1)                    naive policy
  policy_goal        (z_t, z_t+1, z_goal)            + goal
  policy_delta       (z_t+1 - z_t)                   + dz
  policy_delta_goal  (z_t+1 - z_t, z_goal - z_t+1)   + goal + dz
In the two goal variants the goal is the last frame of the episode (goal_source: final), as in
the paper. On this dataset that frame says almost nothing about the next action (README, "The
goal of the head on this dataset").
TwoRoom is the closest task we have (top-down navigation, 2-D actions and positions), so every
setting is kept, including the regularizer weights: they are NOT tuned for the maze.
Only these fields change: seed, data.dataset.name, subdir, wandb.config.name, final_training.

Usage: python make_configs.py [--out configs] [--seeds 0] [--methods policy policy_goal ...]
Writes <out>/<run>.yaml and <out>/runs.tsv (run, method, seed).
"""
import argparse
import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
DATASET = "pointmaze_large_train"
METHODS = {  # method -> (template, run name stem)
    "inverse": ("tworoom_inverse_lambda_0p1_seed0", "pointmaze_large_inverse_lambda_0p1"),
    "sigreg": ("tworoom_sigreg_seed0", "pointmaze_large_sigreg"),
    "policy": ("tworoom_policy_mlp_c2k1_noact_seed0", "pointmaze_large_policy_mlp_c2k1_noact"),
    "policy_goal": ("tworoom_policy_mlp_c2k1_noact_goalfinal_seed0", "pointmaze_large_policy_mlp_c2k1_noact_goalfinal"),
    "policy_delta": ("tworoom_policy_mlp_c2k1_noact_delta_seed0", "pointmaze_large_policy_mlp_c2k1_noact_delta"),
    "policy_delta_goal": ("tworoom_policy_mlp_c2k1_noact_delta_goalfinal_seed0",
                          "pointmaze_large_policy_mlp_c2k1_noact_delta_goalfinal"),
}
HEAD_INPUTS = {  # method -> (loss.policy.input, goal), checked against the template when a config is built
    "policy": ("endpoints", "none"), "policy_goal": ("endpoints", "final"),
    "policy_delta": ("delta", "none"), "policy_delta_goal": ("delta", "final"),
}


def head_input(cfg):
    """(input, goal) of the policy head as train.py reads the config (policy_goal_source)."""
    pol = cfg["loss"]["policy"]
    if str(pol.get("goal_source", "offset")) == "final":
        goal = "final"
    else:
        goal = "offset" if int(pol.get("goal_offset", 0) or 0) else "none"
    return str(pol.get("input", "endpoints")), goal
CHANGED = {("seed",), ("data", "dataset", "name"), ("subdir",), ("wandb", "config", "name"),
           ("final_training", "environment"), ("final_training", "seed")}


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def build(method, seed):
    template, stem = METHODS[method]
    base = yaml.safe_load((HERE / "templates" / f"{template}.yaml").read_text())
    assert base["data"]["dataset"]["name"] == "tworoom_train" and base["seed"] == 0, template
    if method in HEAD_INPUTS:
        assert float(base["loss"]["policy"]["weight"]) > 0 and not base["loss"]["policy"]["use_action"], template
        assert head_input(base) == HEAD_INPUTS[method], f"{template}: head input {head_input(base)}"
        assert float(base["loss"]["sigreg"]["weight"]) == 0 and float(base["loss"]["inverse"]["weight"]) == 0, template
    run = f"{stem}_seed{seed}"
    cfg = copy.deepcopy(base)
    cfg["seed"] = seed
    cfg["data"]["dataset"]["name"] = DATASET
    cfg["subdir"] = run
    cfg["wandb"]["config"]["name"] = f"train_{run}"
    cfg["final_training"]["environment"] = "PointMaze-Large"
    cfg["final_training"]["seed"] = seed
    a, b = flatten(base), flatten(cfg)
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert diff <= CHANGED, f"{run}: unexpected changes {sorted(diff - CHANGED)}"
    return run, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "configs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in args.methods:
        for seed in args.seeds:
            run, cfg = build(method, seed)
            (args.out / f"{run}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            rows.append((run, method, seed))
            head = "input %s, goal %s" % head_input(cfg) if float(cfg["loss"]["policy"]["weight"]) > 0 else "off"
            print(f"{run}: weights sigreg {cfg['loss']['sigreg']['weight']}, inverse {cfg['loss']['inverse']['weight']}, "
                  f"policy {cfg['loss']['policy']['weight']} (head: {head})")
    with open(args.out / "runs.tsv", "w") as f:
        f.write("run\tmethod\tseed\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"{len(rows)} configs in {args.out}")


if __name__ == "__main__":
    main()
