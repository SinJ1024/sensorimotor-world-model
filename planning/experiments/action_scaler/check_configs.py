#!/usr/bin/env python3
"""Check the eval configs of one action-scaler job before any GPU time is spent.

Usage: python check_configs.py <label_dir> [<label_dir> ...]

Each <label_dir> holds the eval.yaml that eval.py will read and the scaler.json with the intended settings
(both written by eval_action_scaler.sbatch). The eval.yaml is composed exactly as eval.py composes it
(utils.load_composed_config: Hydra compose from the file's own directory; REPO_ROOT from the environment),
resolved, and compared with scaler.json and with the fixed paper protocol. Prints one line per label and
exits with status 1 if any label differs. Writes nothing.
"""
import json
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

# CEM and planning settings that every paper eval used (config/eval/base.yaml)
PROTOCOL = {
    ("solver", "num_samples"): 300,
    ("solver", "topk"): 30,
    ("solver", "batch_size"): 1,
    ("plan_config", "horizon"): 5,
    ("plan_config", "receding_horizon"): 5,
    ("plan_config", "action_block"): 5,
}


def composed(path):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(path.parent), job_name=path.stem):
        return OmegaConf.to_container(compose(config_name=path.stem), resolve=True)


def check(label_dir):
    want = json.loads((label_dir / "scaler.json").read_text())
    cfg = composed(label_dir / "eval.yaml")
    got = {
        "action_stats": cfg["eval"].get("action_stats", "eval"),
        "mode": (cfg.get("warmstart") or {}).get("mode") or "cem",
        "n_steps": cfg["solver"]["n_steps"],
        "var_scale": float(cfg["solver"]["var_scale"]),
        "task_seed": cfg["eval"]["task_seed"],
        "cem_seed": cfg["seed"],
        "num_eval": cfg["eval"]["num_eval"],
        "goal_offset_steps": cfg["eval"]["goal_offset_steps"],
        "eval_budget": cfg["eval"]["eval_budget"],
        "run_dir": [run["run_dir"] for run in cfg["runs"]],
    }
    want = dict(want, var_scale=float(want["var_scale"]), run_dir=[want["run_dir"]])
    errors = [f"{key}={got[key]!r}, intended {want[key]!r}" for key in got if got[key] != want[key]]
    for (section, key), value in PROTOCOL.items():
        if cfg[section][key] != value:
            errors.append(f"{section}.{key}={cfg[section][key]!r}, paper protocol {value!r}")
    if cfg.get("eval", {}).get("predictor_history"):
        errors.append("eval.predictor_history is set (not the paper protocol)")
    line = (f"{label_dir.name}: action_stats={got['action_stats']} {got['mode']} n_steps={got['n_steps']} "
            f"task_seed={got['task_seed']} cem_seed={got['cem_seed']}")
    return line, errors


def main(dirs):
    if not dirs:
        sys.exit(__doc__)
    bad = 0
    for label_dir in map(Path, dirs):
        line, errors = check(label_dir)
        print(("OK   " if not errors else "BAD  ") + line + ("" if not errors else "  <- " + "; ".join(errors)))
        bad += bool(errors)
    print(f"{len(dirs) - bad} of {len(dirs)} configs as intended")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
