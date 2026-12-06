#!/usr/bin/env python3
"""Checks of one policy-every-iteration job (eval_policy_every_iter.sbatch).

Usage: python check_configs.py <label_dir> [<label_dir> ...]   before the evals: the configs
       python check_configs.py --result <label_dir>              after one eval: its result

Each <label_dir> holds the eval.yaml that eval.py reads and the variant.json with the intended settings (both
written by the job). Before the evals, every eval.yaml is composed exactly as eval.py composes it
(utils.load_composed_config: Hydra compose from the file's own directory; REPO_ROOT from the environment),
resolved, and compared with variant.json and with the fixed paper protocol; one line per label, exit status 1
if any label differs. After an eval, --result checks that metrics.json names the intended mode,
policy_samples, policy_anchor and diagnostics, and that episodes.json (100 tasks) and cem_trace.npz (one
planning call per 25 env steps, 100 envs, n_steps iterations) were written; it prints what is wrong and
exits with status 1. Writes nothing.
"""
import json
import sys
from pathlib import Path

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
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(path.parent), job_name=path.stem):
        return OmegaConf.to_container(compose(config_name=path.stem), resolve=True)


def check(label_dir):
    want = json.loads((label_dir / "variant.json").read_text())
    cfg = composed(label_dir / "eval.yaml")
    warm = cfg.get("warmstart") or {}
    got = {
        "mode": warm.get("mode") or "cem",
        "n_steps": cfg["solver"]["n_steps"],
        "policy_samples": int(warm.get("policy_samples") or 0),
        "policy_anchor": float(warm.get("policy_anchor") or 0.0),
        "var_scale": float(cfg["solver"]["var_scale"]),
        "task_seed": cfg["eval"]["task_seed"],
        "cem_seed": cfg["seed"],
        "num_eval": cfg["eval"]["num_eval"],
        "goal_offset_steps": cfg["eval"]["goal_offset_steps"],
        "eval_budget": cfg["eval"]["eval_budget"],
        "diagnostics": bool(cfg["eval"].get("diagnostics", False)),
        "run_dir": [run["run_dir"] for run in cfg["runs"]],
    }
    want = dict(want, policy_samples=int(want["policy_samples"]), policy_anchor=float(want["policy_anchor"]),
                var_scale=float(want["var_scale"]), run_dir=[want["run_dir"]])
    errors = [f"{key}={got[key]!r}, intended {want[key]!r}" for key in got if got[key] != want[key]]
    for (section, key), value in PROTOCOL.items():
        if cfg[section][key] != value:
            errors.append(f"{section}.{key}={cfg[section][key]!r}, paper protocol {value!r}")
    for key in ("predictor_history",):
        if cfg.get("eval", {}).get(key):
            errors.append(f"eval.{key} is set (not the paper protocol)")
    if cfg["eval"].get("action_stats", "eval") != "eval":
        errors.append("eval.action_stats is not the paper's 'eval'")
    line = (f"{label_dir.name}: {got['mode']} n_steps={got['n_steps']} policy_samples={got['policy_samples']} "
            f"policy_anchor={got['policy_anchor']} task_seed={got['task_seed']} cem_seed={got['cem_seed']}")
    return line, errors


def check_result(label_dir):
    want = json.loads((label_dir / "variant.json").read_text())
    result = json.loads((label_dir / "metrics.json").read_text())
    errors = []
    got_mode = result.get("warmstart") or "cem"
    if got_mode != want["mode"]:
        errors.append(f"planned with mode {got_mode}, intended {want['mode']}")
    for key, cast in (("policy_samples", int), ("policy_anchor", float)):
        if cast(result.get(key) or 0) != cast(want[key]):
            errors.append(f"planned with {key}={result.get(key)}, intended {want[key]}")
    if result.get("diagnostics") is not True:
        errors.append("metrics.json does not say diagnostics")
    episodes = label_dir / "episodes.json"
    if not episodes.is_file():
        errors.append("no episodes.json")
    else:
        ep = json.loads(episodes.read_text())
        n = len(ep.get("success", []))
        if n != want["num_eval"] or len(ep.get("episode_idx", [])) != n:
            errors.append(f"episodes.json has {n} tasks, intended {want['num_eval']}")
        elif abs(100.0 * sum(ep["success"]) / n - float(result["metrics"]["success_rate"])) > 1e-6:
            errors.append("episodes.json does not add up to the success rate")
    trace = label_dir / "cem_trace.npz"
    if not trace.is_file():
        errors.append("no cem_trace.npz")
    else:
        import numpy as np

        with np.load(trace) as tr:
            calls = want["eval_budget"] // 25      # one planning call per 5 blocks of 5 env steps
            shape = tr["cost_mean"].shape
            if shape != (calls, want["num_eval"], want["n_steps"]):
                errors.append(f"cem_trace.npz cost_mean has shape {shape}, intended "
                              f"{(calls, want['num_eval'], want['n_steps'])}")
            if "cost_policy" not in tr.files:
                errors.append("cem_trace.npz has no cost_policy (no policy head?)")
            if int(want["policy_samples"]) and "policy_in_elite" not in tr.files:
                errors.append("cem_trace.npz has no policy_in_elite")
    return errors


def main(args):
    if not args:
        sys.exit(__doc__)
    if args[0] == "--result":
        errors = check_result(Path(args[1]))
        print("; ".join(errors) if errors else "OK")
        return 1 if errors else 0
    bad = 0
    for label_dir in map(Path, args):
        line, errors = check(label_dir)
        print(("OK   " if not errors else "BAD  ") + line + ("" if not errors else "  <- " + "; ".join(errors)))
        bad += bool(errors)
    print(f"{len(args) - bad} of {len(args)} configs as intended")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
