#!/usr/bin/env python3
"""Write the training configs of the PLDM / DINO-WM / LeWAM baselines in the h1 (SMWM) setting, and of
the methods on the tasks added after the paper (OGBench Scene, PointMaze-Large, OGBench Puzzle).

Baselines on the paper's datasets: each config is the saved config.yaml of the paper's LeWM run on
the same dataset (templates/<prefix>_sigreg_seed0.yaml, copied from DelftBlue
/scratch/$USER/smwm-runs) with only these changes:

  loss.sigreg.weight             0.09 -> 0.0
  pldm:   loss.pldm              enabled, std 18, std_t 0.7, cov 12, cov_t 0, temp_align 0.2
                                 (stable-worldmodel scripts/train/config/pldm.yaml; its IDM weight is 0)
          model.type             jepa (same ViT-Tiny encoder, projector and predictor as SMWM / LeWM)
  dinowm: model.type             dinowm: frozen DINOv2 ViT-S/14 patch features + causal ViT predictor
          dinowm                 backbone facebook/dinov2-small, action_emb_dim 10, predictor depth 6,
                                 heads 16, mlp_dim 2048, dim_head 64, dropout 0.1
                                 (stable-worldmodel scripts/train/config/prejepa.yaml)
  lewam_nosigreg, lewam:
          model.type             lewam: LeWAM (Fu et al., 2026): ResNet-18 encoder, Mixture-of-Transformers
                                 dynamics and goal-conditioned flow policy, trained end to end
          lewam                  the release's model and loss values (github.com/MinghaoFu/lewam at
                                 83c47030, configs/train/{base,gr}.yaml); w_reg (SIGReg weight) 0.0 for
                                 lewam_nosigreg, the paper's "w/o SIGReg" ablation, 0.04 for lewam
          data.dataset           keys_to_load pixels + action, keys_to_cache action, no keys_to_merge
                                 (LeWAM reads frames and actions only)
  seed, final_training.seed      0 -> S
  final_training.method          sigreg -> <method>
  subdir, wandb.config.name      <prefix>_sigreg_seed0 -> <prefix>_<method>_seed<S>

OGBench Scene (--datasets scene): the same robot, actions and camera as OGBench Cube, so every method
starts from the paper's Cube config of the matching method (SMWM: cube_inverse_lambda_1_seed0,
LeWM: cube_sigreg_seed0, ours: cube_policy_mlp_c2k1_noact_goalfinal_seed0, PLDM / DINO-WM: the LeWM
config changed as above), with the dataset scene_single_expert_train instead of
cube_single_expert_train, "cube" -> "scene" in the run name and final_training.environment
"OGBench-Scene". The regularizer weight stays Cube's (1); it was not tuned on Scene.

PointMaze-Large (--datasets pointmaze_large) and OGBench Puzzle (--datasets puzzle) work the same way:
PointMaze-Large starts from the paper's TwoRoom configs (top-down navigation, 2-D actions; SMWM:
tworoom_inverse_lambda_0p1_seed0, LeWM: tworoom_sigreg_seed0; weights 0.1 and 0.09) with the dataset
pointmaze_large_train, Puzzle from the Cube configs with the dataset puzzle_expert_train. The Puzzle file
has no observation / proprio columns, so every Puzzle config loads pixels and actions only (no loss uses
the other columns). The run names of SMWM and LeWM on PointMaze-Large are those of
experiments/pointmaze/make_configs.py. Our own model on these two tasks is not written here: see
experiments/pointmaze and experiments/puzzle.

Every config also gets the Hydra header of the DelftBlue seed configs (job logging off, run dir outside
the code). Everything else stays as in the paper's runs: data keys, frameskip 5, history 1, one-step
clips, batch 256, AdamW lr 1e-4 / weight decay 1e-3, warm-up + cosine schedule, 10 epochs, bf16,
gradient clipping 1.0, 224 px. Every written config is checked against its template as parsed YAML:
any other difference is an error. An existing config with other content is never overwritten.

Usage: make_configs.py [--out configs] [--methods ...] [--datasets ...] [--seeds 0 1 2 3 4]
Writes <out>/<run>.yaml and <out>/runs.tsv (run, method, dataset, eval env, seed, train file).
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
# dataset prefix -> eval env slug (as on DelftBlue: both Reacher sets are evaluated on reacher_eval)
DATASETS = {"tworoom": "tworoom", "pusht": "pusht", "cube": "ogbcube", "reacher_mix": "reacher",
            "reacher": "reacher", "scene": "ogbscene", "pointmaze_large": "ogbpointmaze", "puzzle": "ogbpuzzle"}
BASELINES = ("pldm", "dinowm", "lewam_nosigreg", "lewam")
# the paper's own methods, run only on the new task: method -> (template run stem, run stem)
PAPER_METHODS = {"inverse": "inverse_lambda_1", "sigreg": "sigreg", "policy_goal": "policy_mlp_c2k1_noact_goalfinal"}
# the inverse weight is part of the run name and differs per source dataset
INVERSE_STEM = {"cube": "inverse_lambda_1", "tworoom": "inverse_lambda_0p1"}
METHODS = BASELINES + tuple(PAPER_METHODS)
# new task -> (source prefix, source data, new data, source environment, new environment, pixels and actions only)
NEW_TASKS = {
    "scene": ("cube", "cube_single_expert_train", "scene_single_expert_train", "OGBench-Cube", "OGBench-Scene", False),
    "puzzle": ("cube", "cube_single_expert_train", "puzzle_expert_train", "OGBench-Cube", "OGBench-Puzzle", True),
    "pointmaze_large": ("tworoom", "tworoom_train", "pointmaze_large_train", "TwoRoom", "PointMaze-Large", False),
}
# our own model on the newer tasks comes from experiments/pointmaze and experiments/puzzle
POLICY_GOAL_TASKS = ("scene",)
HEADER = ("defaults:\n"
          "  - override hydra/job_logging: disabled\n"
          "  - override hydra/hydra_logging: disabled\n"
          "  - _self_\n"
          "hydra:\n"
          "  run:\n"
          "    dir: ${oc.env:RUNS_ROOT,results}/_hydra/${subdir}\n"
          "  output_subdir: null\n")
PLDM = {"enabled": True, "std": 18.0, "std_t": 0.7, "cov": 12.0, "cov_t": 0.0, "temp_align": 0.2}
DINOWM = {"backbone": "facebook/dinov2-small", "action_emb_dim": 10,
          "predictor": {"depth": 6, "heads": 16, "mlp_dim": 2048, "dim_head": 64, "dropout": 0.1,
                        "emb_dropout": 0.0}}
# LeWAM: the release's configs/train/base.yaml + gr.yaml (model and loss weights); w_reg is set per method
LEWAM = {"encoder_backbone": "resnet18dp", "encoder_size": "tiny", "z_dim": 192, "proj_hidden": 384,
         "d_model": 192, "n_heads": 4, "depth": 4, "dropout": 0.1, "n_flow_steps": 8,
         "num_actions_pred": 10, "num_states_pred": 1, "action_head": "flow", "state_head": "mse",
         "history_len": 2, "history_stride": 5, "goal_type": "sampled", "H_max": 10,
         "flow_alpha_act": 1.0, "flow_alpha_state": 1.0, "sigreg_grouped": True, "sigreg_proj_dim": 0,
         "p_drop_goal": 0.0, "w_act": 1.0, "w_dyn": 1.0}
LEWAM_W_REG = {"lewam_nosigreg": 0.0, "lewam": 0.04}
LEWAM_KEYS = "    keys_to_load:\n    - pixels\n    - action\n    keys_to_cache:\n    - action\n"
KEYS_BLOCK = (r"^    keys_to_load:\n(?:    - .*\n)+    keys_to_cache:\n(?:    - .*\n)+"
              r"(?:    keys_to_merge:\n(?:      .*\n)+)?(?=subdir:)")


def sub_unique(pattern, repl, text):
    n = len(re.findall(pattern, text, flags=re.M))
    if n != 1:
        raise SystemExit(f"pattern found {n} times, expected once: {pattern}")
    return re.sub(pattern, repl, text, count=1, flags=re.M)


def block(name, mapping, indent):
    """YAML text of {name: mapping} at the given indent."""
    body = yaml.safe_dump({name: mapping}, sort_keys=False, default_flow_style=False)
    return "".join(" " * indent + line + "\n" for line in body.splitlines())


def run_stem(method, src_prefix="cube"):
    if method == "inverse":
        return INVERSE_STEM[src_prefix]
    return PAPER_METHODS.get(method, method)


def make(prefix, method, seed):
    pixels_only = False
    if prefix in NEW_TASKS:
        src_prefix, src_data, dst_data, src_env, dst_env, pixels_only = NEW_TASKS[prefix]
        if method == "policy_goal" and prefix not in POLICY_GOAL_TASKS:
            raise SystemExit(f"policy_goal on {prefix}: use experiments/{prefix.split('_')[0]}/make_configs.py")
    elif method in PAPER_METHODS:
        raise SystemExit(f"{method} on {prefix}: the paper already has these runs")
    else:
        src_prefix, src_data, dst_data, src_env, dst_env = prefix, None, None, None, None
    tpl_stem = run_stem(method, src_prefix) if method in PAPER_METHODS else "sigreg"
    tpl_path = HERE / "templates" / f"{src_prefix}_{tpl_stem}_seed0.yaml"
    tpl = tpl_path.read_text()
    old, new = f"{src_prefix}_{tpl_stem}_seed0", f"{prefix}_{run_stem(method, src_prefix)}_seed{seed}"
    tpl_method = re.search(r"^  method: (.*)$", tpl, re.M).group(1)
    text = tpl
    text = sub_unique(r"^seed: 0$", f"seed: {seed}", text)
    text = sub_unique(rf"^    name: train_{old}$", f"    name: train_{new}", text)
    text = sub_unique(rf"^subdir: {old}$", f"subdir: {new}", text)
    text = sub_unique(r"^  seed: 0$", f"  seed: {seed}", text)  # final_training.seed (2-space indent)
    if src_data:
        text = sub_unique(rf"^    name: {src_data}$", f"    name: {dst_data}", text)
        text = sub_unique(rf"^  environment: {src_env}$", f"  environment: {dst_env}", text)
    if pixels_only and method not in LEWAM_W_REG:
        text = sub_unique(KEYS_BLOCK, LEWAM_KEYS, text)
    if method in BASELINES:
        text = sub_unique(r"^  method: sigreg$", f"  method: {method}", text)
        text = sub_unique(r"^(  sigreg:\n    weight:) 0\.09$", r"\1 0.0", text)
        if method == "pldm":
            text = sub_unique(r"^loss:\n", "loss:\n" + block("pldm", PLDM, 2), text)
            text += block("model", {"type": "jepa"}, 0)
        elif method in LEWAM_W_REG:
            text = sub_unique(KEYS_BLOCK, LEWAM_KEYS, text)
            text += block("model", {"type": "lewam"}, 0)
            text += block("lewam", {**LEWAM, "w_reg": LEWAM_W_REG[method]}, 0)
        else:
            text += block("model", {"type": "dinowm"}, 0) + block("dinowm", DINOWM, 0)
    text = HEADER + text

    # check: parsed YAML differs from the template only where intended
    got, ref = yaml.safe_load(text), yaml.safe_load(tpl)
    for key in ("defaults", "hydra", "model", "dinowm", "lewam"):
        got.pop(key, None)
    got["loss"].pop("pldm", None)
    ref["seed"] = ref["final_training"]["seed"] = seed
    ref["subdir"], ref["wandb"]["config"]["name"] = new, f"train_{new}"
    if src_data:
        ref["data"]["dataset"]["name"] = dst_data
        ref["final_training"]["environment"] = dst_env
    if pixels_only:
        ref["data"]["dataset"]["keys_to_load"] = ["pixels", "action"]
        ref["data"]["dataset"]["keys_to_cache"] = ["action"]
        ref["data"]["dataset"].pop("keys_to_merge", None)
    if method in BASELINES:
        ref["final_training"]["method"] = method
        ref["loss"]["sigreg"]["weight"] = 0.0
        if method in LEWAM_W_REG:
            ref["data"]["dataset"]["keys_to_load"] = ["pixels", "action"]
            ref["data"]["dataset"]["keys_to_cache"] = ["action"]
            ref["data"]["dataset"].pop("keys_to_merge", None)
    else:
        ref["final_training"]["method"] = tpl_method
    if got != ref:
        raise SystemExit(f"{new}: unexpected difference from {tpl_path.name}")
    parsed = yaml.safe_load(text)
    assert parsed["wm"]["history_size"] == 1 and parsed["loader"]["batch_size"] == 256
    if method in BASELINES:
        assert parsed["model"]["type"] == {"pldm": "jepa", "dinowm": "dinowm"}.get(method, "lewam")
        assert parsed["loss"]["inverse"]["weight"] == 0.0 and parsed["loss"]["policy"]["weight"] == 0.0
    if method in LEWAM_W_REG:
        assert parsed["lewam"]["w_reg"] == LEWAM_W_REG[method] and parsed["loss"]["sigreg"]["weight"] == 0.0
        assert parsed["lewam"]["history_stride"] == parsed["data"]["dataset"]["frameskip"] == 5
        assert parsed["lewam"]["z_dim"] == parsed["wm"]["embed_dim"]
    return new, text, parsed["data"]["dataset"]["name"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "configs")
    ap.add_argument("--methods", nargs="+", default=["pldm", "dinowm"], choices=METHODS)
    ap.add_argument("--datasets", nargs="+", default=[d for d in DATASETS if d not in NEW_TASKS],
                    choices=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in args.methods:
        for prefix in args.datasets:
            if method in PAPER_METHODS and prefix not in NEW_TASKS:
                continue  # the paper's runs on its own datasets already exist
            for seed in args.seeds:
                name, text, train_file = make(prefix, method, seed)
                path = args.out / f"{name}.yaml"
                if path.exists() and path.read_text() != text:
                    raise SystemExit(f"{path} exists with other content; not overwritten")
                path.write_text(text)
                rows.append((name, method, prefix, DATASETS[prefix], str(seed), train_file))
    manifest = args.out / "runs.tsv"
    old = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines()[1:]:
            old[line.split("\t")[0]] = line
    for r in rows:
        old[r[0]] = "\t".join(r)
    manifest.write_text("run\tmethod\tdataset\teval_env\tseed\ttrain_file\n" + "\n".join(old[k] for k in sorted(old)) + "\n")
    print(f"wrote {len(rows)} configs to {args.out} ({len(old)} in runs.tsv)")


if __name__ == "__main__":
    sys.exit(main())
