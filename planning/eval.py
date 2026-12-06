"""Planning evaluation for latent world model checkpoints.

Loads one or more trained JEPA runs (rebuilt from their saved config.yaml
and Lightning last.ckpt) and evaluates each with a CEM planner using
stable_worldmodel's World + CEMSolver + WorldModelPolicy.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_pretraining as spt
import stable_worldmodel as swm

REPO_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("REPO_ROOT", str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from jepa import JEPA
from module import ARPredictor, Embedder, InverseModel, MLP
from utils import load_composed_config


# The le-wm TwoRoom eval dataset stores start/goal as numpy pos_agent/pos_target,
# which the eval callables inject into the env's agent_position/target_position.
# TwoRoomEnv.step() then does `agent_position + action_t * speed` mixing numpy with
# torch and raises a TypeError. The injected positions are correct; only the dtype
# is wrong (reset() keeps them as torch). Coerce to torch at step time.
try:
    import torch as _torch
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv as _TwoRoomEnv

    _twm_orig_step = _TwoRoomEnv.step

    def _twm_coerced_step(self, action):
        ap = getattr(self, "agent_position", None)
        tp = getattr(self, "target_position", None)
        if ap is not None and not _torch.is_tensor(ap):
            self.agent_position = _torch.as_tensor(ap, dtype=_torch.float32)
        if tp is not None and not _torch.is_tensor(tp):
            self.target_position = _torch.as_tensor(tp, dtype=_torch.float32)
        return _twm_orig_step(self, action)

    _TwoRoomEnv.step = _twm_coerced_step
except Exception:
    pass


def build_jepa(cfg):
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim
    return JEPA(
        encoder=encoder,
        predictor=ARPredictor(
            num_frames=int(cfg.wm.get("history_size", 1)),
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        ),
        action_encoder=Embedder(input_dim=effective_act_dim, emb_dim=embed_dim),
        projector=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        inverse_model=InverseModel(
            embed_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.inverse.get("hidden_dim", 256),
        ),
    )


def load_jepa_from_run(run_dir: Path, device: str = "cuda", return_state: bool = False):
    run_dir = Path(run_dir)
    train_cfg = OmegaConf.load(run_dir / "config.yaml")
    model_type = str(train_cfg.get("model", {}).get("type", "jepa"))
    if model_type == "dinowm":
        # DINO-WM baseline: same CEM, cost = MSE to the goal's DINOv2 patch features
        from dinowm import build_dinowm

        model = build_dinowm(train_cfg)
    elif model_type == "lewam":
        # LeWAM baseline: same CEM, candidates imagined with LeWAM's dynamics from its two-frame
        # history, cost = mean squared distance of the last imagined latent to the goal latent
        from lewam import build_lewam

        model = build_lewam(train_cfg)
    elif model_type == "jepa":
        model = build_jepa(train_cfg)
    else:
        raise ValueError(f"{run_dir}: unknown model.type={model_type!r}")
    ckpt = torch.load(
        run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    configured_epochs = int(train_cfg.trainer.max_epochs)
    checkpoint_epoch = int(ckpt.get("epoch", -1))
    if configured_epochs != 10 or checkpoint_epoch != 9:
        raise RuntimeError(
            f"{run_dir}: paper evaluation requires trainer.max_epochs=10 and "
            f"a completed epoch-9 checkpoint; got max_epochs={configured_epochs}, "
            f"checkpoint_epoch={checkpoint_epoch}"
        )
    state = {
        k[len("model.") :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith("model.")
    }
    full_state = dict(state)
    # The paper evaluates the encoder and forward model through CEM.  A run
    # trained with the experimental policy regularizer also stores an auxiliary
    # policy head, but that head is not part of the paper evaluation path.
    policy_weight = float(train_cfg.loss.get("policy", {}).get("weight", 0.0))
    policy_keys = [key for key in state if key.startswith("policy_model.")]
    if policy_weight > 0.0 and not policy_keys:
        raise RuntimeError(
            f"{run_dir}: config enables the policy regularizer, but the "
            "checkpoint contains no policy_model weights"
        )
    # Likewise the goal-conditioned policy heads (loss.goal_policy) are
    # training-time regularizers only.
    goal_keys = [key for key in state if key.startswith("goal_policy.")]
    state = {
        key: value
        for key, value in state.items()
        if not key.startswith(("policy_model.", "goal_policy."))
    }
    policy_state = {k: v for k, v in full_state.items()
                    if k.startswith("policy_model.")} if return_state else None
    model.load_state_dict(state, strict=True)
    if policy_keys or goal_keys:
        print(
            f"[{run_dir.name}] found and excluded {len(policy_keys)} policy-head and "
            f"{len(goal_keys)} goal-conditioned-policy tensors; paper evaluation uses CEM"
        )
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if return_state:
        return model, train_cfg, policy_state
    return model, train_cfg


def img_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.Resize(size=img_size),
        ]
    )


def fit_processors(dataset, keys_to_cache):
    process = {}
    for col in keys_to_cache:
        if col == "pixels":
            continue
        proc = preprocessing.StandardScaler()
        data = dataset.get_col_data(col)
        data = data[~np.isnan(data).any(axis=1)]
        proc.fit(data)
        process[col] = proc
        if col != "action":
            process[f"goal_{col}"] = proc
    return process


def fit_train_action_scaler(train_cfg):
    """The action scaler fitted on the run's training file: the units the model was trained in.

    train.py standardizes every non-pixel column with the training set's mean and std
    (utils.get_column_normalizer). fit_processors fits the scaler on the planning file instead, whose action
    std differs from the training file's by up to 4 % (Reacher-PD: reacher_eval vs reacher_mix_train).
    """
    train_set = swm.data.HDF5Dataset(train_cfg.data.dataset.name, keys_to_cache=["action"])
    return fit_processors(train_set, ["action"])["action"]


def configured_num_envs(cfg):
    return int(cfg.get("world", {}).get("num_envs", cfg["eval"]["num_eval"]))


def build_world(cfg, train_cfg=None):
    world_cfg = dict(cfg["world"])
    env_name = world_cfg.pop("env_name")
    if env_name == "swm/OGBPuzzle-v0":
        # stable-worldmodel does not vendor OGBench's puzzle: puzzle_env.py registers the id
        import puzzle_env  # noqa: F401
    elif env_name == "swm/OGBSceneEEF-v0":
        # Scene with the end-effector success condition: scene_env.py registers the id
        import scene_env  # noqa: F401
    num_envs = int(world_cfg.pop("num_envs", cfg["eval"]["num_eval"]))
    frame_skip = int(world_cfg.pop("frame_skip", 1))
    train_history_size = 1
    if train_cfg is not None and "wm" in train_cfg:
        train_history_size = int(train_cfg.wm.get("history_size", 1) or 1)
    if train_cfg is not None and str(train_cfg.get("model", {}).get("type", "jepa")) == "lewam":
        # LeWAM's history: lewam.history_len frames, lewam.history_stride env steps apart. The frame
        # stack below is spaced by the action block, so the two must agree.
        train_history_size = int(train_cfg.lewam.history_len)
        lewam_block = int(cfg.get("plan_config", {}).get("action_block", 1))
        if train_history_size > 1 and int(train_cfg.lewam.history_stride) != lewam_block:
            raise ValueError(
                f"lewam.history_stride={train_cfg.lewam.history_stride} must equal "
                f"plan_config.action_block={lewam_block}"
            )
    # eval.predictor_history (optional, not the paper protocol) plans with a shorter context.
    train_history_size = int(cfg["eval"].get("predictor_history") or train_history_size)
    model_history_size = int(world_cfg.pop("history_size", train_history_size))
    action_block = int(cfg.get("plan_config", {}).get("action_block", 1))
    default_wrapper_history = (
        (model_history_size - 1) * action_block + 1
        if model_history_size > 1
        else 1
    )
    wrapper_history_size = int(
        world_cfg.pop("wrapper_history_size", default_wrapper_history)
    )
    eval_budget = int(cfg["eval"]["eval_budget"])
    max_episode_steps = int(world_cfg.pop("max_episode_steps", 2 * eval_budget))
    if max_episode_steps < eval_budget:
        raise ValueError(
            "world.max_episode_steps must be >= eval.eval_budget "
            f"(got {max_episode_steps} < {eval_budget})"
        )
    seed = int(world_cfg.pop("seed", cfg.get("seed", 2349867)))

    img_size = int(cfg["eval"].get("img_size", 224))
    image_height = int(world_cfg.get("height", img_size))
    image_width = int(world_cfg.get("width", img_size))

    return swm.World(
        env_name=env_name,
        num_envs=num_envs,
        image_shape=(image_height, image_width),
        seed=seed,
        history_size=wrapper_history_size,
        frame_skip=frame_skip,
        max_episode_steps=max_episode_steps,
        **world_cfg,
    )


def sample_start_indices(dataset, num_eval, goal_offset_steps, seed):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_ids_all = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    ep_unique = np.unique(ep_ids_all)
    ep_len = {int(e): int(step_idx[ep_ids_all == e].max()) + 1 for e in ep_unique}
    max_start_per_row = np.array(
        [ep_len[int(e)] - goal_offset_steps - 1 for e in ep_ids_all]
    )
    valid = np.nonzero(step_idx <= max_start_per_row)[0]
    print(f"{len(valid)} valid starting points found for evaluation.")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(valid) - 1, size=num_eval, replace=False)
    picks = np.sort(valid[picks])
    rows = dataset.get_row_data(picks)
    return rows[col_name].tolist(), rows["step_idx"].tolist()


def collect_results(out_root: Path, preferred_order=None):
    results_by_name = {}
    for metrics_path in sorted(out_root.glob("*/metrics.json")):
        try:
            result = json.loads(metrics_path.read_text())
        except json.JSONDecodeError as exc:
            print(f"Skipping invalid metrics file {metrics_path}: {exc}")
            continue
        name = result.get("name", metrics_path.parent.name)
        results_by_name[name] = result

    preferred_order = preferred_order or []
    ordered_names = [name for name in preferred_order if name in results_by_name]
    ordered_names.extend(
        sorted(name for name in results_by_name if name not in set(ordered_names))
    )
    return [results_by_name[name] for name in ordered_names]


def evaluate_run(run, cfg, out_dir: Path, dataset, episodes, start_steps):
    policy_name = run.get("policy", "cem")

    run_result = {
        "name": run["name"],
        "policy": policy_name,
        "seed": cfg["seed"],
        "task_seed": cfg["eval"].get("task_seed", cfg["seed"]),
    }
    # eval.diagnostics (optional, not the paper protocol): per-task successes (episodes.json) and, for CEM, a
    # trace of every iteration (cem_trace.npz) next to metrics.json
    diagnostics = bool(cfg["eval"].get("diagnostics", False))
    if diagnostics:
        run_result["diagnostics"] = True
    solver = None
    if policy_name == "random":
        print(f"\n=== Evaluating {run['name']} with random policy ===")
        world = build_world(cfg)
        policy = swm.policy.RandomPolicy(seed=cfg["seed"])
    elif policy_name == "cem":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"\n=== Loading {run['name']} from {run['run_dir']} ===")
        warm_mode = (cfg.get("warmstart") or {}).get("mode")
        model, train_cfg, policy_state = load_jepa_from_run(run["run_dir"], device=device, return_state=True)
        pred_hist = cfg["eval"].get("predictor_history")
        if pred_hist:
            # Optional (not the paper protocol): plan a history-H model with only the last
            # pred_hist frames. The predictor attends causally and is trained on every
            # position of its clip, so its first positions are a valid shorter-context model.
            if int(pred_hist) > model.predictor.num_frames:
                raise ValueError(f"eval.predictor_history={pred_hist} exceeds the trained history "
                                 f"{model.predictor.num_frames}")
            model.predictor.num_frames = int(pred_hist)
            run_result["predictor_history"] = int(pred_hist)
            print(f"[{run['name']}] planning with predictor history {pred_hist} "
                  f"(trained with {train_cfg.wm.get('history_size', 1)})")
        world = build_world(cfg, train_cfg=train_cfg)
        process = fit_processors(dataset, cfg["dataset"]["keys_to_cache"])
        # eval.action_stats: "eval" (default, the paper protocol) standardizes the action with the planning
        # file's statistics; "train" (optional) with the run's training file's, as in training
        action_stats = str(cfg["eval"].get("action_stats", "eval"))
        if action_stats == "train":
            process["action"] = fit_train_action_scaler(train_cfg)
        elif action_stats != "eval":
            raise ValueError(f"eval.action_stats must be 'eval' or 'train', got {action_stats!r}")
        run_result["action_stats"] = action_stats
        if "action" in process:
            print(f"[{run['name']}] action scaler from the {action_stats} statistics: "
                  f"mean {np.round(process['action'].mean_, 4).tolist()}, "
                  f"std {np.round(process['action'].scale_, 4).tolist()}")
        transform = {
            "pixels": img_transform(cfg["eval"]["img_size"]),
            "goal": img_transform(cfg["eval"]["img_size"]),
        }
        warm = cfg.get("warmstart") or {}
        if (warm.get("policy_samples") or warm.get("policy_anchor")) and not warm_mode:
            raise ValueError("warmstart.policy_samples / policy_anchor need warmstart.mode (mean or inject)")
        if warm_mode or diagnostics:
            # Optional (not the paper protocol): warm-start CEM with the policy head; let the head's actions enter
            # every CEM iteration (warmstart.policy_samples, warmstart.policy_anchor); record every CEM iteration
            # (eval.diagnostics, plain CEM too: mode "cem").
            from policy_cem import PolicyWarmStartCEM, action_block_reference, build_policy_model, train_action_stats
            head = None
            if warm_mode or float(train_cfg.loss.get("policy", {}).get("weight", 0.0)) > 0.0:
                embed_dim = train_cfg.wm.get("embed_dim", model.encoder.config.hidden_size)
                head = build_policy_model(train_cfg, policy_state, embed_dim)
            train_stats = train_action_stats(train_cfg)
            reference = None
            if diagnostics:
                reference = action_block_reference(train_cfg, train_stats, int(cfg["plan_config"]["action_block"]))
            solver = PolicyWarmStartCEM(
                model=model, policy_head=head, train_stats=train_stats, eval_scaler=process["action"],
                mode=warm_mode or "cem", policy_samples=warm.get("policy_samples"),
                policy_anchor=warm.get("policy_anchor", 0.0), reference=reference, seed=cfg["seed"],
                **cfg["solver"],
            )
            if warm_mode:
                run_result["warmstart"] = warm_mode
                print(f"[{run['name']}] policy warm-start: mode={warm_mode}, CEM n_steps={cfg['solver']['n_steps']}"
                      + (f", policy_samples={solver.policy_samples}" if solver.policy_samples else "")
                      + (f", policy_anchor={solver.policy_anchor}" if solver.policy_anchor else ""))
            if solver.policy_samples:
                run_result["policy_samples"] = solver.policy_samples
            if solver.policy_anchor:
                run_result["policy_anchor"] = solver.policy_anchor
        else:
            solver = swm.solver.CEMSolver(model=model, seed=cfg["seed"], **cfg["solver"])
        plan_cfg = swm.PlanConfig(**cfg["plan_config"])
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform
        )
        run_result["run_dir"] = str(run["run_dir"])
    else:
        raise ValueError(
            f"Unsupported run policy '{policy_name}' for run '{run['name']}'"
        )

    world.set_policy(policy)

    metrics = world.evaluate_from_dataset(
        dataset,
        start_steps=start_steps,
        goal_offset_steps=cfg["eval"]["goal_offset_steps"],
        eval_budget=cfg["eval"]["eval_budget"],
        episodes_idx=episodes,
        callables=cfg["eval"]["callables"],
        save_video=cfg["eval"].get("save_video", True),
        video_path=str(out_dir),
    )
    if "success_rate" not in metrics:
        raise KeyError(
            f"[{run['name']}] evaluation did not return paper metric success_rate"
        )
    success_rate = float(metrics["success_rate"])
    print(f"[{run['name']}] success_rate: {success_rate}")
    if diagnostics:
        # task i of episodes / start_steps ran in env i; the trace has one entry per planning call and env
        success = np.asarray(metrics["episode_successes"], dtype=bool)
        (out_dir / "episodes.json").write_text(json.dumps({
            "episode_idx": [int(e) for e in episodes], "start_step": [int(s) for s in start_steps],
            "success": success.astype(int).tolist(),
        }))
        trace_log = getattr(solver, "trace_log", None)
        if trace_log:
            np.savez_compressed(out_dir / "cem_trace.npz",
                                **{k: np.stack([t[k] for t in trace_log]) for k in trace_log[0]})
        print(f"[{run['name']}] diagnostics: episodes.json ({int(success.sum())} of {len(success)} tasks solved)"
              + (f", cem_trace.npz ({len(trace_log)} planning calls)" if trace_log else ""))
    # Figure 5 reports environment success rate only.  Keep auxiliary values
    # returned by stable-worldmodel out of the persisted evaluation result.
    run_result["metrics"] = {"success_rate": success_rate}
    return run_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to experiment config.yaml")
    parser.add_argument(
        "overrides",
        nargs=argparse.REMAINDER,
        help="optional OmegaConf dotlist overrides, e.g. world.history_size=3",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg_node = load_composed_config(config_path)
    overrides = [override for override in args.overrides if override != "--"]
    if overrides:
        OmegaConf.set_struct(cfg_node, False)
        cfg_node = OmegaConf.merge(cfg_node, OmegaConf.from_dotlist(overrides))
    cfg = OmegaConf.to_container(cfg_node, resolve=True)

    default_runs_root = config_path.parent / "results"
    out_root = Path(os.environ.get("RUNS_ROOT", str(default_runs_root)))
    out_root.mkdir(parents=True, exist_ok=True)

    missing = []
    for run in cfg["runs"]:
        policy_name = run.get("policy", "cem")
        if policy_name == "random":
            continue
        if policy_name != "cem":
            raise ValueError(
                f"Unsupported run policy '{policy_name}' for run '{run['name']}'"
            )
        rd = Path(run["run_dir"])
        if not (rd / "config.yaml").is_file():
            missing.append(f"  - {run['name']}: missing {rd / 'config.yaml'}")
        if not (rd / "checkpoints" / "last.ckpt").is_file():
            missing.append(f"  - {run['name']}: missing {rd / 'checkpoints' / 'last.ckpt'}")
    if missing:
        raise FileNotFoundError(
            "Preflight failed — the following checkpoints/configs are not present "
            "on this filesystem:\n" + "\n".join(missing)
        )
    print(f"Preflight OK — {len(cfg['runs'])} runs resolved.")

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    dataset = swm.data.HDF5Dataset(
        cfg["eval"]["dataset_name"],
        keys_to_cache=cfg["dataset"]["keys_to_cache"],
    )
    task_seed = int(cfg["eval"].get("task_seed", cfg["seed"]))
    print(f"Sampling evaluation tasks with seed={task_seed}.")
    episodes, start_steps = sample_start_indices(
        dataset,
        configured_num_envs(cfg),
        cfg["eval"]["goal_offset_steps"],
        task_seed,
    )

    for run in cfg["runs"]:
        run_out = out_root / run["name"]
        run_out.mkdir(parents=True, exist_ok=True)
        result = evaluate_run(run, cfg, run_out, dataset, episodes, start_steps)
        (run_out / "metrics.json").write_text(json.dumps(result, indent=2, default=str))

    summary_path = out_root / "summary.json"
    all_results = collect_results(
        out_root, preferred_order=[run["name"] for run in cfg["runs"]]
    )
    summary_path.write_text(json.dumps(all_results, indent=2, default=str))
    print(f"\nWrote summary to {summary_path}")

    print("\n=== Planning eval summary ===")
    for r in all_results:
        print(f"  {r['name']}: {r['metrics']}")


if __name__ == "__main__":
    main()
