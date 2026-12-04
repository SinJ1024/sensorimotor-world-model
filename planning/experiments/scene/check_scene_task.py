#!/usr/bin/env python3
"""Check the Scene planning task and its end-effector success rule before any Scene eval counts.

It samples the eval tasks exactly as eval.py does (rows of the held-out file whose goal, 25 steps
later, lies in the same episode; numpy default_rng(task_seed)), restores every start the way
config/eval/env/ogbscene.yaml does (set_state, the four target callables and set_goal_effector on
env.unwrapped of swm/OGBSceneEEF-v0 after a reset) and reports

  1. from the stored states alone: tasks whose objects already match the goal at the start (cube
     within 4 cm, both buttons, drawer and window within 4 cm), and how many of those also have the
     end effector within --eef-threshold of the goal row's (solved before the start);
  2. success within the budget for fixed action sequences, under both rules at once
     (objects only | objects and end effector):
       replay   the dataset's own 25 actions, then no action (must reach nearly every goal)
       zero     no action                                   (tasks solved before they start)
       random   uniform random actions                      (chance level)
  3. with --world: replay and zero once more through stable-worldmodel's World, built by the eval
     code itself (--eval-py) from config/eval/env/ogbscene.yaml, on the first --world-tasks tasks;
     per task the result must equal part 2.

Parts 2 and 3 step the env without rendering (ob_type states); the Scene frames of the dataset were
stored as JPEG by stable-worldmodel, so stored and rendered frames are not compared here.

Usage: python check_scene_task.py <eval_h5> [--task-seed 46025] [--num-eval 100] [--goal-offset 25]
           [--budget 50] [--eef-threshold 0.04] [--world --eval-py <eval.py> --world-tasks 25]
Exit code 1 if a check fails.
"""
import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:  # the file may be stored without third-party filters
    pass

PLANNING = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PLANNING))

ENV_ID = "swm/OGBSceneEEF-v0"
EEF_COL = "proprio_effector_pos"
COLS = ("qpos", "qvel", "action", EEF_COL, "privileged_button_0_state", "privileged_button_1_state",
        "privileged_block_0_pos", "privileged_block_0_quat", "privileged_drawer_pos", "privileged_window_pos")
ACTION_DIM = 5
OBJECT_TOL = 0.04  # SceneEnv._compute_successes: cube, drawer and window within 4 cm


def sample_tasks(ep_idx, step_idx, num_eval, goal_offset, seed):
    """eval.py's sample_start_indices on plain arrays."""
    ep_len = {int(e): int(step_idx[ep_idx == e].max()) + 1 for e in np.unique(ep_idx)}
    max_start = np.array([ep_len[int(e)] - goal_offset - 1 for e in ep_idx])
    valid = np.nonzero(step_idx <= max_start)[0]
    picks = np.random.default_rng(seed).choice(len(valid) - 1, size=num_eval, replace=False)
    return np.sort(valid[picks]), len(valid)


def scalar(x):
    return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])


def make_env(eef_threshold, max_episode_steps):
    import gymnasium as gym
    import scene_env  # noqa: F401  registers the id

    return gym.make(ENV_ID, max_episode_steps=max_episode_steps, ob_type="states", multiview=False,
                    width=224, height=224, visualize_info=False, terminate_at_goal=True,
                    eef_threshold=eef_threshold)


def restore(env, d, r, g):
    """What the callables of ogbscene.yaml do, with the same dataset values."""
    env.reset(seed=0)
    u = env.unwrapped
    u.set_state(d["qpos"][r], d["qvel"][r], button_state_0=d["privileged_button_0_state"][r],
                button_state_1=d["privileged_button_1_state"][r])
    u.set_cube_target_pos(0, d["privileged_block_0_pos"][g], d["privileged_block_0_quat"][g])
    u.set_target_button_state(0, d["privileged_button_0_state"][g])
    u.set_target_button_state(1, d["privileged_button_1_state"][g])
    u.set_target_drawer_pos(d["privileged_drawer_pos"][g])
    u.set_target_window_pos(d["privileged_window_pos"][g])
    u.set_goal_effector(d[EEF_COL][g])
    return u


def rollout(env, d, r, g, policy, budget):
    """First step (1-based, 0 = never) at which each rule holds. The full rule implies the
    objects-only rule, so one rollout that stops at the full rule's success gives both."""
    u = restore(env, d, r, g)
    first_obj = first_full = 0
    for t in range(budget):
        env.step(policy(t))
        if u._object_success and not first_obj:
            first_obj = t + 1
        if u._success:
            first_full = t + 1
            break
    return first_obj, first_full


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_h5")
    ap.add_argument("--task-seed", type=int, default=46025)
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--eef-threshold", type=float, default=0.04)
    ap.add_argument("--world", action="store_true", help="also run replay and zero through swm.World")
    ap.add_argument("--eval-py", default=str(PLANNING / "eval.py"), help="the eval.py whose build_world is used")
    ap.add_argument("--world-tasks", type=int, default=25,
                    help="--world runs on the first N of the sampled tasks (one env each)")
    args = ap.parse_args()
    G = args.goal_offset

    with h5py.File(args.eval_h5, "r") as h:
        ep_col = "episode_idx" if "episode_idx" in h else "ep_idx"
        ep_idx, step_idx = h[ep_col][:], h["step_idx"][:]
        rows, n_valid = sample_tasks(ep_idx, step_idx, args.num_eval, G, args.task_seed)
        goal_rows = rows + G
        assert np.array_equal(ep_idx[rows], ep_idx[goal_rows]), "a goal row is in another episode"
        d = {k: h[k][:] for k in COLS}
    assert d["action"].shape[1] == ACTION_DIM, d["action"].shape
    print(f"{args.eval_h5}: {len(ep_idx)} rows, {len(np.unique(ep_idx))} episodes, {n_valid} valid starts, "
          f"{len(rows)} tasks (task seed {args.task_seed}, goal {G} steps ahead, budget {args.budget})")
    ok = True

    # 1. the tasks themselves, from the stored states
    cube = np.linalg.norm(d["privileged_block_0_pos"][goal_rows][:, :3] - d["privileged_block_0_pos"][rows][:, :3], axis=1) <= OBJECT_TOL
    buttons = np.array([all(scalar(d[f"privileged_button_{i}_state"][g]) == scalar(d[f"privileged_button_{i}_state"][r])
                            for i in (0, 1)) for r, g in zip(rows, goal_rows)])
    drawer = np.array([abs(scalar(d["privileged_drawer_pos"][g]) - scalar(d["privileged_drawer_pos"][r])) <= OBJECT_TOL
                       for r, g in zip(rows, goal_rows)])
    window = np.array([abs(scalar(d["privileged_window_pos"][g]) - scalar(d["privileged_window_pos"][r])) <= OBJECT_TOL
                       for r, g in zip(rows, goal_rows)])
    objects = cube & buttons & drawer & window
    eef_dist = np.linalg.norm(d[EEF_COL][goal_rows][:, :3] - d[EEF_COL][rows][:, :3], axis=1)
    near = eef_dist < args.eef_threshold
    print(f"unchanged between start and goal: cube {cube.sum()}, buttons {buttons.sum()}, drawer {drawer.sum()}, "
          f"window {window.sum()} tasks; all objects {objects.sum()} tasks (solved before the start under the "
          f"objects-only rule)")
    print(f"end-effector distance start to goal: mean {eef_dist.mean():.3f} m, median {np.median(eef_dist):.3f}, "
          f"min {eef_dist.min():.3f}; within {args.eef_threshold} m: {near.sum()} tasks; all objects AND within: "
          f"{int((objects & near).sum())} tasks (solved before the start under the full rule)")

    env = make_env(args.eef_threshold, 2 * args.budget)
    env.reset(seed=0)
    u = env.unwrapped
    print(f"env: {env}; nq {u._model.nq}, nv {u._model.nv}, mode {u._mode}, eef threshold {u._eef_threshold}, "
          f"base class {type(u).__mro__[1].__module__}.{type(u).__mro__[1].__name__}, action space {env.action_space}")

    # 2. fixed action sequences
    rng = np.random.default_rng(args.task_seed)
    zero = np.zeros(ACTION_DIM, dtype=np.float32)
    results = {}
    for name in ("replay", "zero", "random"):
        fo, ff = [], []
        for r, g in zip(rows, goal_rows):
            if name == "replay":
                def policy(t, r=r):
                    return d["action"][r + t] if t < G else zero
            elif name == "zero":
                def policy(t):
                    return zero
            else:
                def policy(t):
                    return rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
            a, b = rollout(env, d, r, g, policy, args.budget)
            fo.append(a)
            ff.append(b)
        fo, ff = np.array(fo), np.array(ff)
        results[name] = (fo > 0, ff > 0)
        print(f"{name:7s}: objects only {100 * (fo > 0).mean():5.1f} %"
              + (f" (mean steps {fo[fo > 0].mean():.1f})" if (fo > 0).any() else "")
              + f" | objects and end effector {100 * (ff > 0).mean():5.1f} %"
              + (f" (mean steps {ff[ff > 0].mean():.1f})" if (ff > 0).any() else ""))
    env.close()
    if results["replay"][1].mean() < 0.9:
        print("FAIL the replay of the data reaches fewer than 90 % of the goals under the full rule")
        ok = False
    if results["zero"][1].sum() > (objects & near).sum() + 5:
        print("FAIL no action solves clearly more tasks under the full rule than the stored states allow")
        ok = False

    # 3. the same through stable-worldmodel's World and the eval code
    if args.world:
        ok = world_check(args, rows, d, results) and ok

    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def world_check(args, rows, d, results):
    import gc
    import importlib.util

    import scene_env  # noqa: F401
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location("planning_eval", args.eval_py)
    planning_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planning_eval)

    cfg = OmegaConf.merge(OmegaConf.load(PLANNING / "config/eval/base.yaml"),
                          OmegaConf.load(PLANNING / "config/eval/env/ogbscene.yaml"))
    cfg = OmegaConf.to_container(cfg, resolve=False)
    n = min(args.world_tasks, args.num_eval)
    cfg["eval"].update(num_eval=n, goal_offset_steps=args.goal_offset, eval_budget=args.budget)
    cfg["world"]["num_envs"] = n
    cfg["world"]["eef_threshold"] = args.eef_threshold
    os.environ.setdefault("STABLEWM_HOME", str(Path(args.eval_h5).resolve().parent))
    name = Path(args.eval_h5).stem
    dataset = swm.data.HDF5Dataset(name, keys_to_cache=cfg["dataset"]["keys_to_cache"])
    # the same tasks as above (eval.py returns them in row order, as `rows`), then the first n of them
    episodes, start_steps = planning_eval.sample_start_indices(dataset, args.num_eval, args.goal_offset, args.task_seed)
    episodes, start_steps = episodes[:n], start_steps[:n]
    G = args.goal_offset
    acts = np.stack([d["action"][r:r + G] for r in rows[:n]])  # (n, G, 5)

    class Fixed(swm.policy.BasePolicy):
        def __init__(self, replay):
            super().__init__()
            self.replay, self.t = replay, 0

        def get_action(self, info, **kwargs):
            a = acts[:, self.t] if (self.replay and self.t < G) else np.zeros((n, ACTION_DIM), dtype=np.float32)
            self.t += 1
            return np.asarray(a, dtype=np.float32)

    good = True
    for label, replay in (("replay", True), ("zero", False)):
        world = planning_eval.build_world(cfg)
        world.set_policy(Fixed(replay))
        m = world.evaluate_from_dataset(dataset, start_steps=start_steps, goal_offset_steps=G,
                                        eval_budget=args.budget, episodes_idx=episodes,
                                        callables=cfg["eval"]["callables"], save_video=False)
        got = np.asarray(m["episode_successes"]).astype(bool)
        want = (results[label][1] if np.isfinite(args.eef_threshold) else results[label][0])[:n]
        differ = int((got != want).sum())
        print(f"world {label:6s}: success {m['success_rate']:5.1f} % through swm.World and {Path(args.eval_py).parent.name}/eval.py; "
              f"{differ} of {len(got)} tasks differ from the direct rollout")
        world.close()
        # free the first World's envs before the second is built (the Puzzle check ran out of 16 GB there)
        del world
        gc.collect()
        if differ > 2:
            print("FAIL the World path does not reproduce the direct rollouts")
            good = False
    return good


if __name__ == "__main__":
    sys.exit(main())
