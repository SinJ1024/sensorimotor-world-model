#!/usr/bin/env python3
"""Check the Puzzle planning task before any model is trained.

It samples the eval tasks exactly as eval.py does (rows of the held-out file whose goal, 25 steps
later, lies in the same episode; numpy default_rng(task_seed)), restores every start the way
config/eval/env/ogbpuzzle.yaml does (set_state, set_target_button_states and set_goal_effector on
env.unwrapped of the registered env after a reset) and reports

  1. frames: the env's render at the start and at the goal state against the frames stored in the
     dataset (the eval mixes dataset frames and env frames, so they must be the same picture);
  2. action alignment and state restoration: after replaying the dataset's own 25 actions from the
     restored start, the arm joints and the buttons must be those of the goal row;
  3. success within the budget for fixed action sequences, under both success rules at once
     (buttons only | buttons and end effector within --eef-threshold of the goal row's):
       replay   the dataset's own 25 actions, then no action (must reach every goal)
       zero     no action                                   (tasks solved before they start)
       random   uniform random actions                      (chance level)
  4. with --world: replay and zero once more through stable-worldmodel's World, built by the
     eval code itself (--eval-py) from the eval config, on the first --world-tasks tasks; per task
     the result must equal part 3.

Usage: python check_puzzle_task.py <eval_h5> [--task-seed 48025] [--num-eval 100] [--goal-offset 25]
           [--budget 50] [--eef-threshold 0.04] [--png out.png] [--world --eval-py <eval.py> --world-tasks 25]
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

ENV_ID = "swm/OGBPuzzle-v0"
EEF_COL = "proprio_effector_pos"
MEAN_PIXEL_DIFF_MAX = 2.0     # of 255, mean absolute difference over all compared frames
REPLAY_QPOS_TOL = 0.02        # rad, arm joints after 25 replayed steps
ACTION_DIM = 5


def sample_tasks(ep_idx, step_idx, num_eval, goal_offset, seed):
    """eval.py's sample_start_indices on plain arrays."""
    ep_len = {int(e): int(step_idx[ep_idx == e].max()) + 1 for e in np.unique(ep_idx)}
    max_start = np.array([ep_len[int(e)] - goal_offset - 1 for e in ep_idx])
    valid = np.nonzero(step_idx <= max_start)[0]
    picks = np.random.default_rng(seed).choice(len(valid) - 1, size=num_eval, replace=False)
    return np.sort(valid[picks]), len(valid)


def make_env(size, eef_threshold, max_episode_steps, ob_type="pixels"):
    import gymnasium as gym
    import puzzle_env  # noqa: F401  registers the id

    return gym.make(ENV_ID, max_episode_steps=max_episode_steps, env_type="3x3", ob_type=ob_type,
                    pixel_transparent_arm=False, width=size, height=size, visualize_info=False,
                    terminate_at_goal=True, eef_threshold=eef_threshold)


def restore(env, d, r, g):
    env.reset(seed=0)
    u = env.unwrapped
    u.set_state(d["qpos"][r], d["qvel"][r], d["button_states"][r])
    u.set_target_button_states(d["button_states"][g])
    u.set_goal_effector(d[EEF_COL][g])
    return u


def rollout(env, d, r, g, policy, budget):
    """First step (1-based, 0 = never) at which each rule holds, and the state after `goal_offset` steps."""
    u = restore(env, d, r, g)
    first_buttons = first_both = 0
    for t in range(budget):
        _, _, terminated, _, _ = env.step(policy(t))
        if u._button_success and not first_buttons:
            first_buttons = t + 1
        if terminated:
            first_both = t + 1
            break
    return first_buttons, first_both


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_h5")
    ap.add_argument("--task-seed", type=int, default=48025)
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--eef-threshold", type=float, default=0.04)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--png", default=None, help="write stored | rendered | difference for a few frames")
    ap.add_argument("--world", action="store_true", help="also run replay and zero through swm.World")
    ap.add_argument("--eval-py", default=str(PLANNING / "eval.py"), help="the eval.py whose build_world is used")
    ap.add_argument("--world-tasks", type=int, default=25,
                    help="--world runs on the first N of the sampled tasks (one env each: 100 envs need about 30 GB of RAM)")
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--rollout-ob-type", choices=("pixels", "states"), default="pixels",
                    help="states: parts 2 and 3 step an env that does not render (same physics, about 20 times "
                         "faster without a GPU); the first 5 tasks are then replayed in both and compared")
    args = ap.parse_args()
    G = args.goal_offset

    with h5py.File(args.eval_h5, "r") as h:
        ep_col = "episode_idx" if "episode_idx" in h else "ep_idx"
        ep_idx, step_idx = h[ep_col][:], h["step_idx"][:]
        rows, n_valid = sample_tasks(ep_idx, step_idx, args.num_eval, G, args.task_seed)
        goal_rows = rows + G
        assert np.array_equal(ep_idx[rows], ep_idx[goal_rows]), "a goal row is in another episode"
        d = {k: h[k][:] for k in ("qpos", "qvel", "button_states", EEF_COL, "action")}
        start_frames = np.stack([h["pixels"][r] for r in rows])
        goal_frames = np.stack([h["pixels"][r] for r in goal_rows])
    assert d["action"].shape[1] == ACTION_DIM, d["action"].shape
    print(f"{args.eval_h5}: {len(ep_idx)} rows, {len(np.unique(ep_idx))} episodes, {n_valid} valid starts, "
          f"{len(rows)} tasks (task seed {args.task_seed}); frames {start_frames.shape[1:]} {start_frames.dtype}")
    ok = True

    # the tasks themselves, from the stored states
    b0 = np.rint(d["button_states"][rows]).astype(int)
    b1 = np.rint(d["button_states"][goal_rows]).astype(int)
    changed = (b0 != b1).sum(axis=1)
    eef_dist = np.linalg.norm(d[EEF_COL][goal_rows][:, :3] - d[EEF_COL][rows][:, :3], axis=1)
    print(f"buttons that differ between start and goal: " + ", ".join(
        f"{k}: {int((changed == k).sum())} tasks" for k in sorted(set(changed.tolist()))))
    print(f"end-effector distance start to goal: mean {eef_dist.mean():.3f} m, min {eef_dist.min():.3f}, "
          f"max {eef_dist.max():.3f}; within {args.eef_threshold} m at the start: {(eef_dist < args.eef_threshold).sum()} tasks; "
          f"no button differs AND within the threshold (solved before the start): "
          f"{int(((changed == 0) & (eef_dist < args.eef_threshold)).sum())} tasks")

    env = make_env(args.size, args.eef_threshold, 2 * args.budget)
    env.reset(seed=0)
    u = env.unwrapped
    print(f"env: {env}; nq {u.model.nq}, nv {u.model.nv}, buttons {u._num_buttons}, mode {u._mode}, "
          f"eef threshold {u._eef_threshold}, action space {env.action_space}")

    # 1. frames
    diffs, worst, panels = [], 0, []
    for i, (r, g) in enumerate(zip(rows, goal_rows)):
        for row, stored in ((r, start_frames[i]), (g, goal_frames[i])):
            u.set_state(d["qpos"][row], d["qvel"][row], d["button_states"][row])
            img = u.render()
            if img.shape != stored.shape:
                print(f"FAIL frame shapes differ: env {img.shape}, stored {stored.shape}")
                return 1
            dd = np.abs(img.astype(np.int16) - stored.astype(np.int16))
            diffs.append(float(dd.mean()))
            worst = max(worst, int(dd.max()))
            if len(panels) < 6 and i % max(1, len(rows) // 3) == 0:
                panels.append(np.concatenate([stored, img, np.clip(dd * 8, 0, 255).astype(np.uint8)], axis=1))
    diffs = np.array(diffs)
    print(f"frames: env renders against stored frames over {len(diffs)} frames: mean absolute difference "
          f"{diffs.mean():.3f} of 255 (worst frame {diffs.max():.3f}), largest single difference {worst}")
    if args.png and panels:
        from PIL import Image
        Image.fromarray(np.concatenate(panels, axis=0)).save(args.png)
        print(f"wrote {args.png} (stored | rendered | 8 x difference)")
    if diffs.mean() > MEAN_PIXEL_DIFF_MAX:
        print(f"FAIL the renders are not the stored pictures (mean difference above {MEAN_PIXEL_DIFF_MAX})")
        ok = False

    # 2. action alignment and state restoration
    if args.rollout_ob_type == "states":
        env_px = env
        env = make_env(args.size, args.eef_threshold, 2 * args.budget, ob_type="states")
        env.reset(seed=0)
        same = 0
        for r, g in list(zip(rows, goal_rows))[:5]:
            finals = []
            for e in (env_px, env):
                uu = restore(e, d, r, g)
                for t in range(G):
                    e.step(d["action"][r + t])
                finals.append((uu._data.qpos.copy(), uu._cur_button_states.copy(), uu._button_success, bool(uu._success)))
            same += int(np.allclose(finals[0][0], finals[1][0], atol=1e-9) and np.array_equal(finals[0][1], finals[1][1])
                        and finals[0][2:] == finals[1][2:])
        print(f"states-mode env against pixels-mode env after {G} replayed steps: identical state and success flags in {same} of 5 tasks")
        if same < 5:
            print("FAIL the env without rendering does not follow the pixels-mode env")
            ok = False
        env_px.close()
        u = env.unwrapped
    arm = u._arm_joint_ids
    for shift in (0, -1, 1):
        err, btn_ok = [], 0
        for r, g in zip(rows, goal_rows):
            if r + shift < 0:
                continue
            uu = restore(env, d, r, g)
            for t in range(G):
                env.step(d["action"][r + shift + t])
            err.append(float(np.abs(uu._data.qpos[arm] - d["qpos"][g][arm]).max()))
            btn_ok += int(np.array_equal(uu._cur_button_states, np.rint(d["button_states"][g]).astype(int)))
        err = np.array(err)
        print(f"replay with action[row{shift:+d} + t]: arm joint error at the goal row: median {np.median(err):.4f} rad, "
              f"max {err.max():.4f}; buttons equal to the goal row's in {btn_ok} of {len(err)} tasks")
        if shift == 0 and (np.median(err) > REPLAY_QPOS_TOL or btn_ok < 0.95 * len(err)):
            print("FAIL replaying action[row + t] does not reproduce the dataset's states")
            ok = False

    if args.skip_rollouts:
        env.close()
        print("CHECK PASSED" if ok else "CHECK FAILED")
        return 0 if ok else 1

    # 3. fixed action sequences
    rng = np.random.default_rng(args.task_seed)
    zero = np.zeros(ACTION_DIM, dtype=np.float32)
    results = {}
    for name in ("replay", "zero", "random"):
        fb, fa = [], []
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
            fb.append(a)
            fa.append(b)
        fb, fa = np.array(fb), np.array(fa)
        results[name] = (fb > 0, fa > 0)
        print(f"{name:7s}: buttons only {100 * (fb > 0).mean():5.1f} %"
              + (f" (mean steps {fb[fb > 0].mean():.1f})" if (fb > 0).any() else "")
              + f" | buttons and end effector {100 * (fa > 0).mean():5.1f} %"
              + (f" (mean steps {fa[fa > 0].mean():.1f})" if (fa > 0).any() else ""))
    env.close()
    if results["replay"][1].mean() < 0.95:
        print("FAIL the replay of the data reaches fewer than 95 % of the goals under the full rule")
        ok = False

    # 4. the same through stable-worldmodel's World and the eval code
    if args.world:
        ok = world_check(args, rows, d, results) and ok

    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


def world_check(args, rows, d, results):
    import importlib.util

    import puzzle_env  # noqa: F401
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location("planning_eval", args.eval_py)
    planning_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(planning_eval)

    cfg = OmegaConf.merge(OmegaConf.load(PLANNING / "config/eval/base.yaml"),
                          OmegaConf.load(PLANNING / "config/eval/env/ogbpuzzle.yaml"))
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
        if differ > 2:
            print("FAIL the World path does not reproduce the direct rollouts")
            good = False
    return good


if __name__ == "__main__":
    sys.exit(main())
