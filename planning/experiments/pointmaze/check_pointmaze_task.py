#!/usr/bin/env python3
"""Check the PointMaze planning task before any model is trained (no model, no stable-worldmodel World).

It samples the eval tasks exactly as eval.py does (rows of the held-out file whose goal, 25 steps
later, lies in the same episode; numpy default_rng(task_seed)), restores every start the way
config/eval/env/ogbpointmaze.yaml does (set_state and set_goal on env.unwrapped of the registered
env after a reset) and reports

  1. frames: the env's render at the start state and at the goal state against the frames stored
     in the dataset (must agree up to GPU rounding: the eval mixes dataset frames and env frames);
  2. success within the budget for fixed action sequences:
       replay   the dataset's own 25 actions, then no action (must reach every goal)
       zero     no action                       (tasks that are solved before they start)
       random   uniform random actions          (chance level)
       greedy   straight towards the goal, using the true positions (how often a wall is in the way)

Usage: python check_pointmaze_task.py <eval_h5> [--task-seed 47025] [--num-eval 100]
                                      [--goal-offset 25] [--budget 50] [--maze large]
Exit code 1 if a frame differs by more than 2 of 255 or the replay misses a goal.
"""
import argparse
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

ENV_ID = "swm/OGBPointMaze-v0"
MAX_PIXEL_DIFF = 2


def sample_tasks(ep_idx, step_idx, num_eval, goal_offset, seed):
    """eval.py's sample_start_indices on plain arrays."""
    ep_len = {int(e): int(step_idx[ep_idx == e].max()) + 1 for e in np.unique(ep_idx)}
    max_start = np.array([ep_len[int(e)] - goal_offset - 1 for e in ep_idx])
    valid = np.nonzero(step_idx <= max_start)[0]
    picks = np.random.default_rng(seed).choice(len(valid) - 1, size=num_eval, replace=False)
    return np.sort(valid[picks]), len(valid)


def rollout(env, qpos, qvel, goal_xy, policy, budget):
    env.reset(seed=0)
    u = env.unwrapped
    u.set_state(qpos, qvel)
    u.set_goal(goal_xy=goal_xy)
    for t in range(budget):
        _, _, terminated, _, info = env.step(policy(t, u.get_xy()))
        if terminated:
            return t + 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_h5")
    ap.add_argument("--task-seed", type=int, default=47025)
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--goal-offset", type=int, default=25)
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--maze", default="large")
    ap.add_argument("--size", type=int, default=224)
    args = ap.parse_args()

    import gymnasium as gym
    import stable_worldmodel  # noqa: F401

    with h5py.File(args.eval_h5, "r") as h:
        ep_idx, step_idx = h["ep_idx"][:], h["step_idx"][:]
        rows, n_valid = sample_tasks(ep_idx, step_idx, args.num_eval, args.goal_offset, args.task_seed)
        goal_rows = rows + args.goal_offset
        assert np.array_equal(ep_idx[rows], ep_idx[goal_rows]), "a goal row is in another episode"
        qpos, qvel = h["qpos"][:], h["qvel"][:]
        action = h["action"][:]
        start_frames = np.stack([h["pixels"][r] for r in rows])
        goal_frames = np.stack([h["pixels"][r] for r in goal_rows])
    print(f"{args.eval_h5}: {len(ep_idx)} rows, {n_valid} valid starts, {len(rows)} tasks (task seed {args.task_seed})")

    env = gym.make(ENV_ID, maze_type=args.maze, ob_type="pixels", width=args.size, height=args.size)
    env.reset(seed=0)
    u = env.unwrapped
    print(f"env: goal tolerance {u._goal_tol}, terminate_at_goal {u._terminate_at_goal}, "
          f"action space {env.action_space}, wrappers {env}")

    # 1. frames (two GL contexts on one GPU are not bit-identical: single pixels off by 1 of 255)
    worst, differing, total = 0, 0, 0
    for i, (r, g) in enumerate(zip(rows, goal_rows)):
        u.set_state(qpos[r], qvel[r])
        u.set_goal(goal_xy=qpos[g])          # the eval sets the goal before the first frame is used
        d0 = np.abs(u.render().astype(np.int16) - start_frames[i].astype(np.int16))
        u.set_state(qpos[g], qvel[g])
        d1 = np.abs(u.render().astype(np.int16) - goal_frames[i].astype(np.int16))
        worst = max(worst, int(d0.max()), int(d1.max()))
        differing += int((d0 > 0).sum() + (d1 > 0).sum())
        total += d0.size + d1.size
    print(f"frames: env renders against stored frames over {2 * len(rows)} frames: largest difference "
          f"{worst} of 255, {100 * differing / total:.4f} % of the values differ")

    # 2. fixed action sequences
    dist = np.linalg.norm(qpos[goal_rows] - qpos[rows], axis=1)
    print(f"start-to-goal distance: mean {dist.mean():.2f}, min {dist.min():.2f}, max {dist.max():.2f} "
          f"(tolerance {u._goal_tol}); already inside the tolerance at the start: {(dist <= u._goal_tol).sum()}")
    rng = np.random.default_rng(args.task_seed)
    results = {}
    for name in ("replay", "zero", "random", "greedy"):
        steps = []
        for r, g in zip(rows, goal_rows):
            goal = qpos[g].copy()
            if name == "replay":
                def policy(t, xy, r=r):
                    return action[r + t] if t < args.goal_offset else np.zeros(2, dtype=np.float32)
            elif name == "zero":
                def policy(t, xy):
                    return np.zeros(2, dtype=np.float32)
            elif name == "random":
                def policy(t, xy):
                    return rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                def policy(t, xy, goal=goal):
                    d = goal - xy
                    return np.clip(d / 0.2, -1.0, 1.0).astype(np.float32)
            steps.append(rollout(env, qpos[r], qvel[r], goal, policy, args.budget))
        steps = np.array(steps)
        results[name] = float((steps > 0).mean() * 100)
        reached = steps[steps > 0]
        print(f"{name:7s}: success {results[name]:5.1f} %"
              + (f", mean steps to the goal {reached.mean():.1f}" if len(reached) else ""))
    env.close()

    ok = worst <= MAX_PIXEL_DIFF and results["replay"] == 100.0
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
