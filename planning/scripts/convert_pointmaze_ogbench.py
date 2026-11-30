#!/usr/bin/env python3
"""Render the official OGBench point-maze dataset into the HDF5 layout of the LeWM datasets.

Source (state only, no images): pointmaze-<maze>-navigate-v0.npz and ...-v0-val.npz from
https://rail.eecs.berkeley.edu/datasets/ogbench (arrays observations = qpos (x, y), actions,
terminals, qpos, qvel; for the large maze 1,000 + 100 trajectories of 1,001 steps, collected by a
noisy expert that keeps navigating to random goals).

Frames: every row is rendered in stable-worldmodel 0.0.6's swm/OGBPointMaze-v0 (ob_type pixels,
224 px, top-down camera on the whole maze) by restoring (qpos, qvel) and calling the env's own
render(), after one reset through the registered env. That reset applies the wrapper's default
variations (it recompiles the model: dark checker floor instead of OGBench's position gradient),
and it is what swm.World does before a planning eval. The frames of this dataset are therefore the
frames the eval shows for the same state; check_pointmaze_task.py verifies it on the eval file.
Render on the kind of node that runs the evals (MUJOCO_GL=egl on a GPU node).

The official split is kept: <name>_train.h5 from the train file, <name>_eval.h5 from the val file.

Output layout (as tworoom / reacher h5): one row per step, ordered by (episode, step);
  ep_len int32 (E,), ep_offset int64 (E,), ep_idx int32 (N,), step_idx int64 (N,)
  pixels uint8 (N, S, S, 3), Blosc-zstd (level 3, byte shuffle), chunks of 100 frames
  action float32 (N, 2): the action taken AT that row's state (next qpos = qpos + 0.2 * action
      unless a wall is in the way); the action of an episode's last row has no successor
  qpos, qvel float64 (N, 2): what the eval passes to set_state; goal of the eval = qpos 25 rows later
  proprio, observation float32 (N, 2): the (x, y) position
  terminated bool (all False), truncated bool (True on the last row of an episode)

Usage: python convert_pointmaze_ogbench.py <src_dir> <out_dir> [--maze large] [--name pointmaze_large]
           [--workers 8] [--limit-episodes N] [--verify 64] [--force]
"""
import argparse
import hashlib
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

ENV_ID = "swm/OGBPointMaze-v0"
PIXEL_CHUNK = 100
ACTION_SCALE = 0.2  # ogbench.locomaze.point.PointEnv.step: qpos += 0.2 * action
# Two GL contexts on the same GPU do not render bit-identical frames (measured on an A100: single
# pixels off by 1 of 255); anything larger means that a frame does not show the stored state.
MAX_PIXEL_DIFF = 2

_ENV = None
_SIZE = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_env(maze, size):
    """The registered env after one reset: the state swm.World leaves it in before an eval."""
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers swm/*)

    env = gym.make(ENV_ID, maze_type=maze, ob_type="pixels", width=size, height=size)
    env.reset(seed=0)
    return env


def render_state(env, qpos, qvel):
    u = env.unwrapped
    u.set_state(np.asarray(qpos, dtype=np.float64), np.asarray(qvel, dtype=np.float64))
    return u.render()


def _init_worker(maze, size):
    global _ENV, _SIZE
    _ENV, _SIZE = make_env(maze, size), size


def _render_episode(job):
    ep, qpos, qvel = job
    out = np.empty((len(qpos), _SIZE, _SIZE, 3), dtype=np.uint8)
    for t in range(len(qpos)):
        out[t] = render_state(_ENV, qpos[t], qvel[t])
    return ep, out


def _verify_rows(path, rows):
    import h5py
    import hdf5plugin  # noqa: F401

    worst, differing, total = 0, 0, 0
    with h5py.File(path, "r") as h:
        for r in rows:
            diff = np.abs(render_state(_ENV, h["qpos"][r], h["qvel"][r]).astype(np.int16)
                          - h["pixels"][r].astype(np.int16))
            worst = max(worst, int(diff.max()))
            differing += int((diff > 0).sum())
            total += diff.size
    return worst, differing / total


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_source(path, limit_episodes):
    d = np.load(path, allow_pickle=False)
    missing = {"observations", "actions", "terminals", "qpos", "qvel"} - set(d.files)
    if missing:
        raise SystemExit(f"{path}: missing arrays {sorted(missing)}")
    terminals = d["terminals"].astype(bool)
    ends = np.flatnonzero(terminals)
    if len(ends) == 0 or ends[-1] != len(terminals) - 1:
        raise SystemExit(f"{path}: the last row is not the end of a trajectory")
    ep_len = np.diff(np.concatenate([[-1], ends])).astype(np.int32)
    if limit_episodes:
        ep_len = ep_len[:limit_episodes]
    n = int(ep_len.sum())
    src = {k: d[k][:n] for k in ("observations", "actions", "qpos", "qvel")}
    if not np.array_equal(src["observations"], src["qpos"]):
        raise SystemExit(f"{path}: observations differ from qpos (not the point agent?)")
    return src, ep_len


def dynamics_report(src, ep_len):
    """Share of within-episode steps that follow next = qpos + 0.2 * action (free moves)."""
    offs = np.concatenate([[0], np.cumsum(ep_len)])
    inner = np.ones(len(src["qpos"]), dtype=bool)
    inner[offs[1:] - 1] = False
    q = src["qpos"].astype(np.float64)
    a = src["actions"].astype(np.float64)
    idx = np.flatnonzero(inner)
    err = np.abs(q[idx + 1] - (q[idx] + ACTION_SCALE * a[idx])).max(axis=1)
    return float((err < 1e-3).mean()), float(np.median(err)), float(np.abs(a).max())


def convert(src_path, out_path, maze, size, workers, limit_episodes, verify, force):
    import h5py
    import hdf5plugin

    if out_path.exists() and not force:
        raise SystemExit(f"{out_path} exists (use --force)")
    src, ep_len = load_source(src_path, limit_episodes)
    n, n_ep = int(ep_len.sum()), len(ep_len)
    ep_offset = np.concatenate([[0], np.cumsum(ep_len)[:-1]]).astype(np.int64)
    free, med, amax = dynamics_report(src, ep_len)
    log(f"{src_path.name}: {n_ep} episodes, {n} rows; free moves {100 * free:.1f} % of the steps "
        f"(median deviation {med:.2e}), |action| <= {amax:.3f}")
    if free < 0.5:
        raise SystemExit("actions do not line up with the state differences: wrong action convention?")

    tmp = out_path.with_suffix(".h5.partial")
    blosc = dict(hdf5plugin.Blosc(cname="zstd", clevel=3, shuffle=hdf5plugin.Blosc.SHUFFLE))
    t0 = time.time()
    with h5py.File(tmp, "w") as h:
        pix = h.create_dataset("pixels", shape=(n, size, size, 3), dtype=np.uint8,
                               chunks=(PIXEL_CHUNK, size, size, 3), **blosc)
        xy = src["qpos"].astype(np.float32)
        h.create_dataset("action", data=src["actions"].astype(np.float32))
        h.create_dataset("qpos", data=src["qpos"].astype(np.float64))
        h.create_dataset("qvel", data=src["qvel"].astype(np.float64))
        h.create_dataset("proprio", data=xy)
        h.create_dataset("observation", data=xy)
        h.create_dataset("ep_len", data=ep_len)
        h.create_dataset("ep_offset", data=ep_offset)
        h.create_dataset("ep_idx", data=np.repeat(np.arange(n_ep, dtype=np.int32), ep_len))
        h.create_dataset("step_idx", data=np.concatenate([np.arange(L, dtype=np.int64) for L in ep_len]))
        h.create_dataset("terminated", data=np.zeros(n, dtype=bool))
        truncated = np.zeros(n, dtype=bool)
        truncated[ep_offset + ep_len - 1] = True
        h.create_dataset("truncated", data=truncated)
        h.attrs["source_file"] = src_path.name
        h.attrs["source_md5"] = md5sum(src_path)
        h.attrs["env_id"] = ENV_ID
        h.attrs["env_kwargs"] = f"maze_type={maze}, ob_type=pixels, width={size}, height={size}"
        h.attrs["mujoco_gl"] = os.environ.get("MUJOCO_GL", "")

        def job(e):
            return e, src["qpos"][ep_offset[e]:ep_offset[e] + ep_len[e]], src["qvel"][ep_offset[e]:ep_offset[e] + ep_len[e]]

        # The envs (and their GL contexts) live only in the workers, which are spawned, not forked:
        # importing mujoco with MUJOCO_GL=egl already opens an EGL display, and forked workers would
        # share it. Episodes go through the pool in batches, so at most one batch of rendered frames
        # (150 MB per 1,001-step episode) is in memory.
        ctx = mp.get_context("spawn")
        batch = 2 * workers
        buf, written = np.empty((0, size, size, 3), dtype=np.uint8), 0
        with ctx.Pool(workers, initializer=_init_worker, initargs=(maze, size)) as pool:
            for first in range(0, n_ep, batch):
                eps = range(first, min(first + batch, n_ep))
                rendered = pool.map(_render_episode, [job(e) for e in eps], chunksize=1)
                buf = np.concatenate([buf] + [frames for _, frames in rendered])
                last = eps[-1] == n_ep - 1
                take = len(buf) if last else (len(buf) // PIXEL_CHUNK) * PIXEL_CHUNK
                pix[written:written + take] = buf[:take]
                written += take
                buf = buf[take:]
                done = int(ep_offset[eps[-1]] + ep_len[eps[-1]])
                log(f"  episode {eps[-1] + 1}/{n_ep}: {done} frames rendered, {done / (time.time() - t0):.0f} frames/s")
        if written != n:
            raise SystemExit(f"wrote {written} of {n} frames")

    # Re-render a sample of the stored rows in a fresh env of another process and compare.
    if verify:
        rows = np.sort(np.random.default_rng(0).choice(n, size=min(verify, n), replace=False))
        with ctx.Pool(1, initializer=_init_worker, initargs=(maze, size)) as pool:
            worst, share = pool.apply(_verify_rows, (str(tmp), rows))
        log(f"  re-rendered {len(rows)} stored rows: largest pixel difference {worst} of 255, "
            f"{100 * share:.4f} % of the values differ")
        if worst > MAX_PIXEL_DIFF:
            raise SystemExit(f"stored frames differ from a fresh render by more than {MAX_PIXEL_DIFF}")
    tmp.replace(out_path)
    log(f"wrote {out_path} ({out_path.stat().st_size / 2**30:.2f} GiB) in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir", type=Path, help="directory with the two official npz files")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--maze", default="large", choices=["arena", "medium", "large", "giant", "teleport"])
    ap.add_argument("--name", default=None, help="output prefix (default pointmaze_<maze>)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-episodes", type=int, default=0, help="only the first N episodes of each file (tests)")
    ap.add_argument("--verify", type=int, default=64, help="rows to re-render and compare after writing")
    ap.add_argument("--only", choices=["train", "eval"], default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    name = args.name or f"pointmaze_{args.maze}"
    stem = f"pointmaze-{args.maze}-navigate-v0"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset)')}, {args.workers} workers, {args.size} px")
    for split, fname in (("eval", f"{stem}-val.npz"), ("train", f"{stem}.npz")):
        if args.only and args.only != split:
            continue
        src = args.src_dir / fname
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        convert(src, args.out_dir / f"{name}_{split}.h5", args.maze, args.size, args.workers,
                args.limit_episodes, args.verify, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
