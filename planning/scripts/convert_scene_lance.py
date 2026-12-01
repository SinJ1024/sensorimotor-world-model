#!/usr/bin/env python3
"""Convert stable-worldmodel's OGBench Scene dataset (Hugging Face galilai-group/ogb_scene_single,
Lance format, collected by scripts/data/collect_scene.py: 10k expert episodes, 224 px) into the
HDF5 layout of the LeWM datasets that stable-worldmodel 0.0.6 reads, then split it by episode.

Output layout (as cube_single_expert.h5): one row per frame, ordered by (episode, step);
`ep_len` / `ep_offset` per episode; `ep_idx` (int32, 0..E-1) and `step_idx` (int64) per row;
`pixels` uint8 (N, 224, 224, 3) in Blosc-zstd (level 3, byte shuffle) chunks of 100 frames;
the Lance episode index of each row in `source_episode_idx`. The Lance writer stored every other
column as a list of float32; each is written back with the native type of the env field, the way
stable-worldmodel 0.0.6's h5 datasets store it (see COLUMN TYPES below), strings as variable-length
ASCII.
The split is the one of make_episode_splits.py (seed 3072, 90 / 10 by episode):
  <out>/<name>.h5 -> <out>/<name>_train.h5, <out>/<name>_eval.h5

Usage: python convert_scene_lance.py <lance_dataset_dir> <out_dir> [--name scene_single_expert]
                                     [--workers 16] [--no-split]
"""
import argparse
import io
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import hdf5plugin
import lance
import numpy as np
import pyarrow as pa
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_episode_splits import split_episode_indices, write_split  # noqa: E402

REWRITTEN = {"episode_idx", "ep_idx", "step_idx"}
PIXEL_CHUNK = 100
BLOSC = dict(hdf5plugin.Blosc(cname="zstd", clevel=3, shuffle=hdf5plugin.Blosc.SHUFFLE))

# COLUMN TYPES. Native types of the fields of swm/OGBScene-v0 (stable-worldmodel 0.0.6, read from one
# env step in data-collection mode), stored as 0.0.6's h5 datasets store them (cube_single_expert.h5
# has the same types for the fields both envs share): int scalars -> (N,) int64, int vectors ->
# (N, d) int64, bools -> (N,) bool, float scalars -> (N,) float64, every other float field ->
# (N, d) float64, also for d = 1; the action stays float32. The eval depends on it: the env indexes
# np.eye with the button states that set_state receives, so they must be integers. (`id`, a random
# id per episode that no code reads, went through float32 in Lance: 9,999 distinct values for 10,000
# episodes, all below 2**63.)
INT_SCALAR = {"id", "privileged_button_0_state", "privileged_button_1_state", "privileged_target_block",
              "privileged_target_button", "privileged_target_button_state"}
INT_VECTOR = {"button_states", "prev_button_states"}
BOOL_SCALAR = {"success", "terminated", "truncated"}
# Exception: the drawer and window positions are fields of shape (1,), but the eval passes their goal
# values to set_target_drawer_pos / set_target_window_pos, where the env keeps a float; a (1,) array
# would make the env's success flag an array. They are stored as (N,) scalars.
FLOAT_SCALAR = {"reward", "render_time", "privileged_drawer_pos", "privileged_window_pos"}
FLOAT32 = {"action"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def column_to_numpy(arr: pa.ChunkedArray, name: str):
    """A Lance / Arrow column as a numpy array with one row per frame, in the column's native type."""
    arr = arr.combine_chunks()
    t = arr.type
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return np.array([s.encode("ascii") for s in arr.to_pylist()], dtype=object)
    if not (pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t)):
        raise ValueError(f"{name}: unexpected type {t}")
    lengths = np.unique(arr.value_lengths().to_numpy(zero_copy_only=False))
    if len(lengths) != 1:
        raise ValueError(f"{name}: rows of different lengths {lengths[:5]}")
    d = int(lengths[0])
    x = arr.flatten().to_numpy(zero_copy_only=False).reshape(len(arr), d)
    if name in FLOAT32:
        return x.astype(np.float32)
    if name in INT_SCALAR | INT_VECTOR | BOOL_SCALAR:
        if not np.all(np.isfinite(x)) or not np.all(x == np.round(x)):
            raise ValueError(f"{name}: non-integral values")
        if name in BOOL_SCALAR and not np.isin(x, (0, 1)).all():
            raise ValueError(f"{name}: values other than 0 / 1")
        x = x.astype(bool if name in BOOL_SCALAR else np.int64)
    else:
        x = x.astype(np.float64)
    if name in INT_SCALAR | BOOL_SCALAR | FLOAT_SCALAR:
        if d != 1:
            raise ValueError(f"{name}: expected a scalar per row, got {d} values")
        return x[:, 0]
    return x


def decode(blobs):
    """Encoded images (bytes, or dicts with 'bytes') -> uint8 (B, H, W, 3)."""
    out = []
    for b in blobs:
        if isinstance(b, dict):
            b = b["bytes"]
        out.append(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")))
    return np.stack(out)


def convert(lance_dir: Path, out_path: Path, workers: int):
    ds = lance.dataset(str(lance_dir))
    n = ds.count_rows()
    schema = ds.schema
    log(f"{lance_dir}: {n} rows, columns {schema.names}")
    idx = ds.to_table(columns=["episode_idx", "step_idx"])
    ep = idx.column("episode_idx").to_numpy()
    st = idx.column("step_idx").to_numpy()
    order = np.lexsort((st, ep))
    in_order = bool(np.array_equal(order, np.arange(n)))
    eps, first, counts = np.unique(ep[order], return_index=True, return_counts=True)
    steps_expected = np.concatenate([np.arange(c) for c in counts])
    if not np.array_equal(st[order], steps_expected):
        raise ValueError("step_idx is not 0..L-1 within every episode")
    ep_len = counts.astype(np.int32)
    ep_offset = np.concatenate([[0], np.cumsum(ep_len[:-1])]).astype(np.int64)
    log(f"{len(eps)} episodes, lengths {ep_len.min()}..{ep_len.max()}, rows already ordered: {in_order}")

    tmp = out_path.with_name(out_path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("ep_len", data=ep_len)
        f.create_dataset("ep_offset", data=ep_offset)
        # per row, like every column the datasets load (a per-episode array would be sliced by row)
        f.create_dataset("source_episode_idx", data=np.repeat(eps.astype(np.int64), ep_len))
        f.create_dataset("ep_idx", data=np.repeat(np.arange(len(eps), dtype=np.int32), ep_len))
        f.create_dataset("step_idx", data=steps_expected.astype(np.int64))
        for name in schema.names:
            if name in REWRITTEN or name == "pixels":
                continue
            col = column_to_numpy(ds.to_table(columns=[name]).column(name), name)[order]
            if col.dtype == object:
                f.create_dataset(name, data=col, dtype=h5py.string_dtype(encoding="ascii"))
            else:
                f.create_dataset(name, data=col)
            log(f"  {name}: {col.shape} {col.dtype}")

        pix = f.create_dataset("pixels", shape=(n, 224, 224, 3), dtype=np.uint8,
                               chunks=(PIXEL_CHUNK, 224, 224, 3), **BLOSC)
        block = 20 * PIXEL_CHUNK
        t0 = time.time()
        # spawn, not fork: lance runs its own threads and is not fork-safe (the workers only decode images)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            for s in range(0, n, block):
                rows = order[s:s + block]
                if in_order:
                    blobs = ds.to_table(columns=["pixels"], offset=s, limit=len(rows)).column("pixels").to_pylist()
                else:
                    blobs = ds.take(rows, columns=["pixels"]).column("pixels").to_pylist()
                parts = [blobs[i:i + PIXEL_CHUNK] for i in range(0, len(blobs), PIXEL_CHUNK)]
                frames = np.concatenate(list(pool.map(decode, parts)))
                if frames.shape[1:] != (224, 224, 3):
                    raise ValueError(f"unexpected frame shape {frames.shape}")
                pix[s:s + len(frames)] = frames
                if (s // block) % 50 == 0:
                    rate = (s + len(frames)) / max(1e-6, time.time() - t0)
                    log(f"  pixels {s + len(frames)}/{n} ({rate:.0f} frames/s)")
    tmp.rename(out_path)
    log(f"wrote {out_path} ({out_path.stat().st_size / 2**30:.1f} GiB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lance_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--name", default="scene_single_expert")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-split", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    full = args.out_dir / f"{args.name}.h5"
    if not full.exists():
        convert(args.lance_dir, full, args.workers)
    else:
        log(f"{full} exists, not converted again")
    if args.no_split:
        return
    with h5py.File(full, "r") as f:
        num_episodes = len(f["ep_len"])
    train_eps, eval_eps = split_episode_indices(num_episodes)
    log(f"split {num_episodes} episodes: train {len(train_eps)}, eval {len(eval_eps)} (seed 3072)")
    for suffix, eps in (("train", train_eps), ("eval", eval_eps)):
        out = args.out_dir / f"{args.name}_{suffix}.h5"
        if out.exists():
            log(f"{out} exists, skipped")
            continue
        write_split(full, out, eps, "ep_idx")
        log(f"wrote {out} ({out.stat().st_size / 2**30:.1f} GiB)")


if __name__ == "__main__":
    main()
