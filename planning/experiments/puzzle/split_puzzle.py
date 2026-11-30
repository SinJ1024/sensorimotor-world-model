#!/usr/bin/env python3
"""Split LeWAM's puzzle_expert.h5 90 / 10 by episode into puzzle_expert_{train,eval}.h5.

Same rule and writer as every other dataset of the project (scripts/make_episode_splits.py: numpy
default_rng(3072) permutation of the episodes, the first 90 % train; all columns copied, ep_len /
ep_offset / ep_idx rewritten; pixels in 100-frame chunks, Blosc zstd level 3 as the Cube files).
The eval file is written first, so that the task check can start while the train file is written.
Afterwards both files are checked against the source.

Usage: python split_puzzle.py <source h5> <out dir> [--splits-script <make_episode_splits.py>]
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--splits-script", type=Path,
                    default=Path(__file__).resolve().parents[2] / "scripts" / "make_episode_splits.py")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("make_episode_splits", args.splits_script)
    mes = importlib.util.module_from_spec(spec)
    sys.modules["make_episode_splits"] = mes
    spec.loader.exec_module(mes)

    with h5py.File(args.source, "r") as f:
        ep_len = f["ep_len"][:]
        total = int(ep_len.sum())
        ep_col = mes.detect_ep_id_column(f, total)
    train_eps, eval_eps = mes.split_episode_indices(len(ep_len))
    print(f"{args.source.name}: {len(ep_len)} episodes, {total} rows; train {len(train_eps)}, eval {len(eval_eps)} "
          f"episodes (seed {mes.SEED}, train fraction {mes.TRAIN_FRAC}); episode column {ep_col}", flush=True)
    assert len(np.intersect1d(train_eps, eval_eps)) == 0 and len(train_eps) + len(eval_eps) == len(ep_len)

    outs = (("eval", eval_eps, args.out_dir / "puzzle_expert_eval.h5"),
            ("train", train_eps, args.out_dir / "puzzle_expert_train.h5"))
    for name, eps, out in outs:
        if out.exists():
            print(f"  exists  {out}", flush=True)
            continue
        t0 = time.time()
        print(f"  writing {out}", flush=True)
        mes.write_split(args.source, out, eps, ep_col)
        print(f"  wrote   {out}: {out.stat().st_size / 2**30:.2f} GiB in {time.time() - t0:.0f} s", flush=True)

    # check against the source: structure, every small column in full, pixels on sampled rows
    rng = np.random.default_rng(0)
    with h5py.File(args.source, "r") as src:
        off = src["ep_offset"][:]
        cols = [k for k in src if k not in ("ep_len", "ep_offset")]
        for name, eps, out in outs:
            with h5py.File(out, "r") as dst:
                n = int(ep_len[eps].sum())
                assert sorted(dst.keys()) == sorted(src.keys()), "columns differ"
                assert np.array_equal(dst["ep_len"][:], ep_len[eps])
                assert np.array_equal(dst["ep_offset"][:], np.concatenate([[0], np.cumsum(ep_len[eps])[:-1]]))
                assert np.array_equal(dst[ep_col][:], np.repeat(np.arange(len(eps)), ep_len[eps]))
                src_rows = np.concatenate([np.arange(off[e], off[e] + ep_len[e]) for e in eps])
                assert len(src_rows) == n
                for k in cols:
                    assert dst[k].shape == (n,) + src[k].shape[1:] and dst[k].dtype == src[k].dtype, k
                    if k in ("pixels", ep_col):
                        continue
                    a, b = dst[k][:], src[k][:][src_rows]
                    assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{name}: column {k} differs"
                picks = np.sort(rng.choice(n, size=300, replace=False))
                for i in picks:
                    assert np.array_equal(dst["pixels"][int(i)], src["pixels"][int(src_rows[i])]), f"{name}: frame {i} differs"
                p = dst["pixels"]
                print(f"  checked {out.name}: {len(eps)} episodes, {n} rows, {len(cols)} columns equal to the source "
                      f"(pixels on 300 sampled rows); pixels chunks {p.chunks}, stored {p.id.get_storage_size() / 2**30:.2f} GiB", flush=True)
    print("SPLIT DONE", flush=True)


if __name__ == "__main__":
    main()
