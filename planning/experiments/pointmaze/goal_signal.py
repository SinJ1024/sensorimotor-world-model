#!/usr/bin/env python3
"""Read-only, no model: how much does a hindsight goal tell about the next action on PointMaze-Large?

For clip starts t (frameskip 5): the action block the policy head predicts (rows t+5 .. t+9, the block
after frame t+5, averaged) against the direction from the position at t+5 to
  (a) the last frame of the episode (goal_source: final),
  (b) the frame G blocks after t+5 (a fixed goal offset),
and against the previous displacement p[t+5] - p[t] (what the head sees without a goal).
Reports the mean cosine and the R^2 of two linear fits (action ~ unit direction, action ~ displacement).
True positions (`proprio`) only and linear fits: it measures the information in the positions, not what a
trained head reaches from the latents. Walls are ignored.
200 clip starts per episode, drawn from the frames that still have a goal 50 blocks ahead.

Usage: python goal_signal.py /scratch/$USER/smwm-data/pointmaze_large_train.h5      (about 15 s)
"""
import sys, numpy as np, h5py
f = h5py.File(sys.argv[1], "r")
print("keys:", {k: f[k].shape for k in f.keys() if hasattr(f[k], "shape") and k != "pixels"})
pos = f["proprio"][:].astype(np.float64); act = f["action"][:].astype(np.float64)
ep_len = f["ep_len"][:]; ep_off = f["ep_offset"][:]
print("episodes", len(ep_len), "len", ep_len.min(), ep_len.max(), "| pos range", pos.min(0), pos.max(0), "| action range", act.min(0), act.max(0))
fs = 5
rng = np.random.default_rng(0)
A, PREV, FINAL, OFF = [], [], [], {g: [] for g in (1, 2, 3, 5, 10, 20, 50)}
DIST_FINAL = []
for off, n in zip(ep_off, ep_len):
    p, a = pos[off:off + n], act[off:off + n]
    last = p[n - 1]
    for t in rng.choice(np.arange(0, n - 2 * fs - 50 * fs), size=200, replace=False):
        cur = p[t + fs]
        A.append(a[t + fs:t + 2 * fs].mean(0))          # mean of the block the head predicts
        PREV.append(cur - p[t])                          # what (z_t, z_t+1) can show
        FINAL.append(last - cur)
        DIST_FINAL.append((n - 1 - (t + fs)) / fs)
        for g in OFF:
            OFF[g].append(p[t + fs + g * fs] - cur)
A = np.array(A); DIST_FINAL = np.array(DIST_FINAL)
def report(name, D):
    D = np.array(D); nrm = np.linalg.norm(D, axis=1); an = np.linalg.norm(A, axis=1)
    ok = (nrm > 1e-6) & (an > 1e-6)
    cos = (D[ok] * A[ok]).sum(1) / (nrm[ok] * an[ok])
    U = D[ok] / nrm[ok, None]
    X = np.c_[U, np.ones(len(U))]
    r2u = 1 - ((A[ok] - X @ np.linalg.lstsq(X, A[ok], rcond=None)[0]) ** 2).sum() / ((A[ok] - A[ok].mean(0)) ** 2).sum()
    X = np.c_[D[ok], np.ones(ok.sum())]
    r2d = 1 - ((A[ok] - X @ np.linalg.lstsq(X, A[ok], rcond=None)[0]) ** 2).sum() / ((A[ok] - A[ok].mean(0)) ** 2).sum()
    print(f"{name:34s} mean cos {cos.mean():+.3f} | R2(action ~ unit direction) {r2u:.3f} | R2(action ~ displacement) {r2d:.3f} | mean |d| {nrm.mean():.2f} | n {ok.sum()}")
print("samples", len(A), "| mean distance to the final frame (blocks):", DIST_FINAL.mean().round(1))
report("previous displacement (naive)", PREV)
report("goal = last frame of the episode", FINAL)
for g in OFF:
    report(f"goal = {g} blocks ahead ({g * fs} steps)", OFF[g])
# both together: does the final goal add anything on top of the previous displacement?
def r2(X):
    X = np.c_[X, np.ones(len(X))]
    return 1 - ((A - X @ np.linalg.lstsq(X, A, rcond=None)[0]) ** 2).sum() / ((A - A.mean(0)) ** 2).sum()
P = np.array(PREV)
print(f"R2 linear: prev {r2(P):.3f} | prev + final-goal displacement {r2(np.c_[P, np.array(FINAL)]):.3f} | prev + 5-block goal displacement {r2(np.c_[P, np.array(OFF[5])]):.3f} | prev + 1-block {r2(np.c_[P, np.array(OFF[1])]):.3f}")
