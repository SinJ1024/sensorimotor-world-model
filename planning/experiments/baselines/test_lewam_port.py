#!/usr/bin/env python3
"""CPU checks of the LeWAM port (planning/lewam.py) against what its docstring claims. Run in the training
env from the planning directory, with a training config and the folder of its h5 files:

  python experiments/baselines/test_lewam_port.py experiments/baselines/configs/tworoom_lewam_nosigreg_seed0.yaml <data dir>

Checks
  1. model size = that of the released checkpoints (15,962,402 parameters for 2-D actions; the paper's
     "about 16.9 M" does not match its own release, see the comment below)
  2. LeWAMHDF5Dataset against direct reads of the h5 file: history frames and padding at the episode start,
     next frame, goal frame and horizon, the action chunk and its mask at the episode end, normalisation
  3. the training step: finite losses, a gradient for every parameter, no SIGReg term at w_reg = 0; the same
     step under bfloat16 autocast (the precision of the runs) agrees with float32
  4. the dynamics used for planning are the trained ones: the next latent of the training forward pass
     equals predict_states on the same history and actions (it must not depend on goal, horizon or noise)
  5. get_cost on a fake planning call: shapes, padding detection from repeated frames, agreement with a
     hand-written rollout, and independence of each candidate from the others
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lewam import LeWAMHDF5Dataset, build_lewam, lewam_dataset_kwargs, lewam_forward_step  # noqa: E402
from utils import get_column_normalizer  # noqa: E402

cfg = OmegaConf.load(sys.argv[1])
data_dir = sys.argv[2]
OmegaConf.set_struct(cfg, False)
cfg.data.dataset.cache_dir = data_dir
torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'ok  ' if cond else 'FAIL'} {name}{(' | ' + str(detail)) if detail != '' else ''}", flush=True)


# ---------------------------------------------------------------- 1. model
model = build_lewam(cfg)
net = model.net
n = sum(p.numel() for p in model.parameters())
groups = {}
for name, p in net.named_parameters():
    groups[net.param_group_of(name)] = groups.get(net.param_group_of(name), 0) + p.numel()
print(f"parameters {n:,} (encoder {groups['encoder']:,}, policy {groups['policy']:,}, dynamics {groups['dynamics']:,}); "
      f"tokens {net.n_tokens}: {{k: len(v) for k, v in net.token_indices.items()}} = "
      f"{ {k: len(v) for k, v in net.token_indices.items()} }")
# The released Push-T checkpoint (huggingface.co/LeWAM/lewam-pusht, lewam_best.pt, 63,906,043 bytes of float32
# for 2-D actions, with the config this port uses) holds 15,962,402 parameters; Cube's (5-D actions) is 4,608
# bytes larger = 3 x 385 more parameters (action_proj and action_out). The paper's "approximately 16.9 M" is
# this model with a flow state head (+4 x 222,336 for the state AdaLN), which the release does not use.
want_n = 15_962_402 + (net.action_raw_dim - 2) * 385
check("parameter count = the released checkpoint's", n == want_n, f"{n:,} vs {want_n:,}")
check("no SIGReg projection at w_reg = 0", not hasattr(net, "sigreg_proj") or float(cfg.lewam.w_reg) > 0)

# ---------------------------------------------------------------- 2. dataset
kw = OmegaConf.to_container(cfg.data.dataset, resolve=True)
ds = LeWAMHDF5Dataset(**kw, transform=None, **lewam_dataset_kwargs(cfg))
norm = get_column_normalizer(ds, "action", "action")
ds.transform = norm
fs, A = ds.frameskip, ds.get_dim("action")
lengths, offsets = np.asarray(ds.lengths), np.asarray(ds.offsets)
check("decision points = sum over episodes of (length - frameskip)", len(ds) == int(np.maximum(lengths - fs, 0).sum()),
      f"{len(ds):,} samples, {len(lengths):,} episodes, lengths {lengths.min()}..{lengths.max()}")
ds._open()
h5 = ds.h5_file                              # (a second handle would need the same SWMR flag)
act = np.asarray(h5["action"][: offsets[1] + lengths[1]])
# mean and std exactly as utils.get_column_normalizer computes them (torch, float32, rows without NaN)
col = torch.from_numpy(np.asarray(ds.get_col_data("action")))
col = col[~torch.isnan(col).any(dim=1)]
mean, std = col.mean(0).numpy(), col.std(0).numpy()
L0 = int(lengths[0])
first_of_ep1 = L0 - fs                      # index of (episode 1, t = 0)


def frame(ep, t):
    return torch.from_numpy(h5["pixels"][int(offsets[ep]) + t]).permute(2, 0, 1)


for label, idx, ep, t in [("episode start", 0, 0, 0), ("t = 3", 3, 0, 3), ("mid episode", 40, 0, 40),
                          ("last decision point", L0 - fs - 1, 0, L0 - fs - 1), ("next episode start", first_of_ep1, 1, 0)]:
    s = ds[idx]
    to_term = int(lengths[ep]) - 1 - t
    hist_rows = [max(t - 5, 0) if t - 5 >= 0 else t, t]
    pad = [t - 5 < 0, False]
    h = round(float(s["h_norm"]) * ds.h_max)
    goal_row = t + min(h * fs, to_term)
    n_valid = min(10, to_term)
    want = np.zeros((10, A), np.float32)
    o = int(offsets[ep]) + t
    want[:n_valid] = (act[o:o + n_valid] - mean) / std
    conds = [
        s["pixels"].shape == (4, 3, 224, 224) and s["pixels"].dtype == torch.uint8,
        torch.equal(s["pixels"][0], frame(ep, hist_rows[0])) and torch.equal(s["pixels"][1], frame(ep, t)),
        s["history_pad"].tolist() == pad,
        torch.equal(s["pixels"][2], frame(ep, t + min(fs, to_term))) and s["state_valid"].tolist() == [1.0],
        1 <= h <= min(ds.h_max, max(1, to_term // fs)) and torch.equal(s["pixels"][3], frame(ep, goal_row)),
        s["action"].shape == (2, fs * A) and np.allclose(s["action"].reshape(10, A).numpy(), want, atol=1e-5),
        s["action_valid"].tolist() == [1.0] * n_valid + [0.0] * (10 - n_valid),
    ]
    check(f"sample '{label}' (episode {ep}, t {t}, {to_term} frames to the end, h {h})", all(conds), conds)
hs = [round(float(ds[40]["h_norm"]) * ds.h_max) for _ in range(200)]
h_cap = min(ds.h_max, max(1, (L0 - 1 - 40) // fs))
check("goal horizon h is drawn from 1..min(H_max, frames left // frameskip)", set(hs) == set(range(1, h_cap + 1)), sorted(set(hs)))
hs_end = {round(float(ds[L0 - fs - 1]["h_norm"]) * ds.h_max) for _ in range(20)}
check("h is capped at the episode end", hs_end == {1}, hs_end)

# ---------------------------------------------------------------- 3. training step
batch = torch.utils.data.default_collate([ds[i] for i in (0, 3, 40, 77, L0 - fs - 1, first_of_ep1 + 11)])
logged = {}
fake = SimpleNamespace(model=model, log_dict=lambda d, **k: logged.update(d))
w_reg = float(cfg.lewam.w_reg)
if w_reg > 0:                               # the full model: train.py gives the module a SIGReg with these kwargs
    from module import SIGReg

    fake.sigreg = SIGReg(**cfg.loss.sigreg.kwargs)
model.train()
out = lewam_forward_step(fake, dict(batch), "fit", cfg)
check("fit losses are finite", all(torch.isfinite(out[k]) for k in ("loss", "flow_loss", "pred_loss")),
      {k: round(float(v), 4) for k, v in logged.items()})
want_loss = cfg.lewam.w_act * out["flow_loss"] + cfg.lewam.w_dyn * out["pred_loss"]
if w_reg > 0:
    want_loss = want_loss + w_reg * out["sigreg_loss"]
check("loss = w_act * flow + w_dyn * pred, plus w_reg * SIGReg exactly when w_reg > 0",
      ("sigreg_loss" in out) == (w_reg > 0) and torch.allclose(out["loss"], want_loss),
      f"w_reg {w_reg}" + (f", SIGReg {float(out['sigreg_loss']):.3f}" if w_reg > 0 else ""))
out["loss"].backward()
no_grad = [name for name, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
# next_state_proj embeds the noisy state of the flow state head; with the MSE state head the release
# builds it too and never uses it
unused = ["net.next_state_proj.weight", "net.next_state_proj.bias"] if net.state_head == "mse" else []
check("every parameter has a finite gradient (except the release's unused next_state_proj)", no_grad == unused, no_grad[:5])
enc_grad = sum(float(p.grad.abs().sum()) for name, p in net.named_parameters() if name.startswith("encoder."))
check("the encoder gets gradient (end to end, no detached target)", enc_grad > 0, f"{enc_grad:.3e}")
model.eval()
val = lewam_forward_step(fake, dict(batch), "validate", cfg)
check("validation step returns (z_t, z_t+5) for the diagnostics", val["emb"].shape == (6, 2, net.z_dim), tuple(val["emb"].shape))

# The runs train under bfloat16 autocast (trainer.precision bf16): same step, same random draws, both ways.
model.train()
model.zero_grad()
steps = {}
for name, ctx in (("fp32", torch.autocast("cpu", enabled=False)), ("bf16", torch.autocast("cpu", dtype=torch.bfloat16))):
    torch.manual_seed(123)
    with ctx:
        steps[name] = lewam_forward_step(fake, dict(batch), "fit", cfg)
steps["bf16"]["loss"].backward()
bad = [n_ for n_, p_ in model.named_parameters() if n_ not in unused and (p_.grad is None or not torch.isfinite(p_.grad).all())]
loss_keys = ("flow_loss", "pred_loss") + (("sigreg_loss",) if w_reg > 0 else ())
rel_loss = {k: abs(float(steps["bf16"][k]) - float(steps["fp32"][k])) / abs(float(steps["fp32"][k])) for k in loss_keys}
check("the training step runs under bfloat16 autocast, with finite gradients", not bad, bad[:5])
check("bfloat16 losses within 5 % of float32 for the same draws (SIGReg: 20 %)",
      all(v < (0.20 if k == "sigreg_loss" else 0.05) for k, v in rel_loss.items()), {k: f"{v:.1e}" for k, v in rel_loss.items()})
model.eval()
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    val16 = lewam_forward_step(fake, dict(batch), "validate", cfg)
check("the validation step runs under bfloat16 autocast", bool(torch.isfinite(val16["loss"])), round(float(val16["loss"]), 4))
model.zero_grad()

# ---------------------------------------------------------------- 4. planning uses the trained dynamics
# A fresh model has zero position embeddings and zero AdaLN layers, so its output barely depends on the order
# of tokens or on the conditioning. Checks 4 and 5 therefore run with random weights in the MoT.
with torch.no_grad():
    gen = torch.Generator().manual_seed(1)
    for name, p in net.named_parameters():
        if not name.startswith("encoder."):
            p.copy_(torch.randn(p.shape, generator=gen) * 0.1)


def close(x, y):
    return torch.allclose(x, y, rtol=1e-4, atol=1e-5)


def rel(x, y):
    return float((x - y).abs().max() / y.abs().max().clamp_min(1e-12))


with torch.no_grad():
    z = model.encode_frames(batch["pixels"])
    z_hist, pad = z[:, :2], batch["history_pad"]
    a = batch["action"].reshape(6, 10, A)
    pred, act = [], []
    for trial in range(2):                  # two different goals / horizons / action noises / flow times
        g = torch.randn(6, net.z_dim)
        ap, sp = net.forward_mot(z_hist, pad, a[:, :fs], torch.randn(6, 10, A), None, torch.rand(6), None, g, torch.rand(6))
        pred.append(sp)
        act.append(ap)
    ps = net.predict_states(z_hist, pad, a)
    ps_other_actions = net.predict_states(z_hist, pad, a.flip(1))
    ps_no_pad = net.predict_states(z_hist, torch.zeros_like(pad), a)
check("training-pass next latent is independent of goal, horizon, flow time and action noise", close(pred[0], pred[1]),
      f"rel. diff {rel(pred[0], pred[1]):.1e} (the policy output differs by {rel(act[0], act[1]):.1e})")
check("predict_states (planning) = the training-pass next latent", close(pred[0], ps), f"rel. diff {rel(ps, pred[0]):.1e}")
check("the next latent depends on the actions and on the history padding",
      rel(ps_other_actions, ps) > 1e-2 and rel(ps_no_pad[pad[:, 0]], ps[pad[:, 0]]) > 1e-2,
      f"rel. diff {rel(ps_other_actions, ps):.1e}, {rel(ps_no_pad[pad[:, 0]], ps[pad[:, 0]]):.1e}")

# ---------------------------------------------------------------- 5. get_cost
B, S, T = 2, 4, 5
f0, f1, f2 = frame(0, 0), frame(0, 20), frame(0, 25)
stack0 = torch.stack([f0] * 6)                                  # env 0: just reset, six copies of one frame
stack1 = torch.stack([f1] + [frame(0, 20 + k) for k in range(1, 5)] + [f2])   # env 1: frames 20..25
pixels = torch.stack([stack0, stack1]).unsqueeze(1).expand(B, S, 6, 3, 224, 224).clone()
goal = torch.stack([frame(0, 25), frame(0, min(50, L0 - 1))]).unsqueeze(1).unsqueeze(1).expand(B, S, 1, 3, 224, 224).clone()
cand = torch.randn(B, S, T, fs * A)


def by_hand(b, hist_frames, pad_b, c):
    """Cost of env b's candidates c (S, T, fs * A) from the given two history frames and padding flags."""
    hist = model.encode_frames(torch.stack(hist_frames)).unsqueeze(0).expand(S, 2, -1)
    padm = torch.tensor(pad_b).unsqueeze(0).expand(S, 2)
    zg = model.encode_frames(goal[b, 0, -1].unsqueeze(0))
    for t in range(T):
        nxt = net.predict_states(hist, padm, c[:, t].reshape(S, fs, A))[:, :1]
        hist = torch.cat([hist[:, 1:], nxt], 1)
        padm = torch.cat([padm[:, 1:], torch.zeros(S, 1, dtype=torch.bool)], 1)
    return ((nxt[:, 0] - zg) ** 2).mean(-1)


with torch.no_grad():
    cost = model.get_cost({"pixels": pixels.clone(), "goal": goal.clone()}, cand)
    check("cost shape (envs, samples), finite", cost.shape == (B, S) and bool(torch.isfinite(cost).all()),
          [[round(v, 4) for v in row] for row in cost.tolist()])
    ref = torch.stack([by_hand(0, (f0, f0), [True, False], cand[0]), by_hand(1, (f1, f2), [False, False], cand[1])])
    check("get_cost = hand-written rollout: history frames 5 steps apart, repeated frame masked as padding",
          close(cost, ref), f"rel. diff {rel(cost, ref):.1e}")
    variants = {
        "no padding mask at the reset": torch.stack([by_hand(0, (f0, f0), [False, False], cand[0]), ref[1]]),
        "adjacent history frames (24, 25) instead of (20, 25)": torch.stack([ref[0], by_hand(1, (frame(0, 24), f2), [False, False], cand[1])]),
        "action blocks in reverse order": torch.stack([by_hand(0, (f0, f0), [True, False], cand[0].flip(1)),
                                                        by_hand(1, (f1, f2), [False, False], cand[1].flip(1))]),
        "actions inside a block in reverse order": torch.stack([
            by_hand(0, (f0, f0), [True, False], cand[0].reshape(S, T, fs, A).flip(2).reshape(S, T, fs * A)),
            by_hand(1, (f1, f2), [False, False], cand[1].reshape(S, T, fs, A).flip(2).reshape(S, T, fs * A))]),
    }
    sens = {k: rel(v, ref) for k, v in variants.items()}
    check("each wrong reading of the inputs would change the cost at least 100 times more than the agreement above",
          min(sens.values()) > 100 * max(rel(cost, ref), 1e-7), {k: f"{v:.1e}" for k, v in sens.items()})
    cand2 = cand.clone()
    cand2[:, 1:] = torch.randn(B, S - 1, T, fs * A)
    cost2 = model.get_cost({"pixels": pixels.clone(), "goal": goal.clone()}, cand2)
    check("a candidate's cost does not depend on the other candidates", close(cost[:, 0], cost2[:, 0]),
          f"rel. diff {rel(cost2[:, 0], cost[:, 0]):.1e}; the changed candidates differ by {rel(cost2[:, 1:], cost[:, 1:]):.1e}")

print("RESULT", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
