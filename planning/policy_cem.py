"""Policy-guided CEM: warm-start the planner with actions proposed by the policy head.

Runs trained with the policy regularizer carry a head pi that predicts the next
action block from a window of latents (optionally + past actions and a goal
latent). At every replanning step this solver rolls pi out *inside the world
model* from the current observation,

    a_t = pi(z_{t-1}, z_t [, a_{t-1}] [, z_goal]),   z_{t+1} = f(z_t, a_t),

for the planning horizon, and uses the resulting action sequence

  * mode="mean":   as the initial CEM mean (instead of zeros / the shifted
                   previous plan); CEM then refines it as usual;
  * mode="inject": keeps CEM's own initialisation and adds the proposal as an
                   extra candidate in every iteration, so it enters the elites
                   only when the world model scores it well;
  * mode="policy": directly, without any CEM iterations (policy-only baseline).

Optional, not the paper protocol: the proposal can also enter *every* CEM
iteration (warmstart.policy_samples, warmstart.policy_anchor in the eval config):

  * policy_samples=K: candidates 1..K of every iteration come from the policy:
                   candidate 1 is the proposal itself, candidates 2..K the same
                   noise draws as plain CEM but centred on the proposal instead of
                   the mean. They enter the elites only when the world model
                   scores them well. With mode="mean" they enter from the second
                   iteration on: in the first the mean (candidate 0) already is the
                   proposal, so they would only repeat it, and the first iteration
                   stays that of the warm-start. mode="inject" is policy_samples=1
                   with CEM's own initialisation.
  * policy_anchor=b: before every iteration the mean moves the fraction b of the
                   way back to the proposal, mean <- (1 - b) mean + b proposal
                   (with mode="mean" the first mean already is the proposal).
                   The final elite mean is returned, as in plain CEM.

With trace on (eval.diagnostics), every iteration is recorded: the world
model's cost of the current mean, of the best candidate and of the elites, the
CEM std, the distance of the mean from the proposal, and how far the mean lies
outside the action blocks the world model was trained on (values outside the
training range; Mahalanobis distance of each action block). At the end the
returned plan and the proposal are scored once more. mode="cem" is plain CEM
that only records this trace (the proposal enters nothing but the trace).

The policy head was trained on actions normalised with the *training* set's
statistics, while CEM samples in the space of the evaluation scaler, so the
proposals are mapped between the two. The rollout uses the same context as the
CEM cost (JEPA.rollout): with predictor history H > 1 the last H frames of the
observation history (one per action block) and the H - 1 executed action blocks;
with H = 1 only the current frame is available, so the policy window is started
as (z_t, z_t) (a still arm). Later windows use the model's own predicted latents.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import stable_worldmodel as swm

from module import PolicyModel


def build_policy_model(train_cfg, state_dict, embed_dim):
    """Rebuild the policy head exactly as train.py does and load its weights."""
    pol = train_cfg.loss.get("policy", {})
    if not float(pol.get("weight", 0.0)):
        raise ValueError("run was trained without the policy regularizer; no head to warm-start from")
    weights = {k[len("policy_model."):]: v for k, v in state_dict.items() if k.startswith("policy_model.")}
    goal_source = str(pol.get("goal_source", "offset"))
    use_goal = goal_source == "final" or bool(pol.get("goal_offset", 0))
    head = PolicyModel(
        embed_dim=int(embed_dim),
        action_dim=int(train_cfg.data.dataset.frameskip * train_cfg.wm.action_dim),
        hidden_dim=pol.get("hidden_dim", 256),
        use_action=bool(pol.get("use_action", True)),
        num_future=int(pol.get("num_future", 1)),
        context=int(pol.get("context", 2)),
        arch=pol.get("arch", "mlp"),
        depth=int(pol.get("depth", 2)),
        input=pol.get("input", "endpoints"),
        use_goal=use_goal,
    )
    head.load_state_dict(weights, strict=True)
    return head


def train_action_stats(train_cfg):
    """Mean / std of the raw per-step action in the training set (as utils.get_column_normalizer)."""
    ds = swm.data.HDF5Dataset(train_cfg.data.dataset.name, keys_to_cache=["action"])
    a = torch.from_numpy(np.asarray(ds.get_col_data("action"), dtype=np.float64))
    a = a[~torch.isnan(a).any(dim=1)]
    return a.mean(0).numpy(), a.std(0).numpy()


def action_block_reference(train_cfg, train_stats, action_block, max_blocks=500_000, seed=0):
    """The action blocks the world model was trained on, in the units it reads CEM candidates in.

    The forward model reads a candidate as training-normalised actions, (a - mean_train) / std_train
    (train_action_stats), one token per block of `action_block` consecutive env steps, flattened step by step
    as stable-worldmodel's dataset reshapes them. The blocks start at every step of every episode of the
    run's training file (up to max_blocks of them, drawn at random). Returns the range of the normalised
    actions per raw dimension, the blocks' mean and inverse covariance, and the 99th percentile of their
    squared Mahalanobis distance divided by the block size (about 1 for a typical block).
    """
    ds = swm.data.HDF5Dataset(train_cfg.data.dataset.name, keys_to_cache=["action"])
    mu, sd = train_stats
    a = (np.asarray(ds.get_col_data("action"), dtype=np.float64) - mu) / sd
    lengths, offsets = np.asarray(ds.lengths), np.asarray(ds.offsets)
    starts = np.concatenate([o + np.arange(max(n - action_block + 1, 0)) for o, n in zip(offsets, lengths)])
    rng = np.random.default_rng(seed)
    if len(starts) > max_blocks:
        starts = np.sort(rng.choice(starts, size=max_blocks, replace=False))
    blocks = a[starts[:, None] + np.arange(action_block)].reshape(len(starts), -1)
    blocks = blocks[~np.isnan(blocks).any(axis=1)]
    valid = a[~np.isnan(a).any(axis=1)]
    mean = blocks.mean(0)
    cov = np.cov(blocks, rowvar=False)
    cov += np.eye(len(cov)) * 1e-6 * np.trace(cov) / len(cov)
    precision = np.linalg.inv(cov)
    d = blocks - mean
    maha = np.einsum("ni,ij,nj->n", d, precision, d) / blocks.shape[1]
    ref = {"lo": valid.min(0), "hi": valid.max(0), "mean": mean, "precision": precision,
           "maha_q99": float(np.quantile(maha, 0.99)), "n_blocks": int(len(blocks))}
    print(f"action-block reference: {ref['n_blocks']} blocks of {action_block} steps from "
          f"{train_cfg.data.dataset.name}; Mahalanobis^2 / dim: median {np.median(maha):.3f}, "
          f"99th percentile {ref['maha_q99']:.3f}; range per dim {np.round(ref['lo'], 2).tolist()} to "
          f"{np.round(ref['hi'], 2).tolist()}")
    return ref


def _expand(info_dict, start_idx, end_idx, n):
    """The env batch [start_idx, end_idx) of info_dict, repeated n times along a new sample axis.

    Exactly as stable-worldmodel 0.0.6's CEMSolver.solve expands it for its candidates.
    """
    out = {}
    for k, v in info_dict.items():
        v_batch = v[start_idx:end_idx]
        if torch.is_tensor(v):
            v_batch = v_batch.unsqueeze(1)
            v_batch = v_batch.expand(end_idx - start_idx, n, *v_batch.shape[2:])
        elif isinstance(v, np.ndarray):
            v_batch = np.repeat(v_batch[:, None, ...], n, axis=1)
        out[k] = v_batch
    return out


class PolicyWarmStartCEM(swm.solver.CEMSolver):
    def __init__(self, model, policy_head, train_stats, eval_scaler, mode="mean",
                 policy_samples=None, policy_anchor=0.0, reference=None, **kwargs):
        super().__init__(model=model, **kwargs)
        if mode not in ("mean", "inject", "policy", "cem"):
            raise ValueError(f"mode must be 'mean', 'inject', 'policy' or 'cem', got {mode!r}")
        if policy_head is None and mode != "cem":
            raise ValueError(f"mode={mode!r} needs a policy head")
        self.mode = mode
        # policy actions in every CEM iteration; inject = one candidate, as before
        self.policy_samples = int((1 if mode == "inject" else 0) if policy_samples is None else policy_samples)
        self.policy_anchor = float(policy_anchor or 0.0)
        if not 0 <= self.policy_samples < self.num_samples:
            raise ValueError(f"policy_samples must lie in [0, {self.num_samples - 1}] (candidate 0 is the "
                             f"mean), got {self.policy_samples}")
        if not 0.0 <= self.policy_anchor <= 1.0:
            raise ValueError(f"policy_anchor must lie in [0, 1], got {self.policy_anchor}")
        if mode in ("policy", "cem") and (self.policy_samples or self.policy_anchor):
            raise ValueError(f"mode={mode!r} takes no policy_samples / policy_anchor (use 'mean' or 'inject')")
        if mode == "inject" and not self.policy_samples:
            raise ValueError("mode='inject' needs policy_samples >= 1")
        # per-iteration diagnostics (eval.diagnostics): one dict of arrays per solve call
        self.reference = reference
        self.trace_log = []
        self.policy_head = None if policy_head is None else policy_head.to(self.device).eval()
        mu_tr, sd_tr = train_stats
        # per raw action dim: x_eval = x_train * scale + shift
        scale = sd_tr / eval_scaler.scale_
        shift = (mu_tr - eval_scaler.mean_) / eval_scaler.scale_
        self._scale = torch.as_tensor(scale, dtype=torch.float32)
        self._shift = torch.as_tensor(shift, dtype=torch.float32)

    def _to_eval_space(self, a):
        """(B, A_block) in training-normalised units -> evaluation-scaler units."""
        raw_dim = self._scale.numel()
        blocks = a.view(a.size(0), -1, raw_dim)
        blocks = blocks * self._scale.to(a.device) + self._shift.to(a.device)
        return blocks.reshape(a.size(0), -1)

    def _to_train_space(self, a):
        """Inverse of _to_eval_space."""
        raw_dim = self._scale.numel()
        blocks = a.view(a.size(0), -1, raw_dim)
        blocks = (blocks - self._shift.to(a.device)) / self._scale.to(a.device)
        return blocks.reshape(a.size(0), -1)

    def _context(self, info_dict, dev):
        """Latents of the last H frames (one per action block) and the H-1 executed blocks, as JEPA.rollout."""
        m = self.model
        H = int(getattr(m.predictor, "num_frames", 1))
        pixels = info_dict["pixels"].to(dev)
        if H == 1:
            return m.encode({"pixels": pixels[:, -1:]})["emb"], []
        raw = info_dict["action"].to(dev)                          # (n, T, raw_dim), eval units
        stride = self.action_dim // raw.size(-1)
        idx = torch.arange(pixels.size(1) - (H - 1) * stride - 1, pixels.size(1), stride, device=dev)
        lat = m.encode({"pixels": pixels.index_select(1, idx)})["emb"]
        past = torch.nan_to_num(raw[:, -(H - 1) * stride:], 0.0).reshape(raw.size(0), H - 1, -1)
        return lat, [self._to_train_space(past[:, i]) for i in range(H - 1)]

    @torch.inference_mode()
    def propose(self, info_dict):
        """Roll the policy head out in the world model: (n_envs, horizon, action_dim) in CEM units."""
        m, head = self.model, self.policy_head
        dev = next(m.parameters()).device
        H = int(getattr(m.predictor, "num_frames", 1))
        z_ctx, acts = self._context(info_dict, dev)
        z_goal = None
        if head.use_goal:
            z_goal = m.encode({"pixels": info_dict["goal"].to(dev)})["emb"][:, -1]
        L = head.context
        lat = list(z_ctx.unbind(1))
        lat = [lat[0]] * max(L - len(lat), 0) + lat        # H = 1: (z_t, z_t), a still start
        acts = [lat[0].new_zeros(lat[0].size(0), head.action_dim)] * max(L - 1 - len(acts), 0) + acts
        out = []
        for _ in range(self.horizon):
            a_win = torch.stack(acts[-(L - 1):], 1) if (head.use_action and L > 1) else None
            a = head(torch.stack(lat[-L:], 1), a_win, z_goal)[:, 0]      # training units
            out.append(self._to_eval_space(a))
            acts.append(a)
            a_ctx = torch.stack(acts[-H:], 1)
            z_next = m.predict(torch.stack(lat[-H:], 1), m.action_encoder(a_ctx))[:, -1]
            lat.append(z_next)
        return torch.stack(out, 1)

    def solve(self, info_dict, init_action=None):
        proposal = None
        if self.policy_head is not None:
            t0 = time.time()
            proposal = self.propose(info_dict).cpu()
            if self.mode != "cem":     # plain CEM: the proposal enters only the trace
                print(f"policy propose time: {time.time() - t0:.4f} seconds")
        if self.mode == "policy":
            return {"actions": proposal, "costs": [0.0] * proposal.size(0),
                    "mean": [proposal], "var": [torch.zeros_like(proposal)]}
        # mean: CEM starts from the proposal; inject, cem: from CEM's own initialisation (the shifted previous plan)
        init = proposal if self.mode == "mean" else init_action
        if self.reference is None and not self.policy_samples and not self.policy_anchor:
            return super().solve(info_dict, init_action=init)     # the paper's warm-start
        return self._solve_guided(info_dict, init, proposal)

    @torch.inference_mode()
    def _solve_guided(self, info_dict, init_action, proposal):
        """CEMSolver.solve of stable-worldmodel 0.0.6, line for line, plus the policy and the trace.

        Without policy_samples and policy_anchor it draws the same random numbers in the same order and
        returns the same plan as CEMSolver.solve; the trace only reads.
        """
        start_time = time.time()
        outputs = {"costs": [], "mean": [], "var": []}
        mean, var = self.init_action_distrib(init_action)
        mean = mean.to(self.device)
        var = var.to(self.device)
        # a copy: with mode mean `mean` may be the proposal tensor itself, and it is overwritten below
        pi = None if proposal is None else proposal.to(self.device, copy=True)
        K, anchor = self.policy_samples, self.policy_anchor
        trace = None if self.reference is None else self._new_trace(pi is not None)

        for start_idx in range(0, self.n_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, self.n_envs)
            current_bs = end_idx - start_idx
            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]
            batch_pi = None if pi is None else pi[start_idx:end_idx]
            expanded_infos = _expand(info_dict, start_idx, end_idx, self.num_samples)
            final_batch_cost = None

            for step in range(self.n_steps):
                # mode mean: the first mean is the proposal itself, so the policy's actions enter from the second
                # iteration on (in the first they would only repeat candidate 0)
                guided = step > 0 or self.mode != "mean"
                if anchor and guided:
                    # pull the mean back toward the policy's actions
                    batch_mean = (1.0 - anchor) * batch_mean + anchor * batch_pi
                candidates = torch.randn(
                    current_bs, self.num_samples, self.horizon, self.action_dim,
                    generator=self.torch_gen, device=self.device,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean
                if K and guided:
                    # candidates 1..K from the policy: 1 is its proposal, 2..K the same noise draws, centred
                    # on the proposal instead of the mean
                    candidates[:, 2:K + 1] += (batch_pi - batch_mean).unsqueeze(1)
                    candidates[:, 1] = batch_pi
                current_info = expanded_infos.copy()
                costs = self.model.get_cost(current_info, candidates)
                assert isinstance(costs, torch.Tensor), f"Expected cost to be a torch.Tensor, got {type(costs)}"
                assert costs.ndim == 2 and costs.shape[0] == current_bs and costs.shape[1] == self.num_samples, (
                    f"Expected cost to be of shape ({current_bs}, {self.num_samples}), got {costs.shape}"
                )
                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = torch.arange(current_bs, device=self.device).unsqueeze(1).expand(-1, self.topk)
                topk_candidates = candidates[batch_indices, topk_inds]
                if trace is not None:
                    self._trace_step(trace, step, start_idx, end_idx, batch_mean, batch_var, batch_pi,
                                     costs, topk_vals, topk_inds, guided)
                batch_mean = topk_candidates.mean(dim=1)
                batch_var = topk_candidates.std(dim=1)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            outputs["costs"].extend(final_batch_cost)
            if trace is not None:
                self._trace_final(trace, info_dict, start_idx, end_idx, batch_mean, batch_pi)

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]
        if trace is not None:
            self.trace_log.append(trace)
        print(f"CEM solve time: {time.time() - start_time:.4f} seconds")
        return outputs

    # ---- trace (eval.diagnostics) -------------------------------------------------------------------
    PLAN_STATS = ("dist_policy", "out_of_range", "maha", "maha_over_q99")

    def _new_trace(self, has_policy):
        n, s = self.n_envs, self.n_steps
        per_step = ["cost_mean", "cost_best", "cost_elite", "std"] + [f"mean_{k}" for k in self.PLAN_STATS]
        final = ["cost_final"] + [f"final_{k}" for k in self.PLAN_STATS]
        if has_policy:
            final += ["cost_policy"] + [f"policy_{k}" for k in self.PLAN_STATS if k != "dist_policy"]
        if self.policy_samples:
            per_step += ["policy_in_elite", "policy_share_of_elite"]
        trace = {k: np.full((n, s), np.nan, dtype=np.float32) for k in per_step}
        trace.update({k: np.full(n, np.nan, dtype=np.float32) for k in final})
        return trace

    def _plan_stats(self, plan, pi):
        """For plans (B, horizon, action_dim): RMS distance from the proposal, share of action values outside
        the training range, mean over blocks of the squared Mahalanobis distance / block size, and share of
        blocks above the training blocks' 99th percentile of it."""
        x = plan.double()
        ref = getattr(self, "_ref_tensors", None)
        if ref is None or ref["mean"].device != x.device:
            ref = self._ref_tensors = {k: torch.as_tensor(self.reference[k], dtype=torch.float64, device=x.device)
                                       for k in ("lo", "hi", "mean", "precision")}
        raw = x.reshape(x.size(0), -1, ref["lo"].numel())
        out = ((raw < ref["lo"]) | (raw > ref["hi"])).double().mean(dim=(1, 2))
        d = x - ref["mean"]
        maha = torch.einsum("bhi,ij,bhj->bh", d, ref["precision"], d) / x.size(-1)
        stats = {"out_of_range": out, "maha": maha.mean(dim=1),
                 "maha_over_q99": (maha > self.reference["maha_q99"]).double().mean(dim=1)}
        if pi is not None:
            stats["dist_policy"] = (plan - pi).pow(2).mean(dim=(1, 2)).sqrt()
        return {k: v.float().cpu().numpy() for k, v in stats.items()}

    def _trace_step(self, trace, step, s0, s1, batch_mean, batch_var, batch_pi, costs, topk_vals, topk_inds,
                    guided):
        trace["cost_mean"][s0:s1, step] = costs[:, 0].float().cpu().numpy()     # candidate 0 = the mean
        trace["cost_best"][s0:s1, step] = costs.min(dim=1).values.float().cpu().numpy()
        trace["cost_elite"][s0:s1, step] = topk_vals.mean(dim=1).float().cpu().numpy()
        trace["std"][s0:s1, step] = batch_var.mean(dim=(1, 2)).float().cpu().numpy()
        for k, v in self._plan_stats(batch_mean, batch_pi).items():
            trace[f"mean_{k}"][s0:s1, step] = v
        if self.policy_samples and guided:     # NaN in an iteration without the policy's candidates
            from_policy = (topk_inds >= 1) & (topk_inds <= self.policy_samples)
            trace["policy_in_elite"][s0:s1, step] = (topk_inds == 1).any(dim=1).float().cpu().numpy()
            trace["policy_share_of_elite"][s0:s1, step] = from_policy.float().mean(dim=1).cpu().numpy()

    def _trace_final(self, trace, info_dict, s0, s1, batch_mean, batch_pi):
        """The returned plan (the last elite mean, never scored by CEM) and the proposal, scored once more."""
        plans = batch_mean.unsqueeze(1) if batch_pi is None else torch.stack([batch_mean, batch_pi], dim=1)
        costs = self.model.get_cost(_expand(info_dict, s0, s1, plans.size(1)), plans)
        trace["cost_final"][s0:s1] = costs[:, 0].float().cpu().numpy()
        for k, v in self._plan_stats(batch_mean, batch_pi).items():
            trace[f"final_{k}"][s0:s1] = v
        if batch_pi is not None:
            trace["cost_policy"][s0:s1] = costs[:, 1].float().cpu().numpy()
            for k, v in self._plan_stats(batch_pi, None).items():
                trace[f"policy_{k}"][s0:s1] = v
