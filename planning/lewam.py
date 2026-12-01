"""LeWAM baseline (Fu, Siebert, Halicki and Balestriero, 2026, arXiv 2610.12818) for the planning
experiments, with its SIGReg term as a switch (``lewam.w_reg``; 0 is the paper's "w/o SIGReg" ablation).

The model code below (``sinusoid``, ``MLP``, the encoders, ``MoTBlock``, ``LeWAM``) is ported from the
authors' release, github.com/MinghaoFu/lewam at 83c47030a80cee28f638680b76998d2f6a410914 (MIT licence,
Copyright (c) the LeWAM authors): ``lewam/models/{module,encoders,lewam}.py``. It is kept as released,
parameter names included, so a released checkpoint loads into ``LeWAMWorldModel.net``. Left out: the
DINOv3 encoder. Two lines differ, both no-ops in float32 and needed under bfloat16 autocast (the
release's bf16 option fails on them with torch 2.5): the attention mask is cast to the dtype of the
queries, and the token buffer of ``forward_mot`` takes the dtype of the parameters.

The rest connects it to this repository's training loop and planning evaluation, so that the baseline is
trained on the same data files with the same optimiser, schedule, epochs, batch size and precision as
the other runs, and evaluated by the same CEM code:

  data      ``LeWAMHDF5Dataset``: the samples of the release's ``TrajectoryDataset``
            (``lewam/train/datasets.py``) read from our h5 files. A sample is a decision point t with the
            history frames (t - 5, t), the next frame t + 5, a goal frame t + 5h with h ~ U[1, H_max]
            and the next 10 actions.
  loss      ``lewam_forward_step``: the release's ``run_batch`` (``scripts/train_lewam.py``):
            w_act * flow-matching loss of the action chunk + w_dyn * MSE of the next latent
            (+ w_reg * SIGReg per latent group). All frames go through the encoder in one pass and no
            target is detached, as in the release.
  planning  ``LeWAMWorldModel.get_cost``: the action candidates of this repository's CEM are imagined
            with the release's dynamics rollout (``LeWAMPlanner._imagine_rollout`` with given actions:
            one dynamics step per block of ``frameskip`` actions, the predicted latent slid into the
            two-frame history) and scored by the release's goal cost, the mean squared distance of the
            last imagined latent to the goal latent.

Not ported: the release's own planners (gradient planning, best-of-K, steering, and its CEM around
policy rollouts), the choice of the checkpoint by validation action loss (we evaluate the last epoch,
as for every other run), the stop on collapse (``zstd_floor``), the IDM auxiliary loss (weight 0 in
the release's configs) and multi-camera data.
"""

from __future__ import annotations

import math

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ======================================================================================
# Ported from github.com/MinghaoFu/lewam (MIT): lewam/models/module.py
# ======================================================================================


def sinusoid(x, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
    a = x[:, None].float() * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=-1)


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=None,
        norm_first=True,
        act_fn=nn.GELU,
    ):
        super().__init__()
        if norm_first:
            norm = norm_fn(input_dim) if norm_fn is not None else nn.Identity()
            self.net = nn.Sequential(
                norm,
                nn.Linear(input_dim, hidden_dim),
                act_fn(),
                nn.Linear(hidden_dim, output_dim or input_dim),
            )
        else:
            norm = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                norm,
                act_fn(),
                nn.Linear(hidden_dim, output_dim or input_dim),
            )

    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.net(x)


# ======================================================================================
# Ported from github.com/MinghaoFu/lewam (MIT): lewam/models/encoders.py
# ======================================================================================


class Encoder(nn.Module):
    """A backbone (features) followed by the projector; subclasses build both in __init__."""

    def build_projector(self, feature_dim: int, output_dim: int, proj_hidden: int) -> None:
        # BatchNorm in the projector: the backbones' final LayerNorm keeps SIGReg from being optimized effectively
        self.projector = MLP(
            input_dim=feature_dim, output_dim=output_dim, hidden_dim=proj_hidden,
            norm_fn=nn.BatchNorm1d, norm_first=False
        )

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """
        Encode images

        Args:
            pixels (torch.Tensor): (N, 3, H, W) normalized images

        Returns:
            latents (torch.Tensor): (N, output_dim) latents
        """
        return self.projector(self.features(pixels))


def batchnorm_to_groupnorm(module: nn.Module, num_groups: int = 16) -> nn.Module:
    """Replace every BatchNorm2d in `module` (in place, recursively) with GroupNorm(num_groups)."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(num_groups, child.num_features))
        else:
            batchnorm_to_groupnorm(child, num_groups)
    return module


class ResNetEncoder(Encoder):
    """ResNet18 trunk and a 32-keypoint spatial softmax and optional group_norm."""

    def __init__(self, output_dim: int, proj_hidden: int, group_norm: bool = True, crop_size: int | None = 202):
        """
        Args:
            output_dim (int): latent size
            proj_hidden (int): hidden width of the projector
            group_norm (bool): GroupNorm(16) in place of the trunk's BatchNorm
            crop_size (int | None): crop the images to this size (random offset in training, centered in eval)
        """
        super().__init__()
        import torchvision

        trunk = nn.Sequential(*list(torchvision.models.resnet18(weights=None).children())[:-2])
        self.trunk = batchnorm_to_groupnorm(trunk) if group_norm else trunk
        self.kp_conv = nn.Conv2d(512, 32, kernel_size=1)
        self.crop_size = crop_size
        self.build_projector(64, output_dim, proj_hidden)

    def crop(self, pixels: torch.Tensor) -> torch.Tensor:
        """Crop (N, 3, H, W) to crop_size: a random offset per image in training, the center in eval."""
        N, C, H, W = pixels.shape
        s = self.crop_size
        if self.training:
            top = torch.randint(0, H - s + 1, (N,), device=pixels.device)
            left = torch.randint(0, W - s + 1, (N,), device=pixels.device)
        else:
            top = pixels.new_full((N,), (H - s) // 2, dtype=torch.long)
            left = pixels.new_full((N,), (W - s) // 2, dtype=torch.long)
        # index into unfolded views: gathering with broadcast indices materialized ~2GB per batch
        windows = pixels.unfold(2, s, 1).unfold(3, s, 1)            # (N, C, H-s+1, W-s+1, s, s) view
        return windows[torch.arange(N, device=pixels.device), :, top, left]

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) -> (N, 64): the expected (x, y) image coordinate of each of 32 keypoint maps."""
        if self.crop_size:
            pixels = self.crop(pixels)
        fmap = self.kp_conv(self.trunk(pixels))                      # (N, 32, h, w)
        N, K, H, W = fmap.shape
        attn = fmap.flatten(2).softmax(-1)                          # (N, 32, h*w)
        xs = torch.linspace(-1.0, 1.0, W, device=fmap.device)
        ys = torch.linspace(-1.0, 1.0, H, device=fmap.device)
        grid_x = xs.repeat(H)                                       # row-major flatten: column fastest
        grid_y = ys.repeat_interleave(W)
        return torch.cat([(attn * grid_x).sum(-1), (attn * grid_y).sum(-1)], dim=-1)


class ViTEncoder(Encoder):
    """ViT trained from scratch using CLS token as its latent."""

    def __init__(self, output_dim: int, proj_hidden: int, size: str = "tiny", img_size: int = 224):
        """
        Args:
            output_dim (int): latent size
            proj_hidden (int): hidden width of the projector
            size (str): tiny | small | base | large
            img_size (int): input image size
        """
        super().__init__()
        self.vit = spt.backbone.utils.vit_hf(size=size, patch_size=14, image_size=img_size, pretrained=False,
                                             use_mask_token=False)
        self.build_projector(self.vit.config.hidden_size, output_dim, proj_hidden)

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.vit(pixels, interpolate_pos_encoding=True).last_hidden_state[:, 0]


def build_encoder(backbone: str, output_dim: int, proj_hidden: int, size: str = "tiny", img_size: int = 224,
                  checkpoint: str | None = None) -> Encoder:
    """
    The image encoder for a backbone name

    Args:
        backbone (str): resnet18dp (Diffusion Policy's ResNet18: GroupNorm, 202 crop) | resnet18 | vit
        output_dim (int): latent size
        proj_hidden (int): hidden width of the projector
        size (str): ViT size
        img_size (int): input image size (ViT)
        checkpoint (str | None): unused (the release's DINOv3 weights; that encoder is not ported)

    Returns:
        encoder (Encoder): the encoder
    """
    if backbone == "resnet18dp":
        return ResNetEncoder(output_dim, proj_hidden, group_norm=True, crop_size=202)
    if backbone == "resnet18":
        return ResNetEncoder(output_dim, proj_hidden, group_norm=False, crop_size=None)
    if backbone == "vit":
        return ViTEncoder(output_dim, proj_hidden, size=size, img_size=img_size)
    raise ValueError(f"unknown encoder backbone {backbone!r} (the release's dinov3 encoder is not ported)")


# ======================================================================================
# Ported from github.com/MinghaoFu/lewam (MIT): lewam/models/lewam.py
# ======================================================================================


class MoTBlock(nn.Module):
    """
    MoT block over state, action modalities
    Token order: [history | state slots | goal | clean actions | action slots]
    """

    def __init__(
        self, dim: int, n_heads: int, cond_state: bool, cond_action: bool,
        mlp_ratio: int = 4, dropout: float = 0.0
    ):
        super().__init__()
        self.dim, self.n_heads, self.attn_dropout = dim, n_heads, dropout
        self.norm_attn = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv_state, self.qkv_action = nn.Linear(dim, 3 * dim), nn.Linear(dim, 3 * dim)
        self.out_state, self.out_action = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.mlp_state, self.mlp_action = self._mlp(dim, mlp_ratio, dropout), self._mlp(dim, mlp_ratio, dropout)
        self.ada_state = self._adaln_zero(dim) if cond_state else None
        self.ada_action = self._adaln_zero(dim) if cond_action else None

    @staticmethod
    def _mlp(dim: int, mlp_ratio: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_ratio * dim, dim)
        )

    @staticmethod
    def _adaln_zero(dim: int) -> nn.Sequential:
        ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(ada[-1].weight)
        nn.init.zeros_(ada[-1].bias)
        return ada

    @staticmethod
    def _pre_norm(norm: nn.LayerNorm, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return norm(x) * (1 + scale) + shift

    def _modulate(
        self, x: torch.Tensor, layout: tuple[int, slice, slice],
        cond_state: torch.Tensor | None, cond_action: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        """Return AdaLN tensors: shift, scale, gate for the attention, mlp.

        Args:
            x (torch.Tensor): embedding sequence (B, N, D)
            layout (tuple[int, slice, slice]): contains index of first action token,
                slice of state slots, slice of action slots
            cond_state (torch.Tensor | None): (B, D) state slot conditioning
            cond_action (torch.Tensor | None): (B, D) action slot conditioning

        Returns:
            modulations (tuple[torch.Tensor, ...]): shift, scale, gate for attention, mlp, each (B, N, D)
        """
        _, state_slots, action_slots = layout
        shift_attn, scale_attn, gate_attn = torch.zeros_like(x), torch.zeros_like(x), torch.ones_like(x)
        shift_mlp, scale_mlp, gate_mlp = torch.zeros_like(x), torch.zeros_like(x), torch.ones_like(x)
        modulations = (shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp)
        for cond, ada, slots in ((cond_state, self.ada_state, state_slots), (cond_action, self.ada_action, action_slots)):
            if cond is None:
                continue
            for full, slot_values in zip(modulations, ada(cond)[:, None].chunk(6, dim=-1)):
                full[:, slots] = slot_values
        return modulations

    @staticmethod
    def _per_stream(x: torch.Tensor, n_state: int, f_state: nn.Module, f_action: nn.Module) -> torch.Tensor:
        return torch.cat([f_state(x[:, :n_state]), f_action(x[:, n_state:])], dim=1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, layout: tuple[int, slice, slice],
        cond_state: torch.Tensor | None, cond_action: torch.Tensor | None
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): (B, N, D) token embeddings
            mask (torch.Tensor): (B, 1, N, N) additive attention mask
            layout (tuple[int, slice, slice]): contains index of first action token,
                slice of state slots, slice of action slots
            cond_state (torch.Tensor | None): (B, D) state slot conditioning
            cond_action (torch.Tensor | None): (B, D) action slot conditioning

        Returns:
            x (torch.Tensor): (B, N, D) updated token embeddings
        """
        B, N, D = x.shape
        n_state = layout[0]
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = \
            self._modulate(x, layout, cond_state, cond_action)
        h = self._pre_norm(self.norm_attn, x, shift_attn, scale_attn)
        qkv = self._per_stream(h, n_state, self.qkv_state, self.qkv_action)
        q, k, v = qkv.reshape(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        # (the release passes `mask` as is; cast to the queries' dtype for bfloat16 autocast)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype),
                                             dropout_p=self.attn_dropout if self.training else 0.0)
        att = att.transpose(1, 2).reshape(B, N, D)
        x = x + gate_attn * self._per_stream(att, n_state, self.out_state, self.out_action)
        h = self._pre_norm(self.norm_mlp, x, shift_mlp, scale_mlp)
        return x + gate_mlp * self._per_stream(h, n_state, self.mlp_state, self.mlp_action)


class LeWAM(nn.Module):
    def __init__(self, cfg: dict) -> None:
        """
        Config:
            img_size (int): the size of the input image in pixels (assumed square)
            action_raw_dim (int): the action dim of the embodiment (e.g., dx,dy, 7 dof, etc)
            history_len (int): number of states used as context for next state/action prediction
            num_views (int): number of camera views of scene/env (e.g., scene1, wrist1, wrist2)
            num_actions_pred (int): number of actions / action chunk length of the policy
            num_states_pred (int): number of states predicted by the dynamics branch
            goal_type (str): "none" (goal-blind), "terminal" (goal token only) or "sampled" (goal token and horizon)
            goal_view_indices (list[int]): which of the camera views (0,...,num_views - 1) provide goal conditioning
                (1 or more)

            state_head (str): type of state output: "flow" (flow-matching) or "mse" (regression)
            action_head (str): type of action output: "flow" (flow-matching) or "mse" (regression)
            flow_alpha_act (float): if flow-matching action, controls sampling bias of flow timestep
                (0 < alpha < 1: higher noise, 1: uniform, > 1: cleaner samples)
            flow_alpha_state (float): if flow-matching state, controls sampling bias of flow timestep
                (0 < alpha < 1: higher noise, 1: uniform, > 1: cleaner samples)
            n_flow_steps (int): number of flow matching ODE integration steps

            encoder_backbone (str): the architecture of the encoder (vit, resnet18, resnet18dp)
            encoder_size (str): encoder size: vit (tiny, small, base, large)
            encoder_ckpt (str): unused here (the release's dinov3 weights)
            proj_hidden (int): the hidden layer size of the encoder's projection MLP

            sigreg_proj_dim (int): if > 0, the latent state is projected to this dim before SIGReg

            z_dim (int): the dim of the latent state (encoder output size)
            d_model (int): the embedding dim of the MoT
            n_heads (int): number of MoT attention heads
            depth (int): number of MoT blocks
            dropout (float): MoT block dropout
        """
        super().__init__()
        self.fs = cfg["fs"]
        self.num_actions_pred = cfg["num_actions_pred"]
        self.num_states_pred = cfg["num_states_pred"]
        self.n_clean_actions = self.num_states_pred * self.fs
        self.action_raw_dim = cfg["action_raw_dim"]
        self.history_len = cfg["history_len"]
        self.num_views = int(cfg.get("num_views", 1))
        self.goal_type = cfg["goal_type"]
        assert self.goal_type in ("none", "terminal", "sampled"), self.goal_type
        self.goal_cond = self.goal_type != "none"
        self.use_horizon = self.goal_type == "sampled"
        assert self.num_actions_pred >= self.num_states_pred * self.fs, "num_actions_pred must cover num_states_pred*fs"

        self.action_head = str(cfg.get("action_head", "flow"))
        self.flow_alpha_act = float(cfg.get("flow_alpha_act", 1.0))
        assert self.action_head in ("flow", "mse")
        self.state_head = str(cfg.get("state_head", "flow"))
        self.flow_alpha_state = float(cfg.get("flow_alpha_state", self.flow_alpha_act))
        assert self.state_head in ("flow", "mse")
        self.n_flow_steps = cfg["n_flow_steps"]

        self.sigreg_grouped = bool(cfg.get("sigreg_grouped", False))
        self.sigreg_proj_dim = int(cfg.get("sigreg_proj_dim", 0))

        self.n_state_tokens = self.num_states_pred * self.num_views
        self.goal_view_indices = [int(view) for view in cfg.get("goal_view_indices", [0])]
        assert all(0 <= view < self.num_views for view in self.goal_view_indices) and \
            len(set(self.goal_view_indices)) == len(self.goal_view_indices), self.goal_view_indices

        # Architecture
        self.z_dim = cfg["z_dim"]
        self.d_model = cfg["d_model"]
        d = self.d_model

        # encoder
        self.encoder = build_encoder(
            cfg["encoder_backbone"], self.z_dim, cfg["proj_hidden"], size=cfg["encoder_size"],
            img_size=cfg["img_size"], checkpoint=cfg.get("encoder_ckpt")
        )

        # state embeddings
        self.hist_proj = nn.Linear(self.z_dim, d)
        self.hist_pos_embed = nn.Parameter(torch.zeros(1, self.history_len, d))

        self.next_state_proj = nn.Linear(self.z_dim, d)
        self.next_state_pos = nn.Parameter(torch.zeros(1, self.num_states_pred, d))
        if self.state_head == "mse":
            self.next_state_query = nn.Parameter(torch.randn(1, self.num_states_pred, d) * 0.02)

        if self.num_views > 1:
            self.view_pos = nn.Parameter(torch.zeros(1, self.num_views, d))
        if self.goal_cond:
            self.goal_proj = nn.Linear(self.z_dim, d)

        self.state_type = nn.Embedding(3, d)     # 0 history, 1 next-state, 2 goal

        # action embeddings
        self.action_proj = nn.Linear(self.action_raw_dim, d)
        self.action_pos_embed = nn.Parameter(torch.zeros(1, self.num_actions_pred, d))
        if self.action_head == "mse":
            self.action_query = nn.Parameter(torch.randn(1, self.num_actions_pred, d) * 0.02)
        self.action_type = nn.Embedding(2, d)    # 0 clean, 1 noisy/query

        # sigreg
        if self.sigreg_proj_dim > 0:
            self.sigreg_proj = nn.Linear(self.z_dim, self.sigreg_proj_dim, bias=False)
            with torch.no_grad():
                if self.sigreg_proj_dim == self.z_dim:
                    self.sigreg_proj.weight.copy_(torch.eye(self.z_dim))
                else:
                    nn.init.orthogonal_(self.sigreg_proj.weight)

        # conditioning
        self.tau_proj = nn.Linear(d, d)
        if self.use_horizon:
            self.h_proj = nn.Linear(d, d)

        # MoT
        self.blocks = nn.ModuleList(
            MoTBlock(
                d, cfg["n_heads"], cond_state=(self.state_head == "flow"),
                cond_action=(self.action_head == "flow" or self.use_horizon),
                dropout=cfg["dropout"]
            ) for _ in range(cfg["depth"])
        )
        self.action_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.action_raw_dim))
        self.state_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.z_dim))

        # Token layout
        n_hist, n_state_slots = self.history_len * self.num_views, self.n_state_tokens
        n_clean_actions, n_action_slots = self.n_clean_actions, self.num_actions_pred
        idx, offset = {}, 0

        idx["hist"] = list(range(offset, offset + n_hist))
        offset += n_hist
        idx["state_slots"] = list(range(offset, offset + n_state_slots))
        offset += n_state_slots
        idx["goal"] = list(range(offset, offset + len(self.goal_view_indices))) \
            if self.goal_cond else []
        offset += len(idx["goal"])
        idx["clean_actions"] = list(range(offset, offset + n_clean_actions))
        offset += n_clean_actions
        idx["action_slots"] = list(range(offset, offset + n_action_slots))
        offset += n_action_slots

        self.n_tokens = offset
        self.token_indices = idx

        # "slots" are noisy/query tokens which are decoded into predicted state and action (velocities)
        state_rows, action_rows = idx["state_slots"], idx["action_slots"]
        self.layout = (
            (idx["clean_actions"] + idx["action_slots"])[0],
            slice(state_rows[0], state_rows[-1] + 1) if state_rows else slice(0, 0),
            slice(action_rows[0], action_rows[-1] + 1)
        )

        # Attention map
        attends = torch.zeros(self.n_tokens, self.n_tokens, dtype=torch.bool)
        hist, goal = idx["hist"], idx["goal"]
        state_slots, clean_actions, action_slots = idx["state_slots"], idx["clean_actions"], idx["action_slots"]

        for row in hist:                        # history attends to itself
            attends[row, hist] = True
        # slots are ordered s.t. all `num_states_pred` timesteps for a view are contiguous
        # i.e. slot_idx = (view_idx * num_states_pred) + step
        for i, row in enumerate(state_slots):   # state slots attend to history, all slots for all views up to the curr timestep,
            step = i % self.num_states_pred     #     all actions up to the curr timestep
            attends[row, hist] = True
            attends[row, [state_slots[view_idx * self.num_states_pred + t]
                          for view_idx in range(self.num_views) for t in range(step + 1)]] = True
            attends[row, clean_actions[:(step + 1) * self.fs]] = True
        for row in goal:                        # goal attends history and itself
            attends[row, hist] = True
            attends[row, goal] = True
        for i, row in enumerate(clean_actions): # clean actions attend history, and itself causally
            attends[row, hist] = True
            attends[row, clean_actions[:i + 1]] = True
        for i, row in enumerate(action_slots):  # action slots attend history, goal, and itself causally
            attends[row, hist] = True
            attends[row, goal] = True
            attends[row, action_slots[:i + 1]] = True
        self.register_buffer("attends", attends)

    # -- Helpers --
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.encoder(pixels)

    def _build_attn_mask(self, history_pad: torch.Tensor, goal_keep: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            history_pad (torch.Tensor): (B, history_len) boolean tensor indicating which history
                tokens are padded (True) and should not be attended to
            goal_keep (torch.Tensor | None): (B,) boolean tensor, False where the goal tokens should not be attended to

        Returns:
           mask (torch.Tensor): (B, 1, N, N) additive attention mask
        """
        B = history_pad.shape[0]
        attends = self.attends[None].expand(B, -1, -1).clone()
        drop_goal = goal_keep is not None and not bool(goal_keep.all())
        if history_pad.any() or drop_goal:
            key_pad = torch.zeros(B, self.n_tokens, dtype=torch.bool, device=history_pad.device)
            key_pad[:, self.token_indices["hist"]] = history_pad.repeat(1, self.num_views)
            if drop_goal:
                key_pad[:, self.token_indices["goal"]] = ~goal_keep[:, None]
            attends = attends & ~key_pad[:, None, :]

        mask = torch.zeros(B, self.n_tokens, self.n_tokens, device=history_pad.device)
        mask[~attends] = float("-inf")
        return mask[:, None]

    def _history_pos_embed(self) -> torch.Tensor:
        """Returns history position embeddings (1, views*history_len, D)"""
        pos = self.hist_pos_embed.repeat(1, self.num_views, 1)
        if self.num_views > 1:
            pos = pos + self.view_pos.repeat_interleave(self.history_len, dim=1)
        return pos

    def _state_slot_pos_embed(self) -> torch.Tensor:
        """Returns the state slot position embeddings (1, views*num_states_pred, D)"""
        pos = self.next_state_pos.repeat(1, self.num_views, 1)
        if self.num_views > 1:
            pos = pos + self.view_pos.repeat_interleave(self.num_states_pred, dim=1)
        return pos

    def _compute_slot_conditioning(
        self, tau_a: torch.Tensor | None, tau_s: torch.Tensor | None, h_norm: torch.Tensor | None,
        goal_keep: torch.Tensor, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compute the conditioning for state, action slots for AdaLN

        Args:
            tau_a (torch.Tensor | None): (B,) action flow time
            tau_s (torch.Tensor | None): (B,) state flow time
            h_norm (torch.Tensor | None): (B,) normalized goal horizon; None excludes it
            goal_keep (torch.Tensor): (B,) bool, False excludes the horizon of a dropped goal
            batch_size (int): batch size
            device (torch.device): device for the excluded horizon

        Returns:
            cond_state (torch.Tensor | None): (B, D) state slot conditioning
            cond_action (torch.Tensor | None): (B, D) action slot conditioning
        """
        assert self.use_horizon or h_norm is None, f"goal_type {self.goal_type} has no horizon input"
        cond_state = self.tau_proj(sinusoid(tau_s, self.d_model)) if self.state_head == "flow" else None
        cond_action = self.tau_proj(sinusoid(tau_a, self.d_model)) if self.action_head == "flow" else None
        if self.use_horizon:
            if h_norm is None:
                h = torch.zeros(batch_size, self.d_model, device=device)
            else:
                h = self.h_proj(sinusoid(h_norm, self.d_model)) * goal_keep[:, None]
            cond_action = h if cond_action is None else cond_action + h
        return cond_state, cond_action

    def forward_mot(
        self, z_history: torch.Tensor, history_pad: torch.Tensor, clean_actions: torch.Tensor,
        noisy_actions: torch.Tensor | None, noisy_state: torch.Tensor | None,
        tau_a: torch.Tensor | None, tau_s: torch.Tensor | None,
        z_goal: torch.Tensor | None = None, h_norm: torch.Tensor | None = None, goal_keep: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z_history (torch.Tensor): (B, views*history_len, z_dim) or (B, views, history_len, z_dim) history latents
            history_pad (torch.Tensor): (B, history_len) True where a history frame is padding
            clean_actions (torch.Tensor): (B, n_clean_actions, action_raw_dim) z-scored clean actions
            noisy_actions (torch.Tensor | None): (B, num_actions_pred, action_raw_dim) action slot inputs if flow-matching
            noisy_state (torch.Tensor | None): (B, views*num_states_pred, z_dim) state slot inputs inputs if flow-matching
            tau_a (torch.Tensor | None): (B,) action flow time
            tau_s (torch.Tensor | None): (B,) state flow time
            z_goal (torch.Tensor | None): (B, z_dim) or (B, goal views, z_dim) goal latents; None excludes the goal and horizon
            h_norm (torch.Tensor | None): (B,) normalized goal horizon
            goal_keep (torch.Tensor | None): (B,) bool, False excludes that sample's goal and horizon (goal dropout)

        Returns:
            action_pred (torch.Tensor): (B, num_actions_pred, action_raw_dim)
            state_pred (torch.Tensor): (B, views*num_states_pred, z_dim)
        """
        if z_history.dim() == 4:
            z_history = z_history.flatten(1, 2)
        B, d = z_history.shape[0], self.d_model
        # (the release: z_history.new_zeros(B, self.n_tokens, d). Under bfloat16 autocast the latents are
        # bfloat16 while every embedding written below is float32, parameters being added to it, and an
        # indexed assignment does not cast. The buffer takes the parameters' dtype; in float32 nothing changes.)
        tokens  = z_history.new_zeros(B, self.n_tokens, d, dtype=self.hist_pos_embed.dtype)

        # embed history
        state_type_embed = self.state_type.weight
        hist_pos_embed = self._history_pos_embed()
        tokens[:, self.token_indices["hist"]] = self.hist_proj(z_history) + hist_pos_embed + state_type_embed[0]

        # embed state slots
        next_state_pos_embed = self._state_slot_pos_embed()
        if self.state_head == "mse":
            tokens[:, self.token_indices["state_slots"]] = self.next_state_query.repeat(1, self.num_views, 1).expand(B, -1, -1) \
                + next_state_pos_embed + state_type_embed[1]
        else:
            tokens[:, self.token_indices["state_slots"]] = self.next_state_proj(noisy_state) + next_state_pos_embed + state_type_embed[1]

        # embed goal; a dropped or missing goal is masked out of attention
        if goal_keep is None:
            goal_keep = torch.full((B,), z_goal is not None, dtype=torch.bool, device=z_history.device)
        if self.goal_cond and z_goal is not None:
            n_goal = len(self.goal_view_indices)
            goal_embed = self.goal_proj(z_goal[:, None] if z_goal.dim() == 2 else z_goal)
            assert goal_embed.shape[1] == n_goal, (goal_embed.shape, n_goal)
            if self.num_views > 1:
                goal_embed = goal_embed + self.view_pos[:, self.goal_view_indices]
            tokens[:, self.token_indices["goal"]] = goal_embed + state_type_embed[2]

        # embed action
        action_type_embed = self.action_type.weight
        tokens[:, self.token_indices["clean_actions"]] = self.action_proj(clean_actions) + self.action_pos_embed[:, :self.n_clean_actions] + action_type_embed[0]
        if self.action_head == "mse":
            tokens[:, self.token_indices["action_slots"]] = self.action_query.expand(B, -1, -1) + self.action_pos_embed + action_type_embed[1]
        else:
            tokens[:, self.token_indices["action_slots"]] = self.action_proj(noisy_actions) + self.action_pos_embed + action_type_embed[1]

        # MoT blocks (w/ conditioning)
        cond_state, cond_action = self._compute_slot_conditioning(tau_a, tau_s, h_norm, goal_keep, B, z_history.device)
        attn_mask = self._build_attn_mask(history_pad, goal_keep if self.goal_cond else None)
        for block in self.blocks:
            tokens = block(tokens, attn_mask, self.layout, cond_state, cond_action)
        action_slot_feats = tokens[:, self.token_indices["action_slots"]]
        action_pred, next_state_pred = self.action_out(action_slot_feats), self.state_out(tokens[:, self.token_indices["state_slots"]])

        return action_pred, next_state_pred

    @staticmethod
    def _masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        per_token = ((pred - target) ** 2).mean(-1) * valid
        return (per_token.sum(-1) / valid.sum(-1).clamp(min=1)).mean()

    # -- Training --
    def loss(
        self, z_history: torch.Tensor, history_pad: torch.Tensor, action_target: torch.Tensor, action_valid: torch.Tensor,
        state_target: torch.Tensor, state_valid: torch.Tensor, z_goal: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None, goal_keep: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute state and action loss

        Args:
            z_history (torch.Tensor): (B, views*history_len, z_dim) or (B, views, history_len, z_dim) history latents
            history_pad (torch.Tensor): (B, history_len) True where a history frame is padding
            action_target (torch.Tensor): (B, num_actions_pred, action_raw_dim) z-scored action chunk
            action_valid (torch.Tensor): (B, num_actions_pred) 1 where the action lies inside the episode
            state_target (torch.Tensor): (B, views*num_states_pred, z_dim) target latents
            state_valid (torch.Tensor): (B, views*num_states_pred) 1 where the state lies inside the episode
            z_goal (torch.Tensor | None): (B, z_dim) or (B, goal views, z_dim) goal latents
            h_norm (torch.Tensor | None): (B,) normalized goal horizon
            goal_keep (torch.Tensor | None): (B,) bool, False excludes that sample's goal and horizon (goal dropout)

        Returns:
            loss_action (torch.Tensor): scalar action loss
            loss_state (torch.Tensor): scalar state loss, 0 when num_states_pred == 0
        """
        B = z_history.shape[0]
        device = z_history.device

        # sample flow timesteps
        if self.action_head == "flow":
            tau_a = self._sample_flow_time(B, self.flow_alpha_act, device)
            action_noise = torch.randn_like(action_target)
            noisy_actions = torch.lerp(action_noise, action_target, tau_a[:, None, None].to(action_target.dtype))
        else:
            tau_a = action_noise = noisy_actions = None
        if self.state_head == "flow":
            tau_s = self._sample_flow_time(B, self.flow_alpha_state, device)
            state_noise = torch.randn_like(state_target)
            noisy_states = torch.lerp(state_noise, state_target, tau_s[:, None, None].to(state_target.dtype))
        else:
            tau_s = state_noise = noisy_states = None

        # MoT forward
        clean_actions = action_target[:, :self.n_clean_actions]
        action_pred, state_pred = self.forward_mot(z_history, history_pad, clean_actions, noisy_actions, noisy_states,
                                                      tau_a, tau_s, z_goal, h_norm, goal_keep)

        # compute losses
        if self.action_head == "mse":
            loss_action = self._masked_mse(action_pred, action_target, action_valid)
        else:
            loss_action = self._masked_mse(action_pred, action_target - action_noise, action_valid)
        if self.num_states_pred == 0:
            return loss_action, loss_action.new_zeros(())

        if self.state_head == "mse":
            return loss_action, self._masked_mse(state_pred, state_target, state_valid)
        return loss_action, self._masked_mse(state_pred, state_target - state_noise, state_valid)

    @staticmethod
    def _sample_flow_time(B: int, alpha: float, device: torch.device) -> torch.Tensor:
        return torch.rand(B, device=device) ** (1.0 / alpha)

    # -- Inference --
    def sample_action_noise(self, batch_size: int, device: torch.device,
                            generator: torch.Generator | None = None) -> torch.Tensor:
        """Initial action-flow noise, (batch_size, num_actions_pred, action_raw_dim)."""
        return torch.randn(batch_size, self.num_actions_pred, self.action_raw_dim, device=device, generator=generator)

    def sample_state_noise(self, batch_size: int, device: torch.device,
                           generator: torch.Generator | None = None) -> torch.Tensor:
        """Initial state-flow noise, (batch_size, views*num_states_pred, z_dim)."""
        return torch.randn(batch_size, self.n_state_tokens, self.z_dim, device=device, generator=generator)

    def predict_actions(
        self, z_history: torch.Tensor, history_pad: torch.Tensor, z_goal: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None, action_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """
        Predict the next action chunk via the policy

        Args:
            z_history (torch.Tensor): (B, views*history_len, z_dim) or (B, views, history_len, z_dim) history latents
            history_pad (torch.Tensor): (B, history_len) True where a history frame is padding
            z_goal (torch.Tensor | None): (B, z_dim) or (B, goal views, z_dim) goal latents
            h_norm (torch.Tensor | None): (B,) normalized goal horizon
            action_noise (torch.Tensor | None): (B, num_actions_pred, action_raw_dim) initial flow noise, drawn if None
            generator (torch.Generator | None): RNG for the drawn noise

        Returns:
            actions (torch.Tensor): (B, num_actions_pred, action_raw_dim) z-scored action chunk
        """
        B = z_history.shape[0]
        device = z_history.device

        # "turn off" dynamics prediction
        zero_clean_actions = torch.zeros(B, self.n_clean_actions, self.action_raw_dim, device=device, dtype=z_history.dtype)
        zero_state_slots = torch.zeros(B, self.n_state_tokens, self.z_dim, device=device, dtype=z_history.dtype)
        one = torch.ones(B, device=device)

        if self.action_head == "mse":
            actions, _ = self.forward_mot(z_history, history_pad, zero_clean_actions, None, zero_state_slots, None, one, z_goal, h_norm)
        else:
            # ODE integration
            actions = action_noise if action_noise is not None else self.sample_action_noise(B, device, generator)
            for i in range(self.n_flow_steps):
                tau = torch.full((B,), i / self.n_flow_steps, device=device)
                v_action, _ = self.forward_mot(z_history, history_pad, zero_clean_actions, actions, zero_state_slots, tau, one, z_goal, h_norm)
                actions = actions + v_action / self.n_flow_steps

        return actions

    def predict_states(
        self, z_history: torch.Tensor, history_pad: torch.Tensor, actions: torch.Tensor,
        state_noise: torch.Tensor | None = None, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """
        Predict the next latent state(s) via forward dynamics

        Args:
            z_history (torch.Tensor): (B, views*history_len, z_dim) or (B, views, history_len, z_dim) history latents
            history_pad (torch.Tensor): (B, history_len) True where a history frame is padding
            actions (torch.Tensor): (B, T, action_raw_dim) z-scored actions; the first n_clean_actions are used, zero-padded if T is shorter
            state_noise (torch.Tensor | None): (B, views*num_states_pred, z_dim) initial flow noise, drawn if None
            generator (torch.Generator | None): RNG for the drawn noise

        Returns:
            states (torch.Tensor): (B, views*num_states_pred, z_dim) predicted latent states
        """
        B = z_history.shape[0]
        device = z_history.device

        clean_actions = actions[:, :self.n_clean_actions]
        if clean_actions.shape[1] < self.n_clean_actions:
            pad = clean_actions.new_zeros(B, self.n_clean_actions - clean_actions.shape[1], clean_actions.shape[2])
            clean_actions = torch.cat([clean_actions, pad], dim=1)

        # "turn off" policy prediction
        zero_action_slots = torch.zeros(B, self.num_actions_pred, self.action_raw_dim, device=device, dtype=clean_actions.dtype)
        one = torch.ones(B, device=device)

        if self.state_head == "mse":
            _, states = self.forward_mot(z_history, history_pad, clean_actions, zero_action_slots, None, one, None)
        else:
            # ODE integration
            states = state_noise if state_noise is not None else self.sample_state_noise(B, device, generator)
            for i in range(self.n_flow_steps):
                tau = torch.full((B,), i / self.n_flow_steps, device=device)
                _, v_state = self.forward_mot(z_history, history_pad, clean_actions, zero_action_slots, states, one, tau)
                states = states + v_state / self.n_flow_steps

        return states

    def param_group_of(self, name: str) -> str:
        """Returns the parameter group of a named parameter for the optimizer"""
        if name.startswith("encoder."):
            return "encoder"
        if name.startswith(("next_state_proj", "next_state_pos", "next_state_query", "state_out")):
            return "dynamics"
        if name.startswith("blocks."):
            parts = name.split(".")
            if len(parts) > 2 and parts[2].endswith("_state"):       # blocks.<i>.<module>_state.*
                return "dynamics"
        return "policy"


# ======================================================================================
# This repository's side: data, training step, planning interface
# ======================================================================================


class LeWAMHDF5Dataset(swm.data.HDF5Dataset):
    """The samples of the release's ``TrajectoryDataset`` (``get_start_indices`` with
    ``terminal_state="last"``), read from an h5 file of this repository's layout.

    A sample is a decision point: frame t of an episode, for every t at least ``frameskip`` frames
    before the episode's last frame. With L = the index of that last frame it holds

      pixels        (history_len + num_states + n_goal, C, H, W) uint8, in this order:
                    the history frames t - (history_len - 1) * history_stride, ..., t (a frame before
                    the episode start is replaced by the oldest existing one and flagged in
                    ``history_pad``); the next-state frames min(t + q * frameskip, L), q = 1..num_states;
                    for a goal-conditioned model the goal frame: ``sampled`` t + min(h * frameskip, L - t)
                    with h ~ U{1..h_max} capped at max(1, (L - t) // frameskip), ``terminal`` frame L
      history_pad   (history_len,) bool, True where the history frame is padding
      action        (num_actions // frameskip, frameskip * action_dim): the num_actions actions from t on
                    (z-scored by the dataset transform), zeros from the last frame on, grouped in
                    blocks of ``frameskip`` like the clips of the other runs
      action_valid  (num_actions,) 1 where the action lies inside the episode
      state_valid   (num_states,) 1 where the next-state frame lies inside the episode
      h_norm        () h / h_max (0 unless the goal is sampled)

    ``clip_indices`` holds the decision points (episode, t). ``num_steps`` of the parent class is unused.
    """

    def __init__(self, *args, history_len=2, history_stride=5, num_actions=10, num_states=1,
                 goal_type="sampled", h_max=10, **kwargs):
        super().__init__(*args, **kwargs)
        self.history_len, self.history_stride = int(history_len), int(history_stride)
        self.num_actions, self.num_states = int(num_actions), int(num_states)
        self.goal_type, self.h_max = str(goal_type), int(h_max)
        if self.goal_type not in ("none", "terminal", "sampled"):
            raise ValueError(f"unknown goal_type {self.goal_type!r}")
        if self.num_actions % self.frameskip:
            raise ValueError(f"num_actions={self.num_actions} must be a multiple of frameskip={self.frameskip}")
        if not 1 <= self.history_stride <= self.frameskip:
            raise ValueError(f"history_stride={self.history_stride} must be in 1..{self.frameskip}")
        fs = self.frameskip
        self.clip_indices = [
            (ep, t) for ep, length in enumerate(self.lengths) for t in range(max(0, int(length) - fs))
        ]

    def __getitem__(self, idx):
        ep, t = self.clip_indices[idx]
        self._open()
        fs, off = self.frameskip, int(self.offsets[ep])
        to_terminal = int(self.lengths[ep]) - 1 - t          # frames from t to the episode's last frame, >= fs

        # history, oldest first; left-padded with the oldest frame inside the episode
        rows = [t - k * self.history_stride for k in range(self.history_len - 1, -1, -1)]
        kept = [r for r in rows if r >= 0]
        n_pad = self.history_len - len(kept)
        frame_rows = [kept[0]] * n_pad + kept
        # next-state frames, clamped to the last frame
        offsets = [q * fs for q in range(1, self.num_states + 1)]
        frame_rows += [t + min(o, to_terminal) for o in offsets]
        state_valid = torch.tensor([1.0 if o <= to_terminal else 0.0 for o in offsets], dtype=torch.float32)
        # goal frame
        h_norm = 0.0
        if self.goal_type == "terminal":
            frame_rows.append(t + to_terminal)
        elif self.goal_type == "sampled":
            h = min(int(torch.randint(1, self.h_max + 1, (1,)).item()), max(1, to_terminal // fs))
            frame_rows.append(t + min(h * fs, to_terminal))
            h_norm = h / self.h_max

        # one read per distinct row, as the release's H5Frames does. (A single list-indexed read,
        # h5_file["pixels"][[rows]], goes through h5py's fancy selection and took 48 ms per sample
        # against 6 ms on TwoRoom: the first runs trained at 1.8 s per step with an idle GPU.)
        uniq = sorted(set(frame_rows))
        column = self.h5_file["pixels"]
        data = np.stack([column[off + r] for r in uniq])
        position = {r: i for i, r in enumerate(uniq)}
        pixels = torch.from_numpy(data[[position[r] for r in frame_rows]])
        if pixels.ndim == 4 and pixels.shape[-1] in (1, 3):
            pixels = pixels.permute(0, 3, 1, 2)

        n_valid = min(self.num_actions, to_terminal)
        source = self._cache["action"] if "action" in self._cache else self.h5_file["action"]
        steps = {"pixels": pixels, "action": torch.from_numpy(np.asarray(source[off + t: off + t + n_valid]))}
        if self.transform:
            steps = self.transform(steps)
        raw = torch.nan_to_num(steps["action"].float(), 0.0)
        action = torch.zeros(self.num_actions, raw.shape[-1], dtype=torch.float32)
        action[:n_valid] = raw
        valid = torch.zeros(self.num_actions, dtype=torch.float32)
        valid[:n_valid] = 1.0
        steps["action"] = action.reshape(self.num_actions // fs, -1)
        steps["action_valid"] = valid
        steps["history_pad"] = torch.arange(self.history_len) < n_pad
        steps["state_valid"] = state_valid
        steps["h_norm"] = torch.tensor(h_norm, dtype=torch.float32)
        return steps


class LeWAMWorldModel(nn.Module):
    """``LeWAM`` behind the interface that this repository's training loop and planning evaluation
    expect from a world model (``encode``, ``rollout``, ``criterion``, ``get_cost``; see ``jepa.JEPA``)."""

    def __init__(self, net: LeWAM, image_size: int, history_stride: int):
        super().__init__()
        self.net = net
        self.image_size = (int(image_size), int(image_size))
        self.history_stride = int(history_stride)
        stats = spt.data.dataset_stats.ImageNet
        self.register_buffer("pixel_mean", torch.tensor(stats["mean"], dtype=torch.float32).view(1, -1, 1, 1),
                             persistent=False)
        self.register_buffer("pixel_std", torch.tensor(stats["std"], dtype=torch.float32).view(1, -1, 1, 1),
                             persistent=False)

    # same preprocessing as JEPA._preprocess_pixels (uint8 or float in [0, 1]); the release does the
    # same: /255, ImageNet mean and std, on the 224 px frames (the encoder crops to 202 px itself)
    def _preprocess_pixels(self, pixels):
        if pixels.dtype == torch.uint8:
            pixels = pixels.to(dtype=torch.float32).div_(255.0)
        else:
            pixels = pixels.float()
        if tuple(pixels.shape[-2:]) != self.image_size:
            pixels = F.interpolate(pixels, size=self.image_size, mode="bilinear",
                                   align_corners=False, antialias=True)
        return (pixels - self.pixel_mean) / self.pixel_std

    def encode_frames(self, pixels):
        """(B, T, C, H, W) or (N, C, H, W) frames -> (B, T, z) or (N, z) latents, one encoder pass."""
        if pixels.ndim == 4:
            return self.net.encode(self._preprocess_pixels(pixels))
        b = pixels.size(0)
        z = self.net.encode(self._preprocess_pixels(rearrange(pixels, "b t ... -> (b t) ...")))
        return rearrange(z, "(b t) d -> b t d", b=b)

    def encode(self, info):
        """Same contract as JEPA.encode: info['pixels'] (B, T, C, H, W) -> info['emb'] (B, T, z)."""
        pixels = info["pixels"]
        info["emb"] = self.encode_frames(pixels.unsqueeze(1) if pixels.ndim == 4 else pixels)
        return info

    # ---------------------------------------------------------- inference

    def rollout(self, info, action_sequence):
        """Same contract as JEPA.rollout: info['pixels'] (B, S, P, C, h, w) holds the last P env frames
        (newest last), action_sequence (B, S, T, frameskip * action_dim) the candidate action blocks;
        returns info['predicted_emb'] (B, S, T, z), the imagined latent after each block.

        The history is the release's: the frames (history_len - 1) * history_stride, ..., 0 env steps
        back. The env wrapper fills its frame stack with copies of the first frame at reset, so a
        history frame equal to its successor lies before the episode start and is masked as padding,
        as in the release's policy (which keeps only the frames observed since the reset)."""
        net = self.net
        B, S, T = action_sequence.shape[:3]
        fs, A, H = net.fs, net.action_raw_dim, net.history_len
        if action_sequence.shape[-1] != fs * A:
            raise ValueError(f"action blocks of {action_sequence.shape[-1]} values; expected {fs} x {A}")
        pixels = info["pixels"][:, 0]                                     # (B, P, C, h, w)
        P, need = pixels.size(1), (H - 1) * self.history_stride + 1
        if P < need:
            raise ValueError(f"LeWAM needs the last {need} env frames (history {H}, stride "
                             f"{self.history_stride}); the world gives {P}")
        frames = pixels[:, torch.arange(P - need, P, self.history_stride, device=pixels.device)]   # (B, H, ...)
        history = self.encode_frames(frames)                               # (B, H, z)
        history_pad = torch.zeros(B, H, dtype=torch.bool, device=history.device)
        if H > 1:
            history_pad[:, :-1] = (frames[:, :-1] == frames[:, 1:]).flatten(2).all(-1)

        history = history.unsqueeze(1).expand(B, S, H, -1).reshape(B * S, H, -1)
        history_pad = history_pad.unsqueeze(1).expand(B, S, H).reshape(B * S, H)
        actions = torch.nan_to_num(action_sequence, 0.0).reshape(B * S, T, fs, A).to(history.dtype)
        latents = []
        for t in range(T):
            # release: LeWAMPlanner._imagine_rollout (given actions), _next_latent and _slide_history
            next_latent = net.predict_states(history, history_pad, actions[:, t])[:, :1]
            latents.append(next_latent[:, 0])
            history = torch.cat([history[:, 1:], next_latent], dim=1)
            history_pad = torch.cat([history_pad[:, 1:], torch.zeros_like(history_pad[:, :1])], dim=1)
        info["predicted_emb"] = torch.stack(latents, dim=1).reshape(B, S, T, -1)
        return info

    def criterion(self, info_dict):
        """The release's goal cost (LeWAMPlanner._goal_cost) at the end of the plan: (B, S)."""
        pred = info_dict["predicted_emb"][:, :, -1]                        # (B, S, z)
        goal = info_dict["goal_emb"].detach().unsqueeze(1)                 # (B, 1, z)
        return ((pred - goal) ** 2).mean(-1)

    def get_cost(self, info_dict, action_candidates):
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        goal = info_dict["goal"][:, 0]                                     # (B, [P,] C, h, w)
        if goal.ndim == 5:
            goal = goal[:, -1]
        info_dict["goal_emb"] = self.encode_frames(goal)                   # (B, z)
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)


def lewam_model_config(cfg) -> dict:
    """The release's ``model_config`` (scripts/train_lewam.py) from our training config."""
    m = cfg.lewam
    return dict(
        fs=int(cfg.data.dataset.frameskip), action_raw_dim=int(cfg.wm.action_dim), img_size=int(cfg.img_size),
        encoder_size=str(m.encoder_size), encoder_backbone=str(m.encoder_backbone), encoder_ckpt=None,
        z_dim=int(m.z_dim), proj_hidden=int(m.proj_hidden), d_model=int(m.d_model), n_heads=int(m.n_heads),
        depth=int(m.depth), dropout=float(m.dropout), n_flow_steps=int(m.n_flow_steps),
        num_actions_pred=int(m.num_actions_pred), num_states_pred=int(m.num_states_pred),
        history_len=int(m.history_len), goal_type=str(m.goal_type),
        action_head=str(m.action_head), state_head=str(m.state_head),
        flow_alpha_act=float(m.flow_alpha_act), flow_alpha_state=float(m.flow_alpha_state),
        num_views=1, goal_view_indices=[0], sigreg_grouped=bool(m.sigreg_grouped),
        # no regularizer -> no projection module (as in the release)
        sigreg_proj_dim=int(m.sigreg_proj_dim) if float(m.w_reg) > 0 else 0,
    )


def build_lewam(cfg) -> LeWAMWorldModel:
    """Build the model from a training config (``model.type: lewam``)."""
    m = cfg.lewam
    if int(m.num_states_pred) != 1:
        raise ValueError("this port trains and plans with lewam.num_states_pred = 1 (the release's value)")
    if not 1 <= int(m.history_stride) <= int(cfg.data.dataset.frameskip):
        raise ValueError("lewam.history_stride must be in 1..frameskip")
    return LeWAMWorldModel(LeWAM(lewam_model_config(cfg)), image_size=int(cfg.img_size),
                           history_stride=int(m.history_stride))


def lewam_dataset_kwargs(cfg) -> dict:
    m = cfg.lewam
    return dict(history_len=int(m.history_len), history_stride=int(m.history_stride),
                num_actions=int(m.num_actions_pred), num_states=int(m.num_states_pred),
                goal_type=str(m.goal_type), h_max=int(m.H_max))


def lewam_sigreg_loss(sigreg, net: LeWAM, z_history, state_target, z_goal, grouped: bool):
    """The release's ``sigreg_loss``: SIGReg on the encoder latents, one term per latent group (each
    history frame, the next state, the goal) averaged, or one term over the newest history frame and
    the next states pooled."""
    project = net.sigreg_proj if net.sigreg_proj_dim > 0 else (lambda x: x)
    if not grouped:
        pooled = torch.cat([z_history[:, -1], state_target.reshape(-1, state_target.shape[-1])])
        return sigreg(project(pooled).unsqueeze(0))
    groups = [z_history[:, k] for k in range(z_history.shape[1])]
    groups += [state_target[:, q] for q in range(state_target.shape[1])]
    if z_goal is not None:
        groups += [z_goal]
    return torch.stack([sigreg(project(group).unsqueeze(0)) for group in groups]).mean()


def lewam_forward_step(self, batch, stage, cfg):
    """The release's ``run_batch``: encode every frame of the batch in one pass, then the action
    (policy) loss, the next-latent (dynamics) loss and, if lewam.w_reg > 0, SIGReg."""
    m = cfg.lewam
    model, net = self.model, self.model.net
    pixels = batch["pixels"]                                               # (B, n_frames, C, H, W)
    B = pixels.size(0)
    n_hist, n_state = net.history_len, net.num_states_pred
    action_target = torch.nan_to_num(batch["action"], 0.0).float().reshape(B, net.num_actions_pred, net.action_raw_dim)

    z = model.encode_frames(pixels)                                        # (B, n_frames, z)
    z_history = z[:, :n_hist]
    state_target = z[:, n_hist:n_hist + n_state]
    z_goal = z[:, n_hist + n_state] if net.goal_cond else None
    h_norm = batch["h_norm"].float() if net.use_horizon else None
    goal_keep = None
    if net.goal_cond and stage == "fit" and float(m.p_drop_goal) > 0:
        goal_keep = torch.rand(B, device=z.device) >= float(m.p_drop_goal)

    loss_action, loss_state = net.loss(
        z_history, batch["history_pad"], action_target, batch["action_valid"].float(), state_target,
        batch["state_valid"].float(), z_goal=z_goal, h_norm=h_norm, goal_keep=goal_keep,
    )
    output = {"flow_loss": loss_action, "pred_loss": loss_state}
    output["loss"] = float(m.w_act) * loss_action + float(m.w_dyn) * loss_state
    if float(m.w_reg) > 0:
        output["sigreg_loss"] = lewam_sigreg_loss(self.sigreg, net, z_history, state_target, z_goal,
                                                  bool(m.sigreg_grouped))
        output["loss"] = output["loss"] + float(m.w_reg) * output["sigreg_loss"]

    logs = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    # the release's collapse monitor ("zstd"): mean per-dimension std of the next-state latents
    logs[f"{stage}/latent_std"] = state_target.detach().float().reshape(-1, state_target.shape[-1]).std(0).mean()
    if stage == "fit":
        self.log_dict(logs, on_step=True, on_epoch=True, sync_dist=True)
    else:
        self.log_dict(logs, on_step=False, on_epoch=True, sync_dist=True)
        # (z_t, z_{t+frameskip}) for the validation diagnostics, aligned with the two action blocks
        output["emb"] = torch.stack([z_history[:, -1], state_target[:, 0]], dim=1).detach()
    return output
