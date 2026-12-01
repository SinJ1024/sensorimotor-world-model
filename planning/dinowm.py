"""DINO-WM baseline (Zhou et al., 2025) for the planning experiments.

Port of stable-worldmodel's ``PreJEPA`` / ``CausalPredictor``
(galilai-group/stable-worldmodel, stable_worldmodel/wm/prejepa at 21446f1e), the
implementation behind the DINO-WM numbers of the LeWM paper, rewritten against
this repository's training loop and planning evaluation so that the baseline is
trained with exactly the same data pipeline, optimiser, schedule, batch size,
history and frameskip as the JEPA runs, and evaluated by the same CEM code.

Model
  * encoder: a frozen pretrained DINOv2 ViT-S/14 (``facebook/dinov2-small``); the
    latent of a frame is its patch tokens (CLS dropped), 16 x 16 x 384 at 224 px.
  * action encoder: Conv1d with kernel 1 from the (frameskip x action_dim) action
    block to ``action_emb_dim`` (10) features, run in float32 as upstream.
  * predictor: ViT over (history x patches) tokens, each token being the patch
    feature with the action embedding of its frame appended; frame-causal
    attention mask; learned position embedding per token.
Loss: MSE between the predicted and the true DINOv2 features of the next frame
(action dimensions excluded), as ``dinowm_forward`` upstream.
Planning cost: MSE between the predicted patch features of the last planned
step and the goal's patch features (mean over patches and channels).

Without proprioception: the JEPA runs see pixels and actions only, so the
baseline does too (the LeWM paper reports DINO-WM with and without proprio).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from torch import nn

import stable_pretraining as spt


# ---------------------------------------------------------------- predictor


class _FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _FrameCausalAttention(nn.Module):
    """Multi-head attention where a token sees every patch of its own frame and of
    all earlier frames (upstream ``generate_mask_matrix``)."""

    def __init__(self, dim, heads, dim_head, dropout, num_patches, num_frames):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.num_patches = int(num_patches)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        frame = torch.arange(num_frames).repeat_interleave(num_patches)
        # mask[i, j] = token j may be attended by token i
        self.register_buffer("mask", frame[None, :] <= frame[:, None], persistent=False)

    def forward(self, x):
        T = x.size(1)
        x = self.norm(x)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.heads)
                   for t in self.to_qkv(x).chunk(3, dim=-1))
        # Tokens of one frame see each other fully, so no mask is needed (and SDPA can then
        # use its fused kernels); several frames use the frame-causal mask.
        attn_mask = None if T <= self.num_patches else self.mask[:T, :T]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class DinoCausalPredictor(nn.Module):
    """Upstream ``CausalPredictor``: pre-norm ViT over (frames x patches) tokens."""

    def __init__(self, *, num_patches, num_frames, dim, depth, heads, mlp_dim,
                 dim_head=64, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.num_patches = int(num_patches)
        self.num_frames = int(num_frames)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_frames * self.num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.layers = nn.ModuleList([
            nn.ModuleList([
                _FrameCausalAttention(dim, heads, dim_head, dropout, self.num_patches, self.num_frames),
                _FeedForward(dim, mlp_dim, dropout),
            ])
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """x: (B, frames * patches, dim) -> same shape."""
        x = self.dropout(x + self.pos_embedding[:, : x.size(1)])
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class DinoActionEncoder(nn.Module):
    """Upstream ``prejepa.module.Embedder`` with tubelet 1: a per-step linear map."""

    def __init__(self, in_chans, emb_dim=10):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.patch_embed = nn.Conv1d(in_chans, emb_dim, kernel_size=1, stride=1)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float().permute(0, 2, 1)
            x = self.patch_embed(x)
            return x.permute(0, 2, 1)


def load_dino_backbone(name: str = "facebook/dinov2-small") -> nn.Module:
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(name)
    backbone.eval()
    backbone.requires_grad_(False)
    return backbone


# -------------------------------------------------------------------- model


class DINOWM(nn.Module):
    """DINO-WM with the interface of ``jepa.JEPA`` used by train.py and eval.py
    (``encode``, ``predict``, ``rollout``, ``get_cost``)."""

    def __init__(self, backbone, predictor, action_encoder, image_size=224):
        super().__init__()
        self.backbone = backbone
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.image_size = (int(image_size), int(image_size))
        self.feat_dim = int(backbone.config.hidden_size)
        stats = spt.data.dataset_stats.ImageNet
        self.register_buffer("pixel_mean", torch.tensor(stats["mean"], dtype=torch.float32).view(1, -1, 1, 1),
                             persistent=False)
        self.register_buffer("pixel_std", torch.tensor(stats["std"], dtype=torch.float32).view(1, -1, 1, 1),
                             persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # frozen: never in training mode
        return self

    # same preprocessing as JEPA._preprocess_pixels (uint8 or float in [0, 1])
    def _preprocess_pixels(self, pixels):
        if pixels.dtype == torch.uint8:
            pixels = pixels.to(dtype=torch.float32).div_(255.0)
        else:
            pixels = pixels.float()
        if tuple(pixels.shape[-2:]) != self.image_size:
            pixels = F.interpolate(pixels, size=self.image_size, mode="bilinear",
                                   align_corners=False, antialias=True)
        return (pixels - self.pixel_mean) / self.pixel_std

    @torch.no_grad()
    def _patch_features(self, pixels):
        out = self.backbone(pixel_values=pixels)
        return out.last_hidden_state[:, 1:, :]  # drop CLS -> (N, P, 384)

    def encode(self, info):
        """info['pixels']: (B, T, C, H, W) or (B, C, H, W) -> info['emb']: (B, T, P, D)."""
        pixels = info["pixels"]
        b = pixels.size(0)
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        feats = self._patch_features(self._preprocess_pixels(pixels))
        info["emb"] = rearrange(feats, "(b t) p d -> b t p d", b=b).detach()
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb, act_emb):
        """emb: (B, T, P, D) visual features, act_emb: (B, T, A) -> (B, T, P, D):
        the predicted visual features of the frame after each input frame."""
        B, T, P, D = emb.shape
        tokens = torch.cat([emb, repeat(act_emb, "b t a -> b t p a", p=P)], dim=-1)
        out = self.predictor(rearrange(tokens, "b t p d -> b (t p) d"))
        out = rearrange(out, "b (t p) d -> b t p d", t=T)
        return out[..., :D]

    # ---------------------------------------------------------- inference

    def rollout(self, info, action_sequence):
        """Same contract as JEPA.rollout: info['pixels'] (B, S, H, C, h, w) holds the
        context frames, action_sequence (B, S, T, A) the candidate action blocks;
        returns info['predicted_emb'] (B, S, n_ctx + T, P, D)."""
        B, S, T = action_sequence.shape[:3]
        history_size = int(self.predictor.num_frames)
        if history_size != 1:
            raise NotImplementedError("DINOWM rollout is implemented for history_size=1 (the h1 setting)")
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init.pop("action", None)
        emb0 = self.encode(_init)["emb"][:, -1:]                 # (B, 1, P, D)
        emb = rearrange(emb0.unsqueeze(1).expand(B, S, -1, -1, -1), "b s ... -> (b s) ...")
        actions = rearrange(torch.nan_to_num(action_sequence, 0.0), "b s ... -> (b s) ...")
        for t in range(T):
            act_emb = self.action_encoder(actions[:, t : t + 1])  # (BS, 1, A)
            pred = self.predict(emb[:, -1:], act_emb)             # (BS, 1, P, D)
            emb = torch.cat([emb, pred], dim=1)
        info["predicted_emb"] = rearrange(emb, "(b s) ... -> b s ...", b=B, s=S)
        return info

    def criterion(self, info_dict):
        pred = info_dict["predicted_emb"][:, :, -1]               # (B, S, P, D)
        goal = info_dict["goal_emb"][:, -1].unsqueeze(1)           # (B, 1, P, D)
        return (pred - goal.detach()).pow(2).mean(dim=(-1, -2))   # (B, S)

    def get_cost(self, info_dict, action_candidates):
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_"):]] = goal.pop(k)
        goal.pop("action", None)
        info_dict["goal_emb"] = self.encode(goal)["emb"]
        info_dict = self.rollout(info_dict, action_candidates)
        return self.criterion(info_dict)


def build_dinowm(cfg) -> DINOWM:
    """Build the model from a training config (``model.type: dinowm``)."""
    dcfg = cfg.dinowm
    backbone = load_dino_backbone(dcfg.get("backbone", "facebook/dinov2-small"))
    patch = int(backbone.config.patch_size)
    num_patches = (int(cfg.img_size) // patch) ** 2
    act_dim = int(cfg.data.dataset.frameskip) * int(cfg.wm.action_dim)
    act_emb = int(dcfg.get("action_emb_dim", 10))
    pcfg = dcfg.predictor
    predictor = DinoCausalPredictor(
        num_patches=num_patches,
        num_frames=int(cfg.wm.get("history_size", 1)),
        dim=int(backbone.config.hidden_size) + act_emb,
        depth=int(pcfg.depth),
        heads=int(pcfg.heads),
        mlp_dim=int(pcfg.mlp_dim),
        dim_head=int(pcfg.dim_head),
        dropout=float(pcfg.dropout),
        emb_dropout=float(pcfg.emb_dropout),
    )
    return DINOWM(backbone, predictor, DinoActionEncoder(act_dim, act_emb), image_size=int(cfg.img_size))


def dinowm_forward_step(self, batch, stage, cfg):
    """Teacher-forced one-step prediction loss in DINOv2 feature space."""
    history_size = int(cfg.wm.get("history_size", 1))
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    output = self.model.encode(batch)
    emb, act_emb = output["emb"], output["act_emb"]               # (B, T, P, D), (B, T, A)
    if emb.size(1) < history_size + 1:
        raise ValueError(f"clip of {emb.size(1)} frames is too short for history {history_size}")
    pred = self.model.predict(emb[:, :history_size], act_emb[:, :history_size])
    target = emb[:, 1 : history_size + 1].detach()
    output["pred_loss"] = F.mse_loss(pred.float(), target.float())
    output["loss"] = output["pred_loss"]
    if stage != "fit":
        # mean-pooled patch features for the validation diagnostics (B, T, D)
        output["emb"] = emb.mean(dim=2).detach()
    else:
        output.pop("emb", None)
    logs = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    if stage == "fit":
        self.log_dict(logs, on_step=True, on_epoch=True, sync_dist=True)
    else:
        self.log_dict(logs, on_step=False, on_epoch=True, sync_dist=True)
    return output
