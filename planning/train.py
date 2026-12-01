"""
Training script for latent world model with forward + inverse objectives:
    L = L_fwd + lambda_inv * L_inv
An optional SIGReg term can be enabled explicitly for comparisons.
"""

import os
import shutil
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import lightning.fabric.utilities.registry as lightning_registry
import lightning.pytorch.trainer.connectors.callback_connector as callback_connector
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from omegaconf import OmegaConf, open_dict

from jepa import JEPA
from module import (
    ARPredictor,
    Embedder,
    GoalConditionedPolicy,
    InverseModel,
    MLP,
    PolicyModel,
    SIGReg,
    pldm_regularizer,
)
from utils import (
    ModelObjectCallBack,
    ResizeCompat,
    ValidationEmbeddingStatsCallback,
    get_column_normalizer,
    save_embeddings,
)

REPO_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("REPO_ROOT", str(REPO_ROOT))


def get_runs_root() -> Path:
    default_root = Path.cwd() / "results"
    return Path(os.environ.get("RUNS_ROOT", str(default_root))).expanduser().resolve()


def configure_external_callbacks(enabled: bool) -> None:
    if enabled:
        return

    def _no_external_callbacks(_group: str):
        return []

    lightning_registry._load_external_callbacks = _no_external_callbacks
    callback_connector._load_external_callbacks = _no_external_callbacks


class FinalGoalHDF5Dataset(swm.data.HDF5Dataset):
    """HDF5Dataset whose samples also carry the last frame of their episode as
    ``goal_pixels`` (same transform as the clip), for a policy head conditioned
    on the state the episode ends in (loss.policy.goal_source=final)."""

    def __getitem__(self, idx):
        steps = super().__getitem__(idx)
        ep_idx, _ = self.clip_indices[idx]
        n = int(self.lengths[ep_idx])
        steps["goal_pixels"] = self._load_slice(ep_idx, n - 1, n)["pixels"][0]
        return steps


class OffsetGoalHDF5Dataset(swm.data.HDF5Dataset):
    """HDF5Dataset whose samples also carry, as ``goal_pixels``, the frame that lies
    ``goal_offset`` frames after the last context frame (clip index
    ``context - 1 + goal_offset``), without loading the frames in between
    (loss.policy.goal_source=offset with loss.policy.goal_frame_only=true).

    The clip keeps its short length. Its valid start positions are those of a clip
    long enough to contain the goal frame, so the samples are the same as with the
    dense clip (num_steps = context + goal_offset), where every frame up to the goal
    is loaded and encoded.

    ``clip_frames`` (loss.policy.goal_clip_frames) keeps only the start positions at
    which a clip of that many frames fits in the episode. Runs that differ in
    goal_offset and share clip_frames = context + their largest offset train on the
    same clips for the same number of steps; only the goal frame differs."""

    def __init__(self, *args, goal_offset, context=2, clip_frames=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.goal_offset = int(goal_offset)
        if self.goal_offset < 1:
            raise ValueError("OffsetGoalHDF5Dataset needs goal_offset >= 1")
        self.goal_index = int(context) - 1 + self.goal_offset  # in frames from the clip start
        frames = max(self.num_steps, self.goal_index + 1)
        if clip_frames is not None:
            if int(clip_frames) < frames:
                raise ValueError(
                    f"goal_clip_frames={clip_frames} is too short for goal_offset={self.goal_offset} "
                    f"with context={context} and num_steps={self.num_steps}; need >= {frames}"
                )
            frames = int(clip_frames)
        need = frames * self.frameskip
        self.clip_indices = [
            (ep, start)
            for ep, length in enumerate(self.lengths)
            if length >= need
            for start in range(length - need + 1)
        ]

    def __getitem__(self, idx):
        steps = super().__getitem__(idx)
        ep_idx, start = self.clip_indices[idx]
        row = start + self.goal_index * self.frameskip
        steps["goal_pixels"] = self._load_slice(ep_idx, row, row + 1)["pixels"][0]
        return steps


def policy_goal_source(cfg) -> str:
    """'final' (episode's last frame), 'offset' (z_{t+1+G}) or 'none'."""
    pol = cfg.loss.get("policy", {})
    if not pol.get("weight", 0.0):
        return "none"
    if str(pol.get("goal_source", "offset")) == "final":
        return "final"
    return "offset" if int(pol.get("goal_offset", 0) or 0) else "none"


def policy_goal_frame_only(cfg) -> int:
    """The goal offset G when the offset goal is loaded as one extra frame
    (loss.policy.goal_frame_only with a fixed goal_offset), else 0."""
    pol = cfg.loss.get("policy", {})
    if policy_goal_source(cfg) != "offset" or not pol.get("goal_frame_only", False):
        return 0
    g_lo = int(pol.get("goal_offset", 0) or 0)
    g_hi = int(pol.get("goal_offset_max") or g_lo)
    if g_hi != g_lo:
        raise ValueError("loss.policy.goal_frame_only needs a fixed goal_offset (no goal_offset_max)")
    return g_lo


class SchedulerConfigurationGuard(pl.Callback):
    """Fail before training when the step-based LR schedule has wrong units."""

    def on_train_start(self, trainer, pl_module) -> None:
        schedulers = pl_module.lr_schedulers()
        if schedulers is None:
            return
        if not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers]

        expected_steps = int(trainer.estimated_stepping_batches)
        expected_warmup = max(1, int(0.01 * expected_steps))
        for scheduler in schedulers:
            if scheduler.__class__.__name__ != "LinearWarmupCosineAnnealingLR":
                continue
            actual_steps = int(scheduler.max_steps)
            actual_warmup = int(scheduler.warmup_steps)
            if (actual_steps, actual_warmup) != (expected_steps, expected_warmup):
                raise RuntimeError(
                    "Invalid LinearWarmupCosineAnnealingLR configuration: "
                    f"got warmup_steps={actual_warmup}, max_steps={actual_steps}; "
                    f"expected warmup_steps={expected_warmup}, "
                    f"max_steps={expected_steps}. stable-pretraining steps this "
                    "scheduler after every optimizer update."
                )
            print(
                "Verified LR scheduler: "
                f"warmup_steps={actual_warmup}, max_steps={actual_steps}",
                flush=True,
            )


def forward_step(self, batch, stage, cfg):
    lambd_sigreg = cfg.loss.sigreg.weight
    lambd_inv = cfg.loss.inverse.weight
    lambd_policy = cfg.loss.get("policy", {}).get("weight", 0.0)
    lambd_goal = cfg.loss.get("goal_policy", {}).get("weight", 0.0)
    policy_use_action = bool(cfg.loss.get("policy", {}).get("use_action", True))
    history_size = int(cfg.wm.get("history_size", 1))
    required_steps = history_size + 1

    batch["action"] = torch.nan_to_num(batch["action"], 0.0)
    # A goal frame that the dataset loads on its own (goal_source=final, or a fixed
    # goal_offset with goal_frame_only) is encoded in the same pass as the clip, so the
    # projector's BatchNorm sees one batch, then split off.
    goal_final = policy_goal_source(cfg) == "final" or policy_goal_frame_only(cfg) > 0
    if goal_final:
        gp = batch["goal_pixels"]
        batch["pixels"] = torch.cat([batch["pixels"], gp.unsqueeze(1) if gp.ndim == 4 else gp], dim=1)
    output = self.model.encode(batch)
    z_goal_final = None
    if goal_final:
        z_goal_final = output["emb"][:, -1]
        output["emb"] = output["emb"][:, :-1]

    emb = output["emb"]
    act_emb = output["act_emb"]
    if emb.size(1) < required_steps:
        raise ValueError(
            f"Batch sequence length {emb.size(1)} is too short for "
            f"wm.history_size={history_size}; need at least {required_steps} "
            "steps for one-step supervision."
        )

    pred_emb = self.model.predict(emb[:, :history_size], act_emb[:, :history_size])
    tgt_emb = emb[:, 1:required_steps]

    output["pred_loss"] = (pred_emb - tgt_emb).pow(2).mean()

    output["loss"] = output["pred_loss"]
    if lambd_inv:
        z_t = emb[:, :-1]
        z_tp1 = emb[:, 1:]
        actions = batch["action"][:, :-1]
        pred_actions = self.model.predict_action(z_t, z_tp1)
        output["inv_loss"] = (pred_actions - actions).pow(2).mean()
        output["loss"] = output["loss"] + lambd_inv * output["inv_loss"]

    if lambd_policy:
        # Policy regularizer: from a window of L=context latents ending at z_{t+1}
        # (+ the past actions within the window), predict the next k=num_future
        # actions a_{t+1..t+k}. context=2,k=1 == the original single-step head.
        k = int(cfg.loss.get("policy", {}).get("num_future", 1))
        L = int(cfg.loss.get("policy", {}).get("context", 2))
        T = emb.size(1)
        need = L + k - 1
        if T < need:
            raise ValueError(
                f"Batch sequence length {T} is too short for the policy "
                f"regularizer with context={L}, num_future={k}; need >= {need}."
            )
        z_window = emb[:, :L]                                   # (B, L, D)
        a_window = batch["action"][:, : L - 1] if policy_use_action else None
        a_future = batch["action"][:, L - 1 : L - 1 + k]        # (B, k, A)
        # Optional hindsight goal z_{t+1+G}: clip index L-1+G; G fixed, or drawn per
        # sample from [goal_offset, goal_offset_max].
        g_lo = int(cfg.loss.get("policy", {}).get("goal_offset", 0) or 0)
        g_hi = int(cfg.loss.get("policy", {}).get("goal_offset_max") or g_lo)
        z_goal = z_goal_final
        if z_goal is None and g_lo:
            if L - 1 + g_hi > T - 1:
                raise ValueError(
                    f"Batch sequence length {T} is too short for a policy goal offset up to "
                    f"{g_hi} with context={L}; need >= {L + g_hi}."
                )
            if g_hi > g_lo:
                G = torch.randint(g_lo, g_hi + 1, (emb.size(0),), device=emb.device)
                z_goal = emb[torch.arange(emb.size(0), device=emb.device), L - 1 + G]
            else:
                z_goal = emb[:, L - 1 + g_lo]
        pred_next = self.model.predict_next_action(z_window, a_window, z_goal)  # (B, k, A)
        output["policy_loss"] = (pred_next - a_future).pow(2).mean()
        output["loss"] = output["loss"] + lambd_policy * output["policy_loss"]

    if lambd_goal:
        # Goal-conditioned policy regularizer: a_t = pi(z_t, z_{t+G}) for each
        # goal offset G in loss.goal_policy.goal_offsets; loss = mean over G.
        # num_actions=k predicts a_t..a_{t+k-1} (k=1: policy; k=G: G-step inverse).
        offsets = [int(g) for g in cfg.loss.goal_policy.get("goal_offsets", [2])]
        k = int(cfg.loss.goal_policy.get("num_actions", 1))
        T = emb.size(1)
        terms = []
        for G in offsets:
            if T <= G or k > G or k < 1:
                raise ValueError(
                    f"goal_policy: need sequence length > goal_offset ({T} vs {G}) "
                    f"and 1 <= num_actions <= goal_offset ({k} vs {G})."
                )
            z_t = emb[:, :-G]                                       # (B, T-G, D)
            z_goal = emb[:, G:]                                     # (B, T-G, D)
            # windows a_t..a_{t+k-1} for every valid t: (B, T-G, k, A)
            a_win = batch["action"].unfold(1, k, 1)[:, : T - G].permute(0, 1, 3, 2)
            pred = self.model.predict_goal_action(z_t, z_goal, G)   # (B, T-G, k, A)
            term = (pred - a_win).pow(2).mean()
            if len(offsets) > 1:
                output[f"goal_policy_g{G}_loss"] = term
            terms.append(term)
        output["goal_policy_loss"] = torch.stack(terms).mean()
        output["loss"] = output["loss"] + lambd_goal * output["goal_policy_loss"]

    if lambd_sigreg:
        output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))
        output["loss"] = output["loss"] + lambd_sigreg * output["sigreg_loss"]

    # PLDM baseline (loss.pldm.enabled): VCReg + temporal terms on the clip's embeddings,
    # each weighted by loss.pldm.<term>; a term with weight 0 is only logged.
    pldm_cfg = cfg.loss.get("pldm") or {}
    if pldm_cfg.get("enabled", False):
        for name, value in pldm_regularizer(emb).items():
            output[f"pldm_{name}_loss"] = value
            weight = float(pldm_cfg.get(name, 0.0) or 0.0)
            if weight:
                output["loss"] = output["loss"] + weight * value

    if stage != "fit":
        output["emb"] = emb.detach()

    logs = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    if stage == "fit":
        self.log_dict(logs, on_step=True, on_epoch=True, sync_dist=True)
    else:
        self.log_dict(logs, on_step=False, on_epoch=True, sync_dist=True)
    return output


@hydra.main(version_base=None, config_path=None, config_name=None)
def run(cfg):
    # Manager seeds again immediately before fit, but the model and transforms are
    # constructed before Manager is called. Seed here as well so cfg.seed controls
    # parameter initialization and the complete data pipeline.
    pl.seed_everything(int(cfg.seed), workers=True)

    # model.type: jepa (default; SMWM, LeWM and PLDM differ only in their losses),
    # dinowm (frozen DINOv2 patch features + causal ViT predictor, see dinowm.py) or
    # lewam (LeWAM: ResNet-18 encoder + Mixture-of-Transformers dynamics and flow policy, see lewam.py).
    model_type = str(cfg.get("model", {}).get("type", "jepa"))
    if model_type not in ("jepa", "dinowm", "lewam"):
        raise ValueError(f"Unknown model.type={model_type!r} (jepa | dinowm | lewam)")

    history_size = int(cfg.wm.get("history_size", 1))
    # The policy regularizer needs context + num_future - 1 steps in each clip.
    policy_cfg = cfg.loss.get("policy", {})
    if policy_cfg.get("weight", 0.0):
        L_ctx = int(policy_cfg.get("context", 2))
        policy_steps = L_ctx + int(policy_cfg.get("num_future", 1)) - 1
        # A hindsight goal z_{t+1+G} sits at clip index L-1+G, so the clip needs L+G frames.
        g_max = int(policy_cfg.get("goal_offset_max") or policy_cfg.get("goal_offset", 0) or 0)
        # goal_frame_only loads that frame separately, so the clip stays short.
        dense_goal = str(policy_cfg.get("goal_source", "offset")) != "final"
        if g_max and dense_goal and not policy_goal_frame_only(cfg):
            policy_steps = max(policy_steps, L_ctx + g_max)
    else:
        policy_steps = 0
    # The goal-conditioned policy needs max(goal_offsets) + 1 steps in each clip.
    goal_cfg = cfg.loss.get("goal_policy", {})
    if goal_cfg.get("weight", 0.0):
        goal_steps = max(int(g) for g in goal_cfg.get("goal_offsets", [2])) + 1
    else:
        goal_steps = 0
    required_steps = max(history_size + 1, policy_steps, goal_steps)
    with open_dict(cfg):
        cfg.wm.history_size = history_size
        cfg.wm.num_preds = int(cfg.wm.get("num_preds", 1))
        current_steps = int(cfg.data.dataset.get("num_steps", required_steps))
        if current_steps < required_steps:
            cfg.data.dataset.num_steps = required_steps

    goal_frame = policy_goal_frame_only(cfg)
    if model_type == "lewam":
        # LeWAM's own samples: two history frames, the next frame, a goal frame and ten actions
        from lewam import LeWAMHDF5Dataset, lewam_dataset_kwargs

        dataset_cls = partial(LeWAMHDF5Dataset, **lewam_dataset_kwargs(cfg))
    elif policy_goal_source(cfg) == "final":
        dataset_cls = FinalGoalHDF5Dataset
    elif goal_frame:
        dataset_cls = partial(
            OffsetGoalHDF5Dataset,
            goal_offset=goal_frame,
            context=int(policy_cfg.get("context", 2)),
            clip_frames=policy_cfg.get("goal_clip_frames"),
        )
    else:
        dataset_cls = swm.data.HDF5Dataset
    train_set = dataset_cls(**cfg.data.dataset, transform=None)
    # Read only the physical pixel column; merged cached keys may not exist in HDF5.
    train_set._open()
    pixel_shape = train_set.h5_file["pixels"][0].shape
    pixel_hw = tuple(pixel_shape[:2]) if len(pixel_shape) >= 2 else ()
    img_size = None if pixel_hw == (cfg.img_size, cfg.img_size) else cfg.img_size
    transforms = []
    if img_size is not None:
        transforms.append(ResizeCompat(img_size, source="pixels", target="pixels"))

    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            transforms.append(get_column_normalizer(train_set, col, col))
            setattr(cfg.wm, f"{col}_dim", train_set.get_dim(col))

    transform = spt.data.transforms.Compose(*transforms)
    train_set.transform = transform

    eval_kwargs = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    if not eval_kwargs["name"].endswith("_train"):
        raise ValueError(
            f"cfg.data.dataset.name={eval_kwargs['name']!r} must end with "
            "'_train' so the held-out '_eval' split name can be derived"
        )
    eval_kwargs["name"] = eval_kwargs["name"][: -len("_train")] + "_eval"
    val_set = dataset_cls(**eval_kwargs, transform=transform)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = torch.utils.data.DataLoader(
        train_set,
        **cfg.loader,
        shuffle=True,
        drop_last=True,
        generator=rnd_gen,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        **cfg.loader,
        shuffle=False,
        drop_last=False,
    )
    data_module = spt.data.DataModule(train=train_loader, val=val_loader)

    if model_type in ("dinowm", "lewam"):
        # these models have their own losses; the loss block of the JEPA runs must be off
        extra = {
            "loss.inverse.weight": cfg.loss.inverse.weight,
            "loss.sigreg.weight": cfg.loss.sigreg.weight,
            "loss.policy.weight": policy_cfg.get("weight", 0.0),
            "loss.goal_policy.weight": goal_cfg.get("weight", 0.0),
            "loss.pldm.enabled": (cfg.loss.get("pldm") or {}).get("enabled", False),
        }
        if any(extra.values()):
            raise ValueError(f"model.type={model_type} does not use the JEPA loss block; got {extra}")
    if model_type == "dinowm":
        from dinowm import build_dinowm, dinowm_forward_step

        world_model = build_dinowm(cfg)
        forward_fn = partial(dinowm_forward_step, cfg=cfg)
    elif model_type == "lewam":
        # action flow-matching loss + next-latent loss (+ lewam.w_reg * SIGReg; 0 = "w/o SIGReg")
        from lewam import build_lewam, lewam_forward_step

        world_model = build_lewam(cfg)
        forward_fn = partial(lewam_forward_step, cfg=cfg)
    else:
        world_model = build_jepa_for_training(cfg, policy_cfg, goal_cfg)
        forward_fn = partial(forward_step, cfg=cfg)
    n_train = sum(p.numel() for p in world_model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in world_model.parameters())
    print(f"model.type={model_type}: {n_train:,} trainable / {n_all:,} parameters", flush=True)

    module_kwargs = {
        "model": world_model,
        "forward": forward_fn,
        "optim": {
            "model_opt": {
                "modules": "model",
                "optimizer": dict(cfg.optimizer),
                # Match the released paper code. stable-pretraining==0.1.6
                # derives max_steps from Trainer.estimated_stepping_batches and
                # warmup_steps as 1% of that value.
                "scheduler": "LinearWarmupCosineAnnealingLR",
                "interval": "epoch",
            }
        },
    }
    if cfg.loss.sigreg.weight or (model_type == "lewam" and float(cfg.lewam.w_reg) > 0):
        module_kwargs["sigreg"] = SIGReg(**cfg.loss.sigreg.kwargs)

    module = spt.Module(**module_kwargs)
    module._log_hyperparams = cfg.get("artifacts", {}).get(
        "log_lightning_hparams",
        False,
    )

    run_id = cfg.get("subdir") or ""
    run_root = get_runs_root()
    run_dir = run_root / run_id if run_id else run_root
    resume = bool(cfg.get("training", {}).get("resume", False))
    ckpt_path = run_dir / "checkpoints" / "last.ckpt"
    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
        raise FileExistsError(
            f"Refusing to reuse non-empty run directory: {run_dir}. "
            "Choose a new RUNS_ROOT/subdir, or set training.resume=true "
            "to intentionally continue its last.ckpt."
        )
    if resume and not ckpt_path.is_file():
        raise FileNotFoundError(
            f"training.resume=true but checkpoint is missing: {ckpt_path}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    if cfg.get("artifacts", {}).get("save_resolved_config", True):
        with open(run_dir / "config.yaml", "w") as f:
            OmegaConf.save(cfg, f)

    configure_external_callbacks(cfg.get("artifacts", {}).get("use_external_callbacks", False))

    lightning_dir = run_dir / "lightning" / "local"
    if lightning_dir.exists() and not resume:
        shutil.rmtree(lightning_dir)

    callbacks = [SchedulerConfigurationGuard()]
    if cfg.get("artifacts", {}).get("save_model_object", False):
        callbacks.append(
            ModelObjectCallBack(
                dirpath=run_dir,
                filename=cfg.output_model_name,
                epoch_interval=1,
            )
        )
    if cfg.get("validation_monitoring", {}).get("enabled", False):
        callbacks.append(
            ValidationEmbeddingStatsCallback(
                alpha=float(
                    cfg.validation_monitoring.get("probe_ridge_alpha", 1.0)
                )
            )
        )

    csv_logger = CSVLogger(save_dir=str(run_dir), name="lightning", version="local")
    logger = csv_logger
    if cfg.wandb.enabled:
        wandb_logger = WandbLogger(save_dir=str(run_dir), **cfg.wandb.config)
        if cfg.wandb.get("log_config", False):
            wandb_logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        logger = [csv_logger, wandb_logger]

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=callbacks,
        num_sanity_val_steps=1,
        default_root_dir=str(run_dir),
        logger=logger,
        enable_checkpointing=False,
    )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=ckpt_path,
        compile=bool(cfg.get("compile", {}).get("enabled", False)),
    )
    manager()

    barrier = getattr(manager._trainer.strategy, "barrier", None)
    if barrier is not None:
        barrier("save_embeddings_start")
    if manager._trainer.is_global_zero:
        if model_type in ("jepa", "lewam"):
            save_embeddings(
                manager.instantiated_module.model,
                val_set,
                run_dir / "final_embeddings.pt",
                batch_size=int(cfg.loader.batch_size),
                max_items=cfg.get("artifacts", {}).get("embedding_subset_size"),
            )
        else:
            # DINO-WM latents are 256 x 384 patch features per frame (about 3 GB for the
            # 4096 clips the JEPA runs save): write only the marker that training finished.
            torch.save({"skipped": f"model.type={model_type}: patch latents not saved"},
                       run_dir / "final_embeddings.pt")
    if barrier is not None:
        barrier("save_embeddings_end")


def build_jepa_for_training(cfg, policy_cfg, goal_cfg):
    encoder = spt.backbone.utils.vit_hf(
        cfg.encoder_scale,
        patch_size=cfg.patch_size,
        image_size=cfg.img_size,
        pretrained=False,
        use_mask_token=False,
    )
    hidden_dim = encoder.config.hidden_size
    embed_dim = cfg.wm.get("embed_dim", hidden_dim)
    effective_act_dim = cfg.data.dataset.frameskip * cfg.wm.action_dim

    policy_model = None
    if policy_cfg.get("weight", 0.0):
        policy_model = PolicyModel(
            embed_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=policy_cfg.get("hidden_dim", 256),
            use_action=bool(policy_cfg.get("use_action", True)),
            num_future=int(policy_cfg.get("num_future", 1)),
            context=int(policy_cfg.get("context", 2)),
            arch=policy_cfg.get("arch", "mlp"),
            depth=int(policy_cfg.get("depth", 2)),
            input=policy_cfg.get("input", "endpoints"),
            use_goal=policy_goal_source(cfg) != "none",
        )

    goal_policy = None
    if goal_cfg.get("weight", 0.0):
        goal_policy = torch.nn.ModuleDict(
            {
                str(int(G)): GoalConditionedPolicy(
                    embed_dim=embed_dim,
                    action_dim=effective_act_dim,
                    hidden_dim=goal_cfg.get("hidden_dim", 256),
                    num_actions=int(goal_cfg.get("num_actions", 1)),
                )
                for G in sorted({int(g) for g in goal_cfg.get("goal_offsets", [2])})
            }
        )

    world_model = JEPA(
        encoder=encoder,
        predictor=ARPredictor(
            num_frames=cfg.wm.history_size,
            input_dim=embed_dim,
            hidden_dim=hidden_dim,
            output_dim=hidden_dim,
            **cfg.predictor,
        ),
        action_encoder=Embedder(input_dim=effective_act_dim, emb_dim=embed_dim),
        projector=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        pred_proj=MLP(
            input_dim=hidden_dim,
            output_dim=embed_dim,
            hidden_dim=2048,
            norm_fn=torch.nn.BatchNorm1d,
        ),
        inverse_model=InverseModel(
            embed_dim=embed_dim,
            action_dim=effective_act_dim,
            hidden_dim=cfg.inverse.get("hidden_dim", 256),
        ),
        policy_model=policy_model,
        goal_policy=goal_policy,
    )

    return world_model


if __name__ == "__main__":
    run()
