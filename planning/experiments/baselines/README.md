# PLDM, DINO-WM and LeWAM baselines in the h1 (SMWM) setting

**Status since 2026-12-06:** the project's baselines are LeWM, SMWM and LeWAM without SIGReg only.
PLDM and DINO-WM are no longer run and do not go into the tables. Their ports, their configs and
their eight seed-0 results (TwoRoom, Push-T, Cube, Reacher-Random; `baseline_evals_20261128.csv`)
stay here as a record. `configs/runs.tsv` still lists their runs, so `submit_baselines.sh` needs
`--only` to leave them out; `make_handover.py` no longer plans them.

External baselines trained with the same data, training parameters and planning evaluation as
the paper's SMWM / LeWM / policy runs (h1: history 1, batch 256, AdamW lr 1e-4, weight decay 1e-3,
1 % warm-up + cosine, 10 epochs, bf16, 224 px, frameskip 5, one-step clips).

| method | model | anti-collapse | source |
|---|---|---|---|
| PLDM (Sobal et al., 2025) | the JEPA of SMWM / LeWM (ViT-Tiny, BN projector, AdaLN predictor) | VCReg on the batch (std 18, cov 12) + temporal std (0.7) + temporal smoothness (0.2); IDM weight 0 | `loss.pldm` in `train.py`, `pldm_regularizer` in `module.py` |
| DINO-WM (Zhou et al., 2025) | frozen DINOv2 ViT-S/14 patch features (16 x 16 x 384) + frame-causal ViT predictor (depth 6, 16 heads, MLP 2048), action embedding of 10 channels appended to every patch | none needed (frozen encoder) | `dinowm.py`, `model.type: dinowm` |
| LeWAM without SIGReg (Fu et al., 2026) | LeWAM's own model: ResNet-18 encoder (GroupNorm, 202 px crop, 32 keypoints), Mixture-of-Transformers with a dynamics branch and a goal-conditioned flow policy, two-frame history | the action loss of the policy branch only (`lewam.w_reg: 0`, the paper's "w/o SIGReg" ablation) | `lewam.py`, `model.type: lewam` (section below) |

The PLDM and DINO-WM ports follow stable-worldmodel's implementations behind the numbers of the LeWM paper
(galilai-group/stable-worldmodel at 21446f1e: `wm/pldm`, `wm/loss.py`, `wm/prejepa`,
`scripts/train/config/{pldm,prejepa}.yaml`); only the training parameters are ours. DINO-WM sees
pixels and actions only, like our models (no proprioception). Planning: the paper's CEM (300
samples, top 30, horizon 5 blocks of 5 steps, receding horizon 5) with the same tasks (100 held-out
start / goal pairs 25 steps apart, budget 50, task seed per environment) and the same CEM seeds;
DINO-WM's cost is the MSE between the predicted and the goal patch features of the last step.

## Files
- `templates/<prefix>_sigreg_seed0.yaml`: the saved configs of the paper's LeWM seed-0 runs
  (DelftBlue `/scratch/$USER/smwm-runs`), the starting point of every baseline config.
- `make_configs.py`: writes `configs/<prefix>_<pldm|dinowm|lewam_nosigreg>_seed<S>.yaml` and
  `configs/runs.tsv`; checks that each config differs from its template only in the method and seed
  fields (LeWAM: also the data keys, it reads frames and actions only).
- `test_lewam_port.py`: CPU checks of the LeWAM port on a dataset file (see the LeWAM section).
- `train_eval_daic.sbatch`: one run on DAIC (train, then the evaluations it is given; by default CEM
  at 30 / 10 / 5 iterations).
- `submit_baselines.sh`: freezes the code into `$B/code/<timestamp>` and submits `runs.tsv`, each run
  with the evaluation labels of `run_baseline.sh` that have no result yet.
- `smoke_daic.sbatch`: 200-step throughput test and a 10-task end-to-end check on TwoRoom.
- `collect_baselines.py`: success rates and planning times of the runs in `runs.tsv` as CSV (method,
  dataset and seed as in `runs.tsv`); run folders not in `runs.tsv` and unreadable results are named on
  stderr, an empty or wrong `--evals` folder exits with an error.
- `run_baseline.sh`: the job without anything of our two clusters (train one run, then the three CEM
  evaluations of a baseline or the 15 evaluations of our model); for running the baselines elsewhere.
  With `STAGE`, each attempt copies the data into a folder of its own and removes it after training.
- `HANDOVER.md`, `make_handover.py`, `handover/`: what a second person needs to run the remaining
  baselines (run list with tiers and GPU hours, package lists of both environments, data fingerprints);
  `data_fingerprint.py` prints the fingerprint of a data file. Of several evaluations of one run and
  label, `make_handover.py` uses the first job's (as the paper's tables do) and names differing ones on stderr.

`configs/runs.tsv` does not list LeWAM with SIGReg (the five seed-0 configs `*_lewam_seed0.yaml` of the
control that was cancelled on 2026-11-30 are kept as files only), so `submit_baselines.sh` cannot start it.
PointMaze-Large and Puzzle configs for PLDM, DINO-WM, LeWAM without SIGReg, SMWM and LeWM were added on
2026-12-01 (`make_configs.py --datasets pointmaze_large puzzle`); none of them has been trained.

## DAIC layout (`B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines`)
- `envs/smwm-py312-torch251-cu121`: training env, a package-for-package copy of DelftBlue's
  `/scratch/$USER/envs/smwm-eval-py312-torch251-cu121`.
- `envs/smwm-evalenv-py312-torch260-cu118`: eval env, a copy of DelftBlue's
  `~/conda-envs/biased-dreams-dreamer` (torch 2.6.0+cu118, mujoco 3.3.0, dm_control 1.0.28,
  pymunk 7.3.0), which produced every success rate of the paper.
- `env.sh`: keeps every cache off the 5 MB cluster home. `cache/hf` holds `facebook/dinov2-small`.
- `repo/`: the synced `planning/` plus `BASE_COMMIT` and `PATCH_vs_BASE.diff` (uncommitted changes
  and new files); `code/<timestamp>/`: frozen copies used by submitted jobs.
- `runs/<run>` (checkpoints, logs), `runs/<run>.provenance`, `evals/<env>/<run>/job_<id>/<label>`.
- Data: `/tudelft.net/staff-umbrella/mscworldmodels/smwm-data` (TwoRoom, Push-T, Cube and
  Reacher-Random checked identical to DelftBlue's files on 2026-11-23).

## OGBench Scene (the "more realistic task", chosen 2026-11-24)
Harder 3D manipulation with the Cube robot: one cube, a drawer, a window and two lock buttons. Data:
stable-worldmodel's Lance dataset (Hugging Face `galilai-group/ogb_scene_single`, 37.6 GB, 10k expert
episodes from `scripts/data/collect_scene.py`), converted by `planning/scripts/convert_scene_lance.py`
to the LeWM h5 layout (Blosc-zstd pixels as `cube_single_expert.h5`) and split 90 / 10 by episode
with `make_episode_splits.py`'s seed (`prepare_scene_daic.sbatch`). The Lance file stores every field as a
list of float32 and the frames as JPEG; the converter writes each field back with the env's native type (button
states and target indices int64, flags bool, length-1 vectors (N, 1) float64, the action float32), since the
eval passes the button states to `set_state`, where the env indexes `np.eye` with them; the drawer and window
positions are stored as scalars because the eval passes them as targets (see the comments in the script).
The Scene env code is identical in
stable-worldmodel 0.0.6 and in the version that collected the data. Eval config
`config/eval/env/ogbscene.yaml`: Cube's protocol (goal 25 steps ahead, budget 50, 100 held-out tasks),
start = qpos / qvel + button states, goal = cube pose, button states, drawer and window positions 25
steps later; success = every object at its target and, since 2026-12-04, the end effector within 4 cm
of its position in the goal row (LeWAM's rule, `planning/scene_env.py`; with the objects alone 44 of the
100 tasks are solved at the start). Task seed 46025, CEM seed 56025 + training seed.
The runs planned there: SMWM (`scene_inverse_lambda_1`), LeWM (`scene_sigreg`), LeWAM without
SIGReg, and ours with the four head inputs of the paper's ablation
(`scene_policy_mlp_c2k1_noact_goalfinal` = the paper's model, `scene_policy_mlp_c2k1_noact`,
`..._delta`, `..._delta_goalfinal`; 15 evals each with `run_baseline.sh`, including warm-start and the
head alone). Since 2026-12-04 our Scene runs are on the collaborator's account too. Each config is the
paper's Cube config of that method with the dataset swapped (`make_configs.py --datasets scene
--methods inverse sigreg policy_goal pldm dinowm`; our other three head inputs from
`experiments/scene/make_configs.py`). PLDM and DINO-WM configs for Scene exist too and are no longer
run. The regularizer weight stays Cube's (1), not tuned.
Reference point: LeWAM (arXiv 2610.12818, Figure 6: start sampled from an offline trajectory, goal 25
steps ahead, 50 actions, 3 seeds x 50 episodes; data collected the same way, 10,024 episodes x 200 steps)
reports on Scene LeWM + CEM 50.2, DINO-WM 48.7, LeWM + IDM 60.7 and LeWAM 97.3, under its own training
settings. (Its Table 5, a goal-horizon sweep from fixed starts, gives LeWM + CEM 44.7 +- 13.0 at 25 steps.)

## LeWAM without SIGReg (added 2026-11-28)
LeWAM (Fu, Siebert, Halicki, Balestriero, arXiv 2610.12818) trains a JEPA world model and a
goal-conditioned policy end to end, with SIGReg. Its ablation without SIGReg (Table 7 of the paper) is
the closest published model to ours: action supervision as the only anti-collapse term. The baseline is
that ablation, on our data, with our training parameters, planned with our CEM.

- **Model and losses: the authors' release**, github.com/MinghaoFu/lewam at 83c47030 (MIT). `lewam.py`
  holds its `models/{lewam,encoders,module}.py` line for line (a script diffed them: two lines differ,
  both for bfloat16 autocast, under which the release as it is fails on torch 2.5: the attention mask
  is cast to the queries' dtype and the token buffer takes the parameters' dtype; neither changes
  anything in float32) and its training step and sample definition rewritten for our loop. Values = the release's `configs/train/{base,gr}.yaml`, equal to the `lewam_config.json` of
  its released Push-T checkpoint: ResNet-18 "dp" encoder, latent 192, MoT width 192 / 4 heads / 4 blocks,
  flow action head with a 10-step chunk, MSE state head one frameskip ahead, history 2 frames 5 steps
  apart, goal sampled 1-10 frameskips ahead with its normalized horizon, loss = action flow-matching
  loss + next-latent MSE, no detached target. `lewam.w_reg` is the SIGReg weight (release: 0.04);
  `lewam_nosigreg` sets 0. Size: 15,962,402 parameters with 2-D actions, exactly the released checkpoint
  (the paper's "about 16.9 M" corresponds to a flow state head, which the release does not use).
- **Ours (the training parameters):** the same train / held-out h5 files, AdamW lr 1e-4 / weight decay
  1e-3, 1 % warm-up + cosine per step, 10 epochs, batch 256, bf16, gradient clip 1, last-epoch
  checkpoint. The release trains 50 epochs at batch 128 (about 10 times the optimizer steps), lr 1.5e-4,
  weight decay 1e-4, fp32, and keeps the checkpoint with the lowest validation action loss; the
  paper's ablation table uses epoch-30 checkpoints. An epoch here is one pass over LeWAM's decision
  points (every frame at least 5 frames before the episode end): 2-5 % more samples than the clips of
  the other runs (TwoRoom 783,678, Push-T 2,018,244, Cube and both Reacher sets 1,764,000).
- **Planning:** our CEM, unchanged (same tasks, seeds, 300 samples, 30 / 10 / 5 iterations). Each
  candidate is imagined with the release's dynamics rollout: one step per block of 5 actions from the
  two-frame history (frames 5 env steps apart; at the reset the missing older frame is masked as in the
  release), cost = the release's goal cost at the end of the 5-block plan. LeWAM's own planners
  (gradient planning from policy samples, best-of-K, its CEM around policy rollouts) and the direct
  policy are not ported, so the numbers are not comparable with the paper's "planning" column.
- **Checks** (`test_lewam_port.py`, run on all five datasets on 2026-11-28): parameter count; samples
  against direct h5 reads (history and padding at the episode start, next frame, goal frame and horizon,
  action chunk and mask at the episode end); the training step, in float32 and under bfloat16 autocast
  (added after the first jobs failed there; the two agree); the next latent used for planning
  equals the one of the training pass and does not depend on goal, horizon or noise; `get_cost` equals
  a hand-written rollout, and wrong readings of history spacing, padding or action order would change
  it at least 100 times more than the agreement.
- Run names `<dataset>_lewam_nosigreg_seed<S>` (`make_configs.py --methods lewam_nosigreg`; `lewam`
  writes the full model with SIGReg 0.04, not run).
- **Where it ran:** DelftBlue, with `train_eval_delftblue.sbatch` (workspace `/scratch/$USER/baselines`,
  same layout as DAIC's; `submit_baselines.sh --cluster delftblue`). Two faults of the first jobs were
  fixed on 2026-11-28 and the runs resumed from their epoch checkpoints: the bfloat16 dtype error named
  above, and a list-indexed h5py read in `LeWAMHDF5Dataset` that made a sample cost 48 ms instead of 6
  (1.4-1.8 s per step; 0.33-0.39 s after the fix). TwoRoom seed 0 trained its first 4 epochs on DAIC.
- **Results** (2026-11-30; 5 seeds, mean +- sample std; `baseline_evals_delftblue_20261130.csv`,
  training diagnostics of every run in `lewam_nosigreg_train_diag_20261130.csv`):

| dataset | CEM 30 | CEM 10 | CEM 5 | latent std per dim. | effective rank (logged) | collapsed seeds |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| TwoRoom | 98.6 ± 1.1 | 99.0 ± 0.7 | 98.8 ± 0.8 | 0.09-0.11 | 6.5-7.7 | 0 / 5 |
| Push-T | 69.0 ± 5.8 | 66.6 ± 4.9 | 55.0 ± 4.9 | 0.18-0.21 | 32.3-39.5 | 0 / 5 |
| Cube | 85.8 ± 2.9 | 86.0 ± 1.6 | 84.6 ± 0.5 | 0.24-0.25 | 21.3-23.9 | 0 / 5 |
| Reacher-PD | 24.2 ± 3.7 | 18.8 ± 1.8 | 17.4 ± 4.0 | 0.08-0.12 | 5.3-6.0 | 0 / 5 |
| Reacher-Random | 13.8 ± 1.1 | 8.6 ± 2.2 | 9.4 ± 3.1 | 0.0005-0.0010 | 69.1-135.0 | 5 / 5 |

  Collapsed = final held-out latent std per dimension below 0.01 (the logged effective rank of such a
  run is rounding noise). Planning takes about 300-345 s per call of 100 tasks at 30 CEM iterations on
  an A100 (the paper's models: 95 s). One setting only: 10 epochs, the release's loss weights.

## Notes
- Jobs avoid the RTX Pro 6000 nodes (gpu36-56): Blackwell needs a newer torch than the paper's envs.
- Jobs put `daic_pyhooks/` on PYTHONPATH: Lightning moves each checkpoint from the node-local TMPDIR
  onto the share, and across file systems the move ends in a chmod that the share refuses; the hook
  ignores that error. TMPDIR must stay node-local: on the share the Unix socket paths of
  multiprocessing get too long.
- Every path (envs, code, data, runs) is on the Kerberos share: a job loses it when the ticket of the
  login expires (10 h), see `smoke_scene_daic.sbatch` / `prepare_scene_daic.sbatch` for short jobs.
- `smoke_scene_daic.sbatch`: Scene checks after the conversion (random-policy eval of `ogbscene.yaml`,
  3-batch training and a small CEM eval per method).
