# Baseline runs: handover

Everything a second person needs to run the remaining baseline experiments of the project on another
cluster. One run = train one model for 10 epochs on one dataset, then evaluate it by planning with CEM
at 30, 10 and 5 iterations. Each run needs one GPU.

- **To do:** 92 runs, about 772 GPU hours: `handover/runs_todo.tsv` (written by `make_handover.py`).
- **Done already:** `handover/runs_done.tsv` (8 runs, with their success rates) and, outside this plan,
  LeWAM without SIGReg on the paper's five datasets (5 seeds each, `baseline_evals_delftblue_20261130.csv`).
- **Not part of this:** our own method (policy regularization) and its ablations, OGBench Scene (its
  success rule is not settled), LeWAM with SIGReg.
- **Tested:** `run_baseline.sh` ran through the short test of section 4 on 2026-12-01 (DelftBlue job
  1555776, `puzzle_pldm_seed0`: data staging, 10 epochs of 20 batches, checkpoint, one CEM evaluation
  on 10 tasks). The 50 PointMaze-Large / Puzzle baseline configs have not been trained beyond that,
  and DINO-WM has only been run on our second cluster (DAIC), with the same code.

## 1. What to run

Five methods, seven tasks, five seeds (0 to 4). SMWM and LeWM are the paper's two reference methods;
PLDM, DINO-WM and LeWAM without SIGReg are external baselines ported into this code (see `README.md`).

| method | TwoRoom | Push-T | Cube | Reacher-Random | Reacher-PD | PointMaze-Large | Puzzle |
|---|---|---|---|---|---|---|---|
| PLDM | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| DINO-WM | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| LeWAM without SIGReg | done | done | done | done | done | seeds 0-4 | seeds 0-4 |
| SMWM | done | done | done | done | done | seeds 0-4 | seeds 0-4 |
| LeWM | done | done | done | done | done | seeds 0-4 | seeds 0-4 |

Order (`tier` column of `runs_todo.tsv`):

| tier | what | runs | GPU hours | cumulative |
|---|---|---:|---:|---:|
| 1 | seed 0 of every cell that has no result yet | 12 | 94 | 94 |
| 2 | seeds 1 and 2: three seeds everywhere | 40 | 339 | 433 |
| 3 | seeds 3 and 4: five seeds everywhere | 40 | 339 | 772 |

GPU hours of one run (training plus the three evaluations):

| method | TwoRoom | Push-T | Cube | Reacher-Random | Reacher-PD | PointMaze-Large | Puzzle |
|---|---:|---:|---:|---:|---:|---:|---:|
| PLDM | 2.6 | 6.9 | 8.4 | 8.1 | ~7.5 | ~3.5 | ~8.4 |
| DINO-WM | 7.7 | ~15 | ~13 | ~14 | ~13.5 | ~9 | ~13 |
| LeWAM without SIGReg | 3.6 | 7.7 | 10.1 | 7.8 | 7.4 | ~4.5 | ~10 |
| SMWM, LeWM | | | 8.6-9.0 | | | ~3.5 | ~8.8 |

Numbers without `~` are durations of finished jobs (PLDM and DINO-WM on an A40, LeWAM, SMWM and LeWM
on an A100). Numbers with `~` are scaled from the number of training clips, or, for DINO-WM outside
TwoRoom, put together from runs that were interrupted and resumed. About 3.8 h of every DINO-WM run
are the evaluations: its planner is 30 to 40 times slower than the others'. Add 10 to 15 % for failed
starts and reruns.

## 2. Setup

### Code
The repository at the commit that contains this file; everything needed is under `planning/`.
`planning/train.py` trains, `planning/eval.py` evaluates, `planning/lewam.py` and `planning/dinowm.py`
are the two ported models, PLDM is a loss in `train.py` / `module.py`.

### Two Python environments
The success rates of the paper were produced with one environment for training and another for
evaluation, and every baseline run so far used copies of the same two. Package lists:

- `handover/requirements_train_env.txt`: Python 3.12.8, torch 2.5.1+cu121, lightning 2.6.6,
  stable-pretraining 0.1.6, stable-worldmodel 0.0.6, transformers 5.12.1.
- `handover/requirements_eval_env.txt`: torch 2.6.0+cu118, mujoco 3.3.0, ogbench 1.2.1, gymnasium 1.3.0,
  pymunk 7.3.0, stable-worldmodel 0.0.6.

Both were built with `uv` / pip; the torch wheels come from `https://download.pytorch.org/whl/cu121`
and `.../cu118`. `stable-worldmodel` must be 0.0.6: every result was produced with it and other versions are untested.
The evaluation renders with MuJoCo through EGL (`MUJOCO_GL=egl`), so it needs a GPU node too.

### Data
Fourteen files, all in one folder (`DATA`). `runs_todo.tsv` names the three files a run reads: the
training file, the held-out file used for validation during training, and the held-out file the
planning tasks are drawn from (for Reacher-PD the last one is `reacher_eval.h5`).

| dataset | files | size | where it comes from |
|---|---|---:|---|
| TwoRoom | `tworoom_{train,eval}.h5` | 4.5 + 0.5 GB | LeWM's release (Hugging Face collection `quentinll/lewm`), split 90 / 10 by episode with `planning/scripts/make_episode_splits.py` (seed 3072) |
| Push-T | `pusht_expert_{train,eval}.h5` | 22.8 + 2.5 GB | same |
| Cube | `cube_single_expert_{train,eval}.h5` | 41.2 + 4.6 GB | same |
| Reacher-Random | `reacher_{train,eval}.h5` | 31.5 + 3.5 GB | same |
| Reacher-PD | `reacher_mix_{train,eval}.h5` | 89.0 + 10.0 GB | generated by us (`planning/scripts/generate_reacher_expert.py`): copy our files |
| PointMaze-Large | `pointmaze_large_{train,eval}.h5` | 8.1 + 0.8 GB | OGBench's `pointmaze-large-navigate-v0` states, rendered by `planning/scripts/convert_pointmaze_ogbench.py` (`experiments/pointmaze/README.md`) |
| Puzzle | `puzzle_expert_{train,eval}.h5` | 48.0 + 5.3 GB | Hugging Face `LeWAM/lewam-puzzle`, split by `experiments/puzzle/split_puzzle.py` (`experiments/puzzle/README.md`) |

Copying our files is the safe way. To check a copy or a rebuilt file:

```bash
python planning/experiments/baselines/data_fingerprint.py $DATA/*.h5
```

and compare with `handover/data_fingerprints.tsv`: episodes, rows and the three hashes (episode
lengths, actions cast to float32, three frames) must be equal. The file size may differ when a file
was written with another compression. A rebuilt PointMaze file can differ in single pixels by 1 of 255
(two GPUs do not render bit-identically), which changes its frame hash.

### DINOv2 weights
DINO-WM loads `facebook/dinov2-small` through `transformers`. On a cluster whose compute nodes have no
internet, download it once on a login node into the Hugging Face cache and run the jobs with
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and `HF_HOME` pointing to that cache.

## 3. Running one baseline

`run_baseline.sh` trains and evaluates one run and assumes no scheduler:

```bash
export DATA=/path/to/data OUT=/path/to/output
export TRAIN_PY=/path/to/train-env/bin/python EVAL_PY=/path/to/eval-env/bin/python
bash planning/experiments/baselines/run_baseline.sh pusht_pldm_seed0
```

Optional: `NUM_WORKERS` (default 8), `STAGE` (a node-local folder; the run's data files are copied
there for training, which matters on a slow shared file system), `JOB_ID`, and `TRAIN_OVERRIDES` for a
short test of the whole chain (section 4). It writes

- `$OUT/runs/<run>/`: `config.yaml`, `checkpoints/last.ckpt`, `final_embeddings.pt`,
  `lightning/local/metrics.csv` (about 200 MB per run);
- `$OUT/evals/<env>/<run>/job_<id>/<label>/`: `metrics.json` (the success rate), `timing.txt`,
  `eval.log`, for `<label>` = `cem30`, `cem10`, `cem5`.

A run that was cut off is resumed from `last.ckpt` by calling the script again; a run that finished
training is only evaluated; single evaluations can be repeated by naming them
(`run_baseline.sh <run> "cem30:solver.n_steps=30"`). With Slurm, a wrapper of this form is enough:

```bash
#!/bin/bash
#SBATCH --gres=gpu:1 --cpus-per-task=12 --mem=96G --time=24:00:00
bash planning/experiments/baselines/run_baseline.sh "$1"
```

`train_eval_delftblue.sbatch` and `train_eval_daic.sbatch` are the same logic for our two clusters.

### Protocol (fixed in the script, do not change)
100 held-out tasks per evaluation; the goal is the frame 25 steps after the start, the budget is 50
steps; CEM with 300 samples, top 30, horizon of 5 blocks of 5 steps, replanning every 25 steps.
Task seed per environment and CEM seed = base + training seed: TwoRoom 42025 / 52025, Reacher
43025 / 53025, Push-T 44025 / 54025, Cube 45025 / 55025, PointMaze-Large 47025 / 57025, Puzzle
48025 / 58025. Training: 10 epochs, batch 256, AdamW (lr 1e-4, weight decay 1e-3), 1 % warm-up and
cosine decay, bf16, gradient clipping 1.0, 224 px, frameskip 5. `eval.py` refuses a model that was not
trained for exactly these 10 epochs.

## 4. Check the setup first

A test of the whole chain in under an hour (10 short epochs, then one small evaluation; the numbers
mean nothing, every step must run):

```bash
OUT=/path/to/test-output TRAIN_OVERRIDES="+trainer.limit_train_batches=20 trainer.val_check_interval=20 trainer.limit_val_batches=2" \
  bash planning/experiments/baselines/run_baseline.sh tworoom_pldm_seed0 "cem3:solver.n_steps=3 eval.num_eval=10"
```

Use a separate `OUT` for it, so that the test model is not taken for a finished run. Then, before
tier 1, repeat one finished run and compare:

| run | hours | CEM 30 / 10 / 5 that we obtained |
|---|---:|---|
| `pusht_pldm_seed0` | 6.9 | 73 / 69 / 60 |
| `tworoom_pldm_seed0` | 2.6 | 99 / 98 / 99 (quick, but TwoRoom is saturated and says little) |

The seeds are fixed, so the numbers should come out close; how close across GPU types and driver
versions has not been measured. A difference of more than a few points on Push-T means the setup
differs (data, package versions, evaluation environment). `test_lewam_port.py <dataset file>` runs CPU
checks of the LeWAM port (parameter count 15,962,402 for 2-D actions, training step in bf16, planning
equal to training dynamics).

## 5. Hardware

- One GPU per run. All baselines were trained and evaluated at batch 256 in bf16 on 48 GB cards
  (A40, L40) and on an 80 GB A100. The peak GPU memory was not recorded: an 80 GB A100 is safe, a
  40 GB card is untested, and a 9.5 GiB slice is too small for batch 256.
- An A40 trains about as fast as an A100 here (data loading is the limit), but plans 1.3 to 1.8 times
  slower (measured on PLDM and on our own model).
- 8 to 12 CPU cores per run for the data loader; our jobs used 36 to 46 GB of RAM with 12 workers.

## 6. Known behaviour, not bugs

- LeWAM without SIGReg collapses on Reacher-Random (latent standard deviation about 0.001, success
  near 10 %) in all five seeds, and reaches only about 24 % on Reacher-PD. Our own model without a
  near goal collapses on Reacher-Random as well.
- The logged effective rank of a collapsed model is high (bf16 rounding noise); read the latent
  standard deviation instead.
- The first validation losses of a run are large and noisy.
- `wandb` runs offline by default (`WANDB_MODE=offline`).

## 7. What to send back

For every run: the folder `$OUT/evals/<env>/<run>/` (small) and from `$OUT/runs/<run>/` the files
`config.yaml` and `lightning/local/metrics.csv`; `last.ckpt` only if disk and transfer allow (about
200 MB per run). A table of all success rates:

```bash
python3 planning/experiments/baselines/collect_baselines.py --evals $OUT/evals > baseline_evals.csv
```

Please note the GPU type of every job: planning times are compared across methods.
