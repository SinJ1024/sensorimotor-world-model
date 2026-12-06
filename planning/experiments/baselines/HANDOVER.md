# Baseline runs and our model on Scene: handover

Everything a second person needs to run the remaining baseline experiments of the project, and our
own model on OGBench Scene, on another cluster or account. One run = train one model for 10 epochs on
one dataset, then evaluate it by planning with CEM: at 30, 10 and 5 iterations for a baseline, 15
evaluations for a run of our model (section 3). Each run needs one GPU.

- **To do:** 65 runs, about 590 GPU hours: `handover/runs_todo.tsv` (written by `make_handover.py`).
  45 runs (about 335 h) are baselines and 20 runs (about 256 h) are our model on Scene.
- **Changed on 2026-12-06 (tag `baselines-v3`):** PLDM and DINO-WM are no longer part of the plan.
  The project compares against three baselines only: LeWAM without SIGReg, SMWM and LeWM. The 72
  PLDM and DINO-WM runs are removed from the list; the other 65 runs are the ones of the earlier
  list. This tag changes the list and this text, not the code or the configs, so runs done with
  `baselines-v2` stay valid. If you have already done PLDM or DINO-WM runs, please send what you
  have; nothing has to be redone. Fewer data files are needed now (section 2), and the check of
  section 4 repeats a LeWAM run instead of a PLDM run.
- **Done already:** none of the 65 runs (`handover/runs_done.tsv` lists the runs of the plan that
  have results). On the paper's five datasets, which are outside this plan, the three baselines have
  five seeds each: SMWM and LeWM in the paper, LeWAM without SIGReg in
  `baseline_evals_delftblue_20261130.csv`.
- **Not part of this:** our model on the seven other tasks (we run it), LeWAM with SIGReg, PLDM and
  DINO-WM.
- **Tested:** `run_baseline.sh` ran through the short test of section 4 on 2026-12-01 (DelftBlue job
  1555776: data staging, 10 epochs of 20 batches, checkpoint, one CEM evaluation on 10 tasks). That
  test used the config `puzzle_pldm_seed0`, which has the model and the data loading of SMWM and
  LeWM and another loss. None of the 30 PointMaze-Large / Puzzle configs of the three baselines has
  been trained, and LeWAM without SIGReg has been trained on the paper's five datasets only. Of
  the Scene configs, `scene_sigreg_seed0` and `scene_policy_mlp_c2k1_noact_goalfinal_seed0` went
  through a short smoke test on our second cluster (2026-11-28, under the earlier success
  rule). Scene's end-effector success rule was added on 2026-12-04 (section 3). Its first version
  stopped every Scene evaluation with an error, because it read the end-effector site before OGBench
  builds the MuJoCo model (at the first reset). This is fixed in this tag, and the Scene task check of
  section 4 passed on a 3-episode Scene file (2026-12-04, with the evaluation environment, including
  the evaluation through `eval.py`). The 20 Scene configs of our model are equal to the configs of our
  paper's Cube runs of the same head input and seed, except the data name, the run names, the
  environment label and the Hydra header. They have not been trained yet.

## 1. What to run

Three baselines on three tasks and our model on Scene, five seeds each (0 to 4). SMWM and LeWM are the
paper's two reference methods; LeWAM without SIGReg is an external baseline ported into this code
(see `README.md`). On the paper's five datasets (TwoRoom, Push-T, Cube, Reacher-Random, Reacher-PD)
the three baselines have their five seeds already. Our model is the world model with the policy head
as its regularizer, with the four head inputs of the paper's ablation: endpoint input with goal (the
paper's model, method `policy_goal` in `configs/runs.tsv`), endpoint input without goal (`policy`),
displacement input (`policy_delta`) and displacement input with goal (`policy_delta_goal`).

| method | PointMaze-Large | Puzzle | Scene |
|---|---|---|---|
| LeWAM without SIGReg | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| SMWM | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| LeWM | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| Ours, each of the four head inputs | by us | by us | seeds 0-4 |

Order (`tier` column of `runs_todo.tsv`):

| tier | what | runs | GPU hours | cumulative |
|---|---|---:|---:|---:|
| 1 | seed 0 of every cell | 13 | 118 | 118 |
| 2 | seeds 1 and 2: three seeds everywhere | 26 | 236 | 355 |
| 3 | seeds 3 and 4: five seeds everywhere | 26 | 236 | 591 |

GPU hours of one run (training plus its evaluations). All are estimates, since no run of the plan
has been done:

| method | PointMaze-Large | Puzzle | Scene |
|---|---:|---:|---:|
| LeWAM without SIGReg | ~4.5 | ~10 | ~10 |
| SMWM, LeWM | ~3.5 | ~8.8 | ~8.8 |
| Ours: endpoint / displacement input | | | ~9.9 / ~9.6 |
| Ours: endpoint / displacement input with goal | | | ~16.5 / ~15.3 |

The hours of PointMaze-Large and Puzzle are scaled from the number of training clips. Scene has
Cube's arm, actions and number of frames, so its hours are those of our finished Cube jobs on an
A100: 10.1 h for LeWAM without SIGReg, 8.6 to 9.0 h for SMWM and LeWM, and for our model the Cube
jobs of the same head input (the runs with goal read one more frame per clip, the goal, and train
slower). Scene's files are three times larger per frame, so Scene runs may take longer where reading
the data is the limit, and a run with goal can come close to a 24 h wall time: call the script again
and it resumes (section 3). Add 10 to 15 % for failed starts and reruns.

## 2. Setup

### Code
The repository at the commit that contains this file; everything needed is under `planning/`.
`planning/train.py` trains, `planning/eval.py` evaluates, `planning/lewam.py` is the ported LeWAM
model. SMWM, LeWM and our model share one encoder and predictor and differ in the loss (`train.py`,
`module.py`).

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
Eight files, all in one folder (`DATA`): the six files of the three tasks, and the two Push-T files
for the check of section 4. `runs_todo.tsv` names the three files a run reads: the training file,
the held-out file used for validation during training, and the held-out file the planning tasks are
drawn from.

| dataset | files | size | where it comes from |
|---|---|---:|---|
| PointMaze-Large | `pointmaze_large_{train,eval}.h5` | 8.1 + 0.8 GB | OGBench's `pointmaze-large-navigate-v0` states, rendered by `planning/scripts/convert_pointmaze_ogbench.py` (`experiments/pointmaze/README.md`) |
| Puzzle | `puzzle_expert_{train,eval}.h5` | 48.0 + 5.3 GB | Hugging Face `LeWAM/lewam-puzzle`, split by `experiments/puzzle/split_puzzle.py` (`experiments/puzzle/README.md`) |
| Scene | `scene_single_expert_{train,eval}.h5` | 128.1 + 14.2 GB | Hugging Face `galilai-group/ogb_scene_single` (Lance format, 37.6 GB), converted and split by `planning/scripts/convert_scene_lance.py` (see "Building the Scene files" below) |
| Push-T (for the check only) | `pusht_expert_{train,eval}.h5` | 22.8 + 2.5 GB | LeWM's release (Hugging Face `quentinll/lewm-pusht`), split 90 / 10 by episode with `planning/scripts/make_episode_splits.py` (seed 3072) |

The files of TwoRoom, Cube, Reacher-Random and Reacher-PD are not needed any more: no remaining run
reads them. Their build steps are in this file at tag `baselines-v2`. Files that you have built
already do no harm.

Please build the eight files yourself, with the steps of the next two sections. Each step uses
the source revision, the script and the arguments that made our files. To check a built file:

```bash
python planning/experiments/baselines/data_fingerprint.py $DATA/*.h5
```

and compare with the rows of your files in `handover/data_fingerprints.tsv` (it lists our fourteen
files other than Scene):

- Push-T and Puzzle are downloaded and split, so episodes, rows and all three hashes (episode
  lengths, actions cast to float32, three frames) must equal ours.
- PointMaze-Large is rendered on your GPU. Episodes, rows and the hashes of the episode lengths and
  the actions must equal ours. The frame hash may differ: two GPUs, and even two GL contexts on one
  GPU, do not render bit-identically (our PointMaze files differ from a fresh render by at most 1 of
  255, in 0.08 % of the values).
- The file size may differ when a file was written with another compression.

If a hash that must be equal is not, please tell us before any run. The two Scene files are not in
`data_fingerprints.tsv`; "Building the Scene files" says how to check them.

### Building the other files
Everything here runs in the evaluation environment (`EVAL_PY`; it has `huggingface_hub`, `zstandard`,
`h5py`, `hdf5plugin` and MuJoCo) and needs the `zstd` program (on DelftBlue: `module load 2025 zstd`).
The downloads (43 GB from Hugging Face, 22 MB from OGBench) run on a login node, since compute nodes
may have no internet; they can take hours, so use `screen`, `tmux` or `nohup`. Unpacking and
splitting run in a CPU job (we used 8 cores and 31 GB of RAM), the PointMaze rendering on a GPU
node. Times we measured: Puzzle split 37 minutes on 8 cores, PointMaze rendering 25 minutes on one
A100 (8 render processes). We did not time the unpacking and splitting of Push-T. Disk: 230 GB at
the end (with Scene). While a dataset is built, its downloads and unpacked files need more room:
115 GB for Puzzle, 180 GB for Scene, and about 40 GB for Push-T (the download and the unpacked file;
not measured). They can be deleted once the fingerprints match. On DelftBlue, /scratch deletes files
by their modification time (after about three months), and an unpacked file can carry an old time
stamp, so please keep the `touch` commands below.

In every shell (login node and jobs), from the repository's root:

```bash
REPO=$PWD DATA=/path/to/data EVAL_PY=/path/to/eval-env/bin/python
```

**Push-T (for the check of section 4 only).** Download the archive (13.1 GB) on a login node, at the
revision we used, and check it. The line must end with `OK`:

```bash
cd $DATA
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('quentinll/lewm-pusht', 'pusht_expert_train.h5.zst', repo_type='dataset', revision='655cd446b9929369d7d406001da85c15d1457850', local_dir='.')"
echo "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318  pusht_expert_train.h5.zst" | sha256sum -c -
```

Then unpack and split in the CPU job. `pusht_expert_train.h5.zst` is the whole Push-T dataset despite
its name, so it is unpacked as `pusht_expert.h5`. `make_episode_splits.py` splits it 90 / 10 by
episode (seed 3072) into `pusht_expert_train.h5` and `pusht_expert_eval.h5`:

```bash
module load 2025 zstd
export BLOSC_NTHREADS=8
cd $DATA
zstd -d pusht_expert_train.h5.zst -o pusht_expert.h5 && touch pusht_expert.h5
$EVAL_PY $REPO/planning/scripts/make_episode_splits.py --root $DATA
```

The split script prints `[skip] ... missing` for the three other datasets of LeWM's release, which
are not needed, and the episode count of Push-T: 18,685 in our run. When the fingerprints of the two
split files match, delete the download and the unpacked `pusht_expert.h5` (not
`pusht_expert_train.h5`, which is a split file).

**Puzzle.** Download (30.2 GB) and check on a login node, then unpack (84.2 GB) and split in the CPU
job. `split_puzzle.py` applies the same split rule, compares both files with the source and ends with
`SPLIT DONE`:

```bash
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('LeWAM/lewam-puzzle', 'puzzle_expert.h5.zst', repo_type='dataset', revision='136e70136c36d6b127721f02e428456e097ba035', local_dir='$DATA/lewam-puzzle')"
echo "908072607ca83fd1531a0ca30c198987f2cbd1ac492b437d98012c4a95f0a933  $DATA/lewam-puzzle/puzzle_expert.h5.zst" | sha256sum -c -
# in the CPU job:
module load 2025 zstd
export BLOSC_NTHREADS=8
zstd -d --long=31 $DATA/lewam-puzzle/puzzle_expert.h5.zst -o $DATA/lewam-puzzle/puzzle_expert.h5
touch $DATA/lewam-puzzle/puzzle_expert.h5
$EVAL_PY $REPO/planning/experiments/puzzle/split_puzzle.py $DATA/lewam-puzzle/puzzle_expert.h5 $DATA
```

When the fingerprints match, delete `$DATA/lewam-puzzle`.

**PointMaze-Large.** OGBench's state dataset (the official train and val files) is rendered into our
layout; the official split is kept. Download and check on a login node, then render on a GPU node
with 12 cores (`--workers 8` render processes). The converter re-renders 64 rows at the end and
compares them with the stored frames:

```bash
mkdir -p $DATA/ogbench && cd $DATA/ogbench
wget https://rail.eecs.berkeley.edu/datasets/ogbench/pointmaze-large-navigate-v0.npz
wget https://rail.eecs.berkeley.edu/datasets/ogbench/pointmaze-large-navigate-v0-val.npz
echo "82a73ed8de90ad2b8bf89069253e961918438d127d7f7c7f09c81e642d0d2c61  pointmaze-large-navigate-v0.npz" | sha256sum -c -
echo "19e6b510c800b865d5c3f9e4335941a602731184fa683eb99face7c5405b6ec4  pointmaze-large-navigate-v0-val.npz" | sha256sum -c -
# on the GPU node:
MUJOCO_GL=egl $EVAL_PY $REPO/planning/scripts/convert_pointmaze_ogbench.py $DATA/ogbench $DATA --workers 8
```

It writes `pointmaze_large_train.h5` (1,000 episodes) and `pointmaze_large_eval.h5` (100 episodes).

### Building the Scene files
Our two Scene files are on a storage that you cannot reach, so please build them from the public
dataset: a 37.6 GB download, then a CPU job of about 2 hours on 16 cores (62 GB of RAM). Disk:
about 320 GB while the job runs (the download, the unsplit file and the two split files), 142 GB
after it (the download can then be deleted). Please use the revision and the package versions
below, which are the ones our files were made with, so that your files equal ours.

1. A small Python environment for the conversion (CPU only), for example with `uv`:

   ```bash
   uv venv --python 3.12 $ENVS/tools-lance
   uv pip install --python $ENVS/tools-lance/bin/python pylance==14.0.3 pyarrow==20.0.0 h5py==3.16.0 \
       hdf5plugin==7.1.0 numpy==2.5.2 pillow==12.3.0 huggingface_hub
   ```

2. On a login node (compute nodes may have no internet), download revision `fd76faa` of the
   dataset and check its two data files. Both lines must end with `OK`:

   ```bash
   SRC=/path/to/ogb_scene_single
   $ENVS/tools-lance/bin/python -c "from huggingface_hub import snapshot_download as d; d('galilai-group/ogb_scene_single', repo_type='dataset', revision='fd76faa00136c3fd652f320c7b19a2e293f4089a', local_dir='$SRC')"
   cd $SRC/ogb_scene_single.lance/data
   echo "2b8b72d644aa6aa57c96ba0958cf2ccf6064a411c0361a3dbc310e9a14ec7023  0110011111100100000111000385414fcc9fcb949e370085bb.lance" | sha256sum -c -
   echo "b7117b925b2fb731d47d07ae9c778cb9f69ac85db1e9a42c83b8131080cc97e6  1011010000100010100110113a286547d2838e79ef3d26325a.lance" | sha256sum -c -
   cd -
   ```

3. Convert and split. `convert_scene_lance.py` writes one row per frame in the layout of the other
   files (frames decoded from JPEG), then splits 90 / 10 by episode with seed 3072. On DelftBlue,
   from the repository's root:

   ```bash
   SRC=$SRC PY=$ENVS/tools-lance/bin/python OUT=$DATA \
     sbatch --account=<your account> planning/experiments/scene/prepare_data.sbatch $PWD/planning
   ```

   Elsewhere, run the converter on a node with 16 cores and move the two split files to `DATA`
   (the third file it writes, `scene_single_expert.h5`, is the unsplit one and can be deleted):

   ```bash
   $ENVS/tools-lance/bin/python planning/scripts/convert_scene_lance.py $SRC/ogb_scene_single.lance /path/to/work --workers 16
   mv /path/to/work/scene_single_expert_train.h5 /path/to/work/scene_single_expert_eval.h5 $DATA/
   ```

4. Check the result. `data_fingerprint.py` must show 9,000 episodes and 1,809,000 rows for
   `scene_single_expert_train.h5`, and 1,000 episodes and 201,000 rows for
   `scene_single_expert_eval.h5`. Our files have 128,100,393,360 and 14,214,058,997 bytes; other
   library versions can give other sizes. Then run the Scene task check of section 4 on your eval
   file. In its first lines, "all objects" must count 44 tasks (tasks solved before the start under
   the objects-only rule), as on our copy (measured on 2026-11-28 with the same task sampling). A
   clearly different number means that your eval file differs from ours: please tell us before any
   Scene run.

Our files were made on 2026-11-28 by the same converter on our other cluster
(`prepare_scene_daic.sbatch`). `prepare_data.sbatch` is its DelftBlue version and has not been run
yet.

## 3. Running one run

`run_baseline.sh` trains and evaluates one run (a baseline or our model) and assumes no scheduler:

```bash
export DATA=/path/to/data OUT=/path/to/output
export TRAIN_PY=/path/to/train-env/bin/python EVAL_PY=/path/to/eval-env/bin/python
bash planning/experiments/baselines/run_baseline.sh puzzle_sigreg_seed0
```

Optional: `NUM_WORKERS` (default 8), `STAGE` (a node-local folder; the run's two data files are copied
into a folder of this attempt inside it for training and removed after training, which matters on a
slow shared file system; several runs may share one `STAGE`), `JOB_ID`, and `TRAIN_OVERRIDES` for a
short test of the whole chain (section 4). It writes

- `$OUT/runs/<run>/`: `config.yaml`, `checkpoints/last.ckpt`, `final_embeddings.pt`,
  `lightning/local/metrics.csv` (about 200 MB per run);
- `$OUT/evals/<env>/<run>/job_<id>/<label>/`: `metrics.json` (the success rate), `timing.txt`,
  `eval.log`, for `<label>` = `cem30`, `cem10`, `cem5` (baselines) or the 15 labels below (our model).

**Runs of our model** (the 20 rows `scene_policy_mlp_c2k1_noact*` of `runs_todo.tsv`) get 15
evaluations by default, the set of our runs on the other tasks: plain CEM (`cem<n>`) and CEM whose
initial mean is the action sequence proposed by the policy head (`mean<n>`, override
`warmstart.mode=mean`), each at 30, 10, 5, 20, 3, 2 and 1 iterations, and the policy head alone
without search (`policy`, override `warmstart.mode=policy`). The three budgets of the main table come
first. The evaluations with the head read the action statistics of the training file, so the
training file must be in `DATA` during the evaluations too (it is, unless you move it away after
training). `train_eval_delftblue.sbatch` and `train_eval_daic.sbatch` (below) do not have this default
and run only the three CEM evaluations: use `run_baseline.sh` for our runs.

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
43025 / 53025, Push-T 44025 / 54025, Cube 45025 / 55025, Scene 46025 / 56025, PointMaze-Large
47025 / 57025, Puzzle 48025 / 58025. Success rules are in `planning/config/eval/env/<env>.yaml`. On
Puzzle and Scene a task also needs the end effector within 4 cm of its position in the goal frame
(LeWAM's protocol; without it many tasks are solved before they start: on Scene 44 of the 100).
Training: 10 epochs, batch 256, AdamW (lr 1e-4, weight decay 1e-3), 1 % warm-up and
cosine decay, bf16, gradient clipping 1.0, 224 px, frameskip 5. `eval.py` refuses a model that was not
trained for exactly these 10 epochs. The four configs of our model differ in two fields only,
`loss.policy.input` (`endpoints` or `delta`) and `loss.policy.goal_source` (`final`: the goal is the
last frame of the clip's episode; `offset` with `goal_offset: 0`: no goal). Everything else is our
Cube setting, including the policy loss weight 1, which is not tuned for Scene.

## 4. Check the setup first

A test of the whole chain in under an hour (10 short epochs, then one small evaluation; the numbers
mean nothing, every step must run):

```bash
OUT=/path/to/test-output TRAIN_OVERRIDES="+trainer.limit_train_batches=20 trainer.val_check_interval=20 trainer.limit_val_batches=2" \
  bash planning/experiments/baselines/run_baseline.sh pointmaze_large_sigreg_seed0 "cem3:solver.n_steps=3 eval.num_eval=10"
```

Use a separate `OUT` for it, so that the test model is not taken for a finished run. Then, before
tier 1, repeat one finished run and compare:

| run | hours | CEM 30 / 10 / 5 that we obtained |
|---|---:|---|
| `pusht_lewam_nosigreg_seed1` | 7.5 | 67 / 70 / 58 |

This is LeWAM without SIGReg on Push-T, trained and evaluated in one job on an A100 (DelftBlue job
1501901). The seeds are fixed, so the numbers should come out close; how close across GPU types and
driver versions has not been measured. For scale: over its five training seeds this method has a
standard deviation of about 5 points on Push-T. A difference well beyond that means the setup
differs (data, package versions, evaluation environment). If you have already repeated
`pusht_pldm_seed0` (73 / 69 / 60) as the earlier version of this file asked, that check stands and
this one is not needed.

`test_lewam_port.py` runs CPU checks of the LeWAM port on one config and its training file
(parameter count, data samples against direct reads of the file, training step in bf16, planning
equal to training dynamics), from the `planning` directory with the training environment:

```bash
$TRAIN_PY experiments/baselines/test_lewam_port.py experiments/baselines/configs/<run>.yaml $DATA
```

LeWAM without SIGReg has not been run on PointMaze-Large, Puzzle and Scene, and this check has not
been run on their files either. Before the first LeWAM run on each of the three, please run it with
`pointmaze_large_lewam_nosigreg_seed0`, `puzzle_lewam_nosigreg_seed0` and
`scene_lewam_nosigreg_seed0`. Its last line must be `RESULT OK`. If a line starts with `FAIL`,
please tell us before training.

Before the first Scene run, check the Scene files and the success rule on a GPU node with the
evaluation environment (no model needed; a few minutes):

```bash
MUJOCO_GL=egl STABLEWM_HOME=$DATA $EVAL_PY planning/experiments/scene/check_scene_task.py \
  $DATA/scene_single_expert_eval.h5 --world --eval-py planning/eval.py
```

It must end with `CHECK PASSED`; the replay of the dataset's actions reaches nearly every goal and no
action solves only a few tasks. Give it 4 CPU cores and at least 32 GB of RAM: it builds two
environment worlds one after the other, and the same check on Puzzle ran out of memory with 16 GB.

Before the first run of our model, run the short test once with one of our Scene runs. It checks
the two evaluations with the policy head as well (again with a separate `OUT`):

```bash
OUT=/path/to/test-output TRAIN_OVERRIDES="+trainer.limit_train_batches=20 trainer.val_check_interval=20 trainer.limit_val_batches=2" \
  bash planning/experiments/baselines/run_baseline.sh scene_policy_mlp_c2k1_noact_goalfinal_seed0 \
  "cem3:solver.n_steps=3 eval.num_eval=10" "mean3:solver.n_steps=3 warmstart.mode=mean eval.num_eval=10" \
  "policy:warmstart.mode=policy eval.num_eval=10"
```

With `STAGE`, a Scene run copies 142 GB to the node's local disk (each run its own copy).

## 5. Hardware

- One GPU per run. All baseline runs so far (including PLDM and DINO-WM, which are no longer part
  of the plan) were trained and evaluated at batch 256 in bf16 on 48 GB cards (A40, L40) and on an
  80 GB A100; our model only on 80 GB A100s. The peak GPU memory was not
  recorded: an 80 GB A100 is safe, a 40 GB card is untested, and a 9.5 GiB slice is too small for
  batch 256.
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

For every run, baseline or ours: the folder `$OUT/evals/<env>/<run>/` (small) and from
`$OUT/runs/<run>/` the files `config.yaml` and `lightning/local/metrics.csv`; `last.ckpt` only if disk
and transfer allow (about 200 MB per run). For our 20 Scene runs, please keep `last.ckpt` in any case:
we may need more evaluations of these models later. A table of all success rates:

```bash
python3 planning/experiments/baselines/collect_baselines.py --evals $OUT/evals > baseline_evals.csv
```

It prints the number of results on stderr, and names any result folder it left out there.

Please note the GPU type of every job: planning times are compared across methods.
