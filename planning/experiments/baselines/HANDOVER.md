# Baseline runs and our model on Scene: handover

Everything a second person needs to run the remaining baseline experiments of the project, and our
own model on OGBench Scene, on another cluster or account. One run = train one model for 10 epochs on
one dataset, then evaluate it by planning with CEM: at 30, 10 and 5 iterations for a baseline, 15
evaluations for a run of our model (section 3). Each run needs one GPU.

- **To do:** 137 runs, about 1,274 GPU hours: `handover/runs_todo.tsv` (written by `make_handover.py`).
  117 runs (about 1,018 h) are baselines and 20 runs (about 256 h) are our model on Scene.
- **Done already:** `handover/runs_done.tsv` (8 runs, with their success rates) and, outside this plan,
  LeWAM without SIGReg on the paper's five datasets (5 seeds each, `baseline_evals_delftblue_20261130.csv`).
- **Not part of this:** our model on the seven other tasks (we run it), LeWAM with SIGReg.
- **Tested:** `run_baseline.sh` ran through the short test of section 4 on 2026-12-01 (DelftBlue job
  1555776, `puzzle_pldm_seed0`: data staging, 10 epochs of 20 batches, checkpoint, one CEM evaluation
  on 10 tasks). The 50 PointMaze-Large / Puzzle baseline configs have not been trained beyond that,
  and DINO-WM has only been run on our second cluster (DAIC), with the same code. The 25 Scene
  baseline configs went through a short smoke test on DAIC (2026-11-28, under the earlier success
  rule). Scene's end-effector success rule was added on 2026-12-04 (section 3). Its first version
  stopped every Scene evaluation with an error, because it read the end-effector site before OGBench
  builds the MuJoCo model (at the first reset). This is fixed in this tag, and the Scene task check of
  section 4 passed on a 3-episode Scene file (2026-12-04, with the evaluation environment, including
  the evaluation through `eval.py`). The 20 Scene configs of our model are equal to the configs of our
  paper's Cube runs of the same head input and seed, except the data name, the run names, the
  environment label and the Hydra header. They have not been trained yet.

## 1. What to run

Five baselines on eight tasks and our model on Scene, five seeds each (0 to 4). SMWM and LeWM are the
paper's two reference methods; PLDM, DINO-WM and LeWAM without SIGReg are external baselines ported
into this code (see `README.md`). Our model is the world model with the policy head as its regularizer,
with the four head inputs of the paper's ablation: endpoint input with goal (the paper's model,
method `policy_goal` in `configs/runs.tsv`), endpoint input without goal (`policy`), displacement
input (`policy_delta`) and displacement input with goal (`policy_delta_goal`).

| method | TwoRoom | Push-T | Cube | Reacher-Random | Reacher-PD | PointMaze-Large | Puzzle | Scene |
|---|---|---|---|---|---|---|---|---|
| PLDM | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| DINO-WM | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 1-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| LeWAM without SIGReg | done | done | done | done | done | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| SMWM | done | done | done | done | done | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| LeWM | done | done | done | done | done | seeds 0-4 | seeds 0-4 | seeds 0-4 |
| Ours, each of the four head inputs | by us | by us | by us | by us | by us | by us | by us | seeds 0-4 |

Order (`tier` column of `runs_todo.tsv`):

| tier | what | runs | GPU hours | cumulative |
|---|---|---:|---:|---:|
| 1 | seed 0 of every cell that has no result yet | 21 | 194 | 194 |
| 2 | seeds 1 and 2: three seeds everywhere | 58 | 540 | 734 |
| 3 | seeds 3 and 4: five seeds everywhere | 58 | 540 | 1274 |

GPU hours of one run (training plus its evaluations):

| method | TwoRoom | Push-T | Cube | Reacher-Random | Reacher-PD | PointMaze-Large | Puzzle | Scene |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PLDM | 2.6 | 6.9 | 8.4 | 8.1 | ~7.5 | ~3.5 | ~8.4 | ~8.4 |
| DINO-WM | 7.7 | ~15 | ~13 | ~14 | ~13.5 | ~9 | ~13 | ~13 |
| LeWAM without SIGReg | 3.6 | 7.7 | 10.1 | 7.8 | 7.4 | ~4.5 | ~10 | ~10 |
| SMWM, LeWM | | | 8.6-9.0 | | | ~3.5 | ~8.8 | ~8.8 |
| Ours: endpoint / displacement input | | | | | | | | ~9.9 / ~9.6 |
| Ours: endpoint / displacement input with goal | | | | | | | | ~16.5 / ~15.3 |

Numbers without `~` are durations of finished jobs (PLDM and DINO-WM on an A40, LeWAM, SMWM and LeWM
on an A100). Numbers with `~` are scaled from the number of training clips, or, for DINO-WM outside
TwoRoom, put together from runs that were interrupted and resumed. Scene has Cube's arm, actions and
number of frames, so its hours are Cube's (for our model: our Cube jobs of the same head input on an
A100; the runs with goal read one more frame per clip, the goal, and train slower). Scene's files are three
times larger per frame, so Scene runs may take longer where reading the data is the limit, and a run
with goal can come close to a 24 h wall time: call the script again and it resumes (section 3).
About 3.8 h of every DINO-WM run are the evaluations: its planner is 30 to 40 times slower than the
others'. Add 10 to 15 % for failed starts and reruns.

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
Sixteen files, all in one folder (`DATA`). `runs_todo.tsv` names the three files a run reads: the
training file, the held-out file used for validation during training, and the held-out file the
planning tasks are drawn from (for Reacher-PD the last one is `reacher_eval.h5`).

| dataset | files | size | where it comes from |
|---|---|---:|---|
| TwoRoom | `tworoom_{train,eval}.h5` | 4.5 + 0.5 GB | LeWM's release (Hugging Face collection `quentinll/lewm`), split 90 / 10 by episode with `planning/scripts/make_episode_splits.py` (seed 3072) |
| Push-T | `pusht_expert_{train,eval}.h5` | 22.8 + 2.5 GB | same |
| Cube | `cube_single_expert_{train,eval}.h5` | 41.2 + 4.6 GB | same |
| Reacher-Random | `reacher_{train,eval}.h5` | 31.5 + 3.5 GB | same |
| Reacher-PD | `reacher_mix_{train,eval}.h5` | 89.0 + 10.0 GB | generated by us with `planning/scripts/generate_reacher_expert.py` (half scripted PD way-point episodes, half uniform random episodes); you generate it again with the same arguments |
| PointMaze-Large | `pointmaze_large_{train,eval}.h5` | 8.1 + 0.8 GB | OGBench's `pointmaze-large-navigate-v0` states, rendered by `planning/scripts/convert_pointmaze_ogbench.py` (`experiments/pointmaze/README.md`) |
| Puzzle | `puzzle_expert_{train,eval}.h5` | 48.0 + 5.3 GB | Hugging Face `LeWAM/lewam-puzzle`, split by `experiments/puzzle/split_puzzle.py` (`experiments/puzzle/README.md`) |
| Scene | `scene_single_expert_{train,eval}.h5` | 128.1 + 14.2 GB | Hugging Face `galilai-group/ogb_scene_single` (Lance format, 37.6 GB), converted and split by `planning/scripts/convert_scene_lance.py` (see "Building the Scene files" below) |

Please build all sixteen files yourself, with the steps of the next two sections. Each step uses
the source revision, the script and the arguments that made our files. To check a built file:

```bash
python planning/experiments/baselines/data_fingerprint.py $DATA/*.h5
```

and compare with `handover/data_fingerprints.tsv` (our fourteen files other than Scene):

- TwoRoom, Push-T, Cube, Reacher-Random and Puzzle are downloaded and split, so episodes, rows and
  all three hashes (episode lengths, actions cast to float32, three frames) must equal ours.
- PointMaze-Large and Reacher-PD are rendered on your GPU. Episodes, rows and the hashes of the
  episode lengths and the actions must equal ours. The frame hash may differ: two GPUs, and even two
  GL contexts on one GPU, do not render bit-identically (our PointMaze files differ from a fresh
  render by at most 1 of 255, in 0.08 % of the values).
- The file size may differ when a file was written with another compression.

If a hash that must be equal is not, please tell us before any run. The two Scene files are not in
`data_fingerprints.tsv`; "Building the Scene files" says how to check them.

### Building the other files
Everything here runs in the evaluation environment (`EVAL_PY`; it has `huggingface_hub`, `zstandard`,
`h5py`, `hdf5plugin` and MuJoCo) and needs the `zstd` program (on DelftBlue: `module load 2025 zstd`).
The downloads (117 GB from Hugging Face, 22 MB from OGBench) run on a login node, since compute nodes
may have no internet; they can take hours, so use `screen`, `tmux` or `nohup`. Unpacking and
splitting run in a CPU job (we used 8 cores and 31 GB of RAM), the two rendered datasets on a GPU
node. Times we measured: Puzzle split 37 minutes on 8 cores, PointMaze rendering 25 minutes on one
A100 (8 render processes), Reacher-PD 2 hours 4 minutes (train file) and 14 minutes (eval file) on
one V100 with 8 cores. We did not time the unpacking and splitting of LeWM's four datasets (probably
about 2 hours). Disk: 415 GB at the end (with Scene). While a dataset is built, its downloads and
unpacked files need more room: up to about 300 GB for LeWM's four datasets together, 115 GB for
Puzzle and 180 GB for Scene. They can be deleted once the fingerprints match. On DelftBlue, /scratch
deletes files by their modification time (after about three months), and `tar` gives unpacked files
the time stamps stored in the archive (from before March 2026) unless it gets `-m`, so please keep
the `-m` below.

In every shell (login node and jobs), from the repository's root:

```bash
REPO=$PWD DATA=/path/to/data EVAL_PY=/path/to/eval-env/bin/python
```

**LeWM's datasets (TwoRoom, Push-T, Cube, Reacher-Random).** Download the four archives (3.4, 13.1,
46.2 and 23.8 GB) on a login node, at the revisions we used, and check them. All four lines must end
with `OK`:

```bash
cd $DATA
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('quentinll/lewm-tworooms', 'tworoom.tar.zst', repo_type='dataset', revision='6903a2de048b13819d812da0b4dd661290bc01e4', local_dir='.')"
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('quentinll/lewm-pusht', 'pusht_expert_train.h5.zst', repo_type='dataset', revision='655cd446b9929369d7d406001da85c15d1457850', local_dir='.')"
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('quentinll/lewm-cube', 'cube_single_expert.tar.zst', repo_type='dataset', revision='02a19a67a0dc8c9d6215f89c19e0a597691e152a', local_dir='.')"
$EVAL_PY -c "from huggingface_hub import hf_hub_download as d; d('quentinll/lewm-reacher', 'reacher.tar.zst', repo_type='dataset', revision='e70a080d0d04c6072123c9ebd343acf7fff28dbf', local_dir='.')"
echo "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca  tworoom.tar.zst" | sha256sum -c -
echo "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318  pusht_expert_train.h5.zst" | sha256sum -c -
echo "3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600  cube_single_expert.tar.zst" | sha256sum -c -
echo "4ff2385e49712caa89f21b8e0a246e2614b621d3f22cf2d1224d845e879a1cc2  reacher.tar.zst" | sha256sum -c -
```

Then unpack and split in the CPU job. `pusht_expert_train.h5.zst` is the whole Push-T dataset despite
its name, so it is unpacked as `pusht_expert.h5`. `make_episode_splits.py` splits each of the four
files 90 / 10 by episode (seed 3072) into `<name>_train.h5` and `<name>_eval.h5`:

```bash
module load 2025 zstd
export BLOSC_NTHREADS=8
cd $DATA
tar -I zstd -xmf tworoom.tar.zst
tar -I zstd -xmf cube_single_expert.tar.zst
tar -I zstd -xmf reacher.tar.zst
zstd -d pusht_expert_train.h5.zst -o pusht_expert.h5 && touch pusht_expert.h5
$EVAL_PY $REPO/planning/scripts/make_episode_splits.py --root $DATA
```

The split script expects the four unpacked files `tworoom.h5`, `cube_single_expert.h5`,
`reacher.h5` and `pusht_expert.h5` in `$DATA` (if an archive unpacks into a subfolder, move its file
up) and prints their episode counts: 10,000, 10,000, 10,000 and 18,685 in our run. When the
fingerprints of the eight split files match, delete the four downloads and the four unpacked files
(not `pusht_expert_train.h5`, which is a split file).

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

**Reacher-PD.** Generated in the Reacher simulator on a GPU node with 8 cores, nothing to download.
These are the commands that made our two files (on a V100):

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=4
$EVAL_PY $REPO/planning/scripts/generate_reacher_expert.py --name reacher_mix_train --episodes 9000 --seed 0 \
    --out $DATA --num-envs 8 --kp 0.7 --kd 0.05 --noise 0.3 --wrist-range 2.79 --random-episode-prob 0.5
$EVAL_PY $REPO/planning/scripts/generate_reacher_expert.py --name reacher_mix_eval --episodes 1000 --seed 100000 \
    --out $DATA --num-envs 8 --kp 0.7 --kd 0.05 --noise 0.3 --wrist-range 2.79 --random-episode-prob 0.5
```

Please keep `--num-envs 8`: the 8 parallel episodes draw from one random generator, so another
number gives other episodes. The code these commands run has not changed since our files were made,
and the environment that made them has exactly the packages of `requirements_eval_env.txt`. On
2026-12-04 we generated the first 8 training episodes again with the first command (8 episodes
instead of 9,000): actions, joint positions and velocities, and rewards are bit-identical to our
file. That test ran on a node without a GPU, where MuJoCo renders in software, and its frames differ
clearly from ours (2.6 of 255 on average). So please generate on a GPU node. There we expect
differences in single pixels at most, as for PointMaze, but we have not measured them for Reacher.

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

### DINOv2 weights
DINO-WM loads `facebook/dinov2-small` through `transformers`. On a cluster whose compute nodes have no
internet, download it once on a login node into the Hugging Face cache and run the jobs with
`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` and `HF_HOME` pointing to that cache.

## 3. Running one run

`run_baseline.sh` trains and evaluates one run (a baseline or our model) and assumes no scheduler:

```bash
export DATA=/path/to/data OUT=/path/to/output
export TRAIN_PY=/path/to/train-env/bin/python EVAL_PY=/path/to/eval-env/bin/python
bash planning/experiments/baselines/run_baseline.sh pusht_pldm_seed0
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

- One GPU per run. All baselines were trained and evaluated at batch 256 in bf16 on 48 GB cards
  (A40, L40) and on an 80 GB A100; our model only on 80 GB A100s. The peak GPU memory was not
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
