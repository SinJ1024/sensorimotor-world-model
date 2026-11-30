# PointMaze-Large: a cheaper extra task

OGBench's large point maze as a planning task for the same pipeline as TwoRoom, Push-T, Cube and
Reacher. Chosen because it is about half the data of Cube / Scene (1.0 M frames, about the cost of
TwoRoom per run), the env is already in stable-worldmodel 0.0.6 (`swm/OGBPointMaze-v0`), and CEM
planners are mid-range on it in LeWAM's paper (LeWM + CEM 61, DINO-WM 82, under their settings).

## Data
- Source: the official state dataset `pointmaze-large-navigate-v0` (1,000 trajectories of 1,001
  steps) and its `-val` file (100 trajectories), from
  https://rail.eecs.berkeley.edu/datasets/ogbench (20.4 MB and 2.0 MB; arrays observations = qpos,
  actions, terminals, qpos, qvel). A noisy expert keeps navigating to random goals.
- Frames: `planning/scripts/convert_pointmaze_ogbench.py` renders every row in the registered env
  (ob_type pixels, 224 px, top-down view of the whole maze, the point is about 7 px wide) by
  restoring (qpos, qvel), after one reset through the wrapper, as an eval does. No goal marker is
  drawn in this mode.
- The official split is kept: `pointmaze_large_train.h5` (train file) and `pointmaze_large_eval.h5`
  (val file), in `/scratch/$USER/smwm-data` on DelftBlue. Layout as the TwoRoom / Reacher files;
  `action` is the action taken at that row (next position = position + 0.2 x action unless a wall
  is in the way), `proprio` is the (x, y) position.

## Planning eval
`planning/config/eval/env/ogbpointmaze.yaml`: start = (qpos, qvel) of a held-out row, goal = the
position 25 steps later on the same trajectory, budget 50 steps, success = the env's own rule (the
point within 1.0 of the goal; a maze cell is 4.0 wide, one step moves at most 0.2). Task seed 47025,
CEM seed 57025 + training seed. `check_pointmaze_task.py` checks the task without a model: stored
frames against env renders, and the success of fixed action sequences (replay of the data, no
action, random, straight to the goal).

## Training
`make_configs.py` writes the configs from the paper's TwoRoom seed-0 configs (`templates/`), with
only the dataset, seed and names changed: SMWM (`inverse`), LeWM (`sigreg`) and the four inputs of
our policy head.

| method | run name stem | head input | goal |
|---|---|---|---|
| `policy` | `pointmaze_large_policy_mlp_c2k1_noact` | (z_t, z_t+1), naive policy | none |
| `policy_goal` | `..._noact_goalfinal` | (z_t, z_t+1, z_goal) | last frame of the episode |
| `policy_delta` | `..._noact_delta` | z_t+1 - z_t | none |
| `policy_delta_goal` | `..._noact_delta_goalfinal` | (z_t+1 - z_t, z_goal - z_t+1) | last frame of the episode |

The regularizer weights are TwoRoom's (inverse 0.1, SIGReg 0.09, policy 0.1) and are not tuned for
the maze.

## The goal of the head on this dataset
In the paper the hindsight goal of the head is the last frame of the episode. Here an episode is
1,001 frames in which the expert changes its goal many times, so that frame is far away (125
blocks, 625 steps, on average in the sample below). `goal_signal.py` measures on the true positions
how much each input tells about the action block the head predicts (200,000 clip starts from the
first 741 frames of the training episodes, frameskip 5, linear fits, walls ignored):

| input | mean cosine with the action | R² (action ~ displacement) |
|---|---:|---:|
| previous displacement p(t+1) - p(t), what the head sees without a goal | 0.825 | 0.734 |
| goal = last frame of the episode | 0.050 | 0.003 |
| goal 1 block ahead (5 steps) | 1.000 | 1.000 |
| goal 2 blocks ahead | 0.939 | 0.928 |
| goal 3 blocks ahead | 0.906 | 0.873 |
| goal 5 blocks ahead (25 steps, the eval goal) | 0.840 | 0.769 |
| goal 10 blocks ahead | 0.674 | 0.525 |
| goal 20 blocks ahead | 0.470 | 0.277 |
| goal 50 blocks ahead | 0.144 | 0.030 |

Previous displacement and goal together: 0.737 with the last frame, 0.845 with the goal 5 blocks
ahead. Reading: the last frame adds nothing to what the head already has, so `policy_goal` and
`policy_delta_goal` are expected to train like `policy` and `policy_delta`. A goal about 5 blocks
ahead is as informative as the previous displacement. With history 1 the planner has one frame, so
the head's first window is (z, z) and shows no direction: a head without an informative goal has
nothing to aim its first action with. Both expectations are untested until the runs finish.

## Run it (DelftBlue)
```bash
# once, on a login node: download the two npz files into /scratch/$USER/pointmaze/src (see prepare_data.sbatch)
sbatch planning/experiments/pointmaze/prepare_data.sbatch
python3 planning/experiments/pointmaze/make_configs.py --out ~/smwm-jobs/pointmaze/configs --seeds 0
sbatch --job-name=pmaze-<run> planning/experiments/pointmaze/train_eval_pointmaze.sbatch <run> 0 train
```
The job takes the CEM iteration counts as its 6th argument (default `30,10,5`; `30,10,5,20,3,2,1`
gives the seven budgets of the paper's warm-start figure, 15 evals for a run with a head) and can
run from a code snapshot (`PLANNING_DIR`, `WARMSTART_DIR`), so that a later pull of the checkout
does not change a queued job. The runs of 2026-11-30 were submitted like this:
```bash
P=/scratch/$USER/pointmaze; SNAP=$P/code_20261130; C=$P/configs_20261130
sbatch --job-name=pmaze-<variant>-s0 --time=10:00:00 --output=$P/logs/%x-%j.out \
  --export=ALL,PLANNING_DIR=$SNAP/planning,WARMSTART_DIR=$SNAP/warmstart \
  $SNAP/planning/experiments/pointmaze/train_eval_pointmaze.sbatch <run> 0 train $C $SNAP/planning 30,10,5,20,3,2,1
```
`$SNAP/planning` holds train.py, jepa.py, module.py, utils.py and config/ of the DelftBlue checkout
(commit in `$SNAP/BASE_COMMIT`) plus the point-maze files; `$SNAP/warmstart` is a copy of
`~/smwm-jobs/warmstart` with its links resolved. One difference from the commit, put in before any
job started (`$SNAP/PATCH_vs_BASE.diff`): `save_embeddings` in `planning/utils.py` skips every key
ending in `pixels`, so the two goal runs do not write 2.3 GiB of goal images into
`final_embeddings.pt`.
A smoke test of the whole chain (10 epochs of 20 training batches, 10 tasks, 3 CEM iterations) is described at
the top of `train_eval_pointmaze.sbatch`.

## Status

### Checked on 2026-11-28
- Converter and task check on a 2-trajectory sample (login node, software renderer): stored frames
  equal a fresh render, 99.8 % of the steps follow position + 0.2 x action, replay of the data
  reaches every goal.
- Full conversion (DelftBlue job 1496421, one A100, 8 render workers, 25 min in all):
  `pointmaze_large_eval.h5` 0.75 GiB (100,100 frames) and `pointmaze_large_train.h5` 7.54 GiB
  (1,001,000 frames at about 895 frames/s). Stored frames against a fresh render in another
  process: at most 1 of 255, on 0.08 % of the values. Two GL contexts on one GPU are not
  bit-identical, so the checks accept a difference of 2; a first job with an exact check failed.
- Task check on the 100 held-out tasks (task seed 47025, goal 25 steps ahead, budget 50):

  | actions | success | mean steps to the goal |
  |---|---:|---:|
  | replay of the data's 25 actions | 100 % | 17.0 |
  | straight line to the goal (true positions) | 100 % | 12.4 |
  | uniform random | 14 % | 1.9 |
  | none | 13 % | 1.0 |

  Start-to-goal distance: mean 3.41, min 0.02, max 4.57 (tolerance 1.0); 13 tasks start inside
  the tolerance. Reading: with the goal 25 steps ahead no wall is ever in the way, and 13 % of
  the tasks are solved before they start. The task measures how precisely a planner moves the
  point by about 3.4 units; it does not test navigation around walls.
- Smoke test of the whole chain (job 1496428, 46 min, `SMOKE=1`, ours, seed 0): staging 1.5 min,
  10 epochs of 20 batches, then `cem3`, `policy` and `mean3` on 10 tasks. Training, the checkpoint
  check of `eval.py`, the env config (no callable was skipped) and both warm-start modes run; every
  eval wrote its `metrics.json`. The success rates (20 % each) mean nothing after 200 batches.
- The task at other goal distances (job 1496497, same 100-task sampling, budget = 2 x distance):

  | goal distance (steps) | start-to-goal distance, mean (max) | no action | random | straight line | replay |
  |---:|---:|---:|---:|---:|---:|
  | 25 | 3.41 (4.57) | 13 % | 14 % | 100 % | 100 % |
  | 50 | 6.16 (8.65) | 12 % | 12 % | 98 % | 100 % |
  | 100 | 9.72 (16.28) | 10 % | 13 % | 79 % | 100 % |
  | 200 | 13.94 (29.12) | 9 % | 10 % | 60 % | 100 % |

  Walls start to matter at about 100 steps. About one task in ten is solved before it starts at
  every distance: the expert of this dataset often stays near one place.

### Submitted on 2026-11-30
The four head inputs, seed 0, evals plain CEM and warm-start at 30, 10, 5, 20, 3, 2, 1 iterations
and the head alone (expected about 6 h per job: 4.2 h of training at TwoRoom's speed, 15 evals):

| job | run |
|---|---|
| 1527888 | `pointmaze_large_policy_mlp_c2k1_noact_seed0` |
| 1527890 | `pointmaze_large_policy_mlp_c2k1_noact_goalfinal_seed0` |
| 1527891 | `pointmaze_large_policy_mlp_c2k1_noact_delta_seed0` |
| 1527892 | `pointmaze_large_policy_mlp_c2k1_noact_delta_goalfinal_seed0` |

Pending at submission (14:55): all 36 A100 GPUs were in use. Logs:
`/scratch/$USER/pointmaze/logs/pmaze-<variant>-s0-<job>.out`; job list:
`/scratch/$USER/pointmaze/logs/submitted_20261130.tsv`.

### Not done
- No result yet. SMWM and LeWM are not trained on this task (their two configs are ready);
  seeds 1-4 are not submitted.
- No head with a short goal (a fixed goal offset, as in the goal-distance ablation) is trained here.
- The regularizer weights are TwoRoom's; PLDM / DINO-WM configs for this task do not exist.
