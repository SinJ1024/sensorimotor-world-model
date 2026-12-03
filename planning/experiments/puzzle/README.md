# OGBench Puzzle (3x3): an extra manipulation task

The "Lights Out" button puzzle of OGBench as a planning task for the same pipeline as TwoRoom,
Push-T, Cube and Reacher. Chosen from LeWAM's ten tasks because it uses the arm, camera, 5-D action
and scripted expert of Cube and Scene, has data of the same size, and its env is in the `ogbench`
package that the eval environment already has.

## Data
- Source: `puzzle_expert.h5.zst` of Hugging Face `LeWAM/lewam-puzzle` (MIT, 30.2 GB, 78.5 GiB
  unpacked; sha256 checked): 10,024 episodes of 200 rows, 224 px frames re-rendered by LeWAM from the
  stored states (opaque arm, camera `front_pixels`), and the full simulator state per row (`qpos`,
  `qvel`, `button_states`, `proprio_effector_pos`, ...). The layout is the one of our files
  (`ep_len`, `ep_offset`, `ep_idx`, `step_idx`; pixels in 100-frame Blosc chunks). The data was
  collected in OGBench's data-collection mode: the expert presses one random target button after
  another, about six presses per episode.
- `action[t]` is the action taken at row `t` (checked: one simulator step from row `t` with
  `action[t]` gives row `t + 1`, arm joints within 0.001 rad at the median; with `action[t - 1]` or
  `action[t + 1]` the error is 0.015 rad).
- Split: `split_puzzle.py` (job `prepare_data.sbatch`, CPU) applies `scripts/make_episode_splits.py`
  (episodes permuted with seed 3072, 90 / 10): `puzzle_expert_train.h5` (9,022 episodes) and
  `puzzle_expert_eval.h5` (1,002 episodes) in `/scratch/$USER/smwm-data`, every column copied.
  The login nodes have no `zstd` binary: the archive was unpacked with python-zstandard
  (`max_window_size=2**27`).

## Env and planning eval
- `planning/puzzle_env.py` registers `swm/OGBPuzzle-v0`: a subclass of OGBench's `PuzzleEnv`
  (stable-worldmodel 0.0.6 does not vendor the puzzle) with the goal callables
  `set_target_button_states` and `set_goal_effector`, and with reset / step info of equal keys, which
  stable-worldmodel's `StackedWrapper` requires. `eval.py` imports it when the config asks for the
  env; `run_eval.py` does the same for an eval.py that does not (the copy on the cluster).
- `planning/config/eval/env/ogbpuzzle.yaml`: start = (`qpos`, `qvel`, `button_states`) of a held-out
  row, goal = the row 25 steps later in the same episode, budget 50. Success, checked after every
  step: every button as in the goal row and the end effector within 4 cm of the goal row's (LeWAM's
  protocol). `world.eef_threshold=.inf` gives the buttons-only rule. Task seed 48025, CEM seed
  58025 + training seed.
- `check_puzzle_task.py` (job `check_task.sbatch`, one slice of `gpu-a100-small`) checks the task
  without a model: stored frames against env renders, replay of the data's actions, and the success
  of no action and of random actions under both rules, directly and through stable-worldmodel's World.

## Training
`make_configs.py` writes the configs of the four head inputs of the paper's ablation (naive, + goal,
displacement, displacement + goal) from the saved config of the paper's Cube seed-0 run
(`templates/`). Only the dataset, its columns (pixels and action; the puzzle file has no
`observation` / `proprio` columns and no loss uses them), names and seed change; the weight is
Cube's (1) and is not tuned for the puzzle.

A + goal run with the goal at a fixed distance instead of the last frame of the episode comes from
the generator of the goal-distance ablation, applied to the + goal config:
`experiments/goal_distance/make_configs.py <configs> <configs>/puzzle_policy_mlp_c2k1_noact_goalfinal_seed0.yaml
--goal-offsets 5 --seeds 0 --clip-frames 12` (5 frames = 25 env steps, the distance of the eval goal).

## Run it (DelftBlue)
```bash
sbatch planning/experiments/puzzle/prepare_data.sbatch          # split (about 2.3 h on 8 CPUs)
sbatch planning/experiments/puzzle/check_task.sbatch            # task check on a GPU node
python3 planning/experiments/puzzle/make_configs.py --out /scratch/$USER/puzzle/configs --seeds 0
sbatch --job-name=puzzle-<variant>-s0 planning/experiments/puzzle/train_eval_puzzle.sbatch <run> 0 train \
    /scratch/$USER/puzzle/configs <planning dir> 30,10,5,20,3,2,1
python3 planning/experiments/puzzle/collect_puzzle_evals.py > puzzle_evals_delftblue.csv   # every finished eval
```
`train_eval_puzzle.sbatch` is the PointMaze job script with the task constants, the data files and
the eval launcher changed; its header lists the arguments, the code-snapshot variables and the
smoke test.

## Status

### Checked on 2026-11-30
- Download and unpack: sha256 of the archive equals the Hub's; `puzzle_expert.h5` is 84,240,654,301
  bytes, 10,024 episodes of 200 rows, 57 columns.
- Split (DelftBlue job 1527923, compute-p1, 8 CPUs, 37 min): `puzzle_expert_eval.h5` 4.96 GiB
  (1,002 episodes, 200,400 rows) and `puzzle_expert_train.h5` 44.71 GiB (9,022 episodes, 1,804,400
  rows). The job compared every small column in full and 300 sampled frames per file with the
  source: all equal (`SPLIT DONE`).
- Task check on the 100 held-out tasks (task seed 48025, goal 25 steps ahead, budget 50), run on a
  login node (software renderer for the frames, an env without rendering for the rollouts, which
  follows the rendering env exactly on the 5 tasks compared):
  - stored frames against env renders, 200 frames: mean absolute difference 0.008 of 255 (worst
    frame 0.026); single edge pixels differ by up to 130.
  - replay of `action[row + t]` for 25 steps: arm joints at the goal row within 0.0064 rad at the
    median, buttons as in the goal row in 100 of 100 tasks (with `action[row - 1 + t]` /
    `action[row + 1 + t]`: 0.068 / 0.061 rad, buttons right in 92 / 73).
  - the tasks: start and goal differ in no button in 17 tasks and in 3, 4 or 5 buttons (one press)
    in 40, 38 and 5 tasks; the end effector moves 0.146 m on average (0.024 to 0.300), 6 tasks
    start within 4 cm of the goal position, none of them among the 17.
  - success within the budget:

    | actions | buttons only | buttons and end effector within 4 cm |
    |---|---:|---:|
    | replay of the data's 25 actions, then none | 100 % | 99 % |
    | none | 36 % | 1 % |
    | uniform random | 23 % | 1 % |

  Reading: with a buttons-only rule about a third of the tasks need no action (the arm's stored
  velocity completes a press that was under way, or no button changes), so that rule would compress
  every comparison as on Cube and Scene. With the end-effector term the floor is 1 %, the value
  LeWAM reports (0.7 %). The eval config uses the second rule.
- The same check on a GPU node (job 1528005, `gpu-a100-small`): the direct parts give the numbers
  above (frames: mean difference 0.001 of 255). The pass through stable-worldmodel's World and the
  cluster's eval code, replay on the first 25 tasks: success 100 %, 0 of 25 tasks differ from the
  direct rollout. The job was then killed for memory while building the World a second time for the
  no-action pass (16 GB is the most that partition gives; 25 envs take about half of it and the
  first World was not freed in time), so the no-action floor is not confirmed through the World.
  The check took 1 h there: EGL falls back to a software renderer on the slices.
- How much the hindsight goal says about the next action block, read from the true state (qpos and
  button states of 2,000 episodes; ridge and a 2 x 256 MLP, held-out episodes, the measurement of
  the goal-distance ablation): no goal 58 %, goal 1 / 2 / 3 / 5 / 10 frames after the context
  79 / 73 / 70 / 65 / 59 %, last frame of the episode 56 %. So the paper's default goal (the last
  frame) is expected to add nothing over no goal on this data, and a goal at the eval distance
  (5 frames) about 7 points.

### Runs, seed 0
Every run: `gpu-a100`, 20 h limit, evals at 30, 10, 5, 20, 3, 2, 1 iterations (plain CEM and
warm-start) and the head alone, code from the snapshot `/scratch/$USER/puzzle/code_20261130`
(`train/` and `warmstart/` are the files of the PointMaze snapshot of the same day).

| job | run | head input | training | whole job | state on 2026-12-02 15:17 |
|---|---|---|---:|---:|---|
| 1555170 | `puzzle_policy_mlp_c2k1_noact_seed0` | naive | 8.0 h | 10.4 h | done |
| 1555171 | `puzzle_policy_mlp_c2k1_noact_goalfinal_seed0` | + goal (last frame) | 13.8 h | 16.4 h | done |
| 1555172 | `puzzle_policy_mlp_c2k1_noact_delta_seed0` | displacement | 7.7 h | 10.0 h | done |
| 1555173 | `puzzle_policy_mlp_c2k1_noact_delta_goalfinal_seed0` | displacement + goal (last frame) | 12.9 h | 15.2 h | done |
| 1566314 | `puzzle_policy_mlp_c2k1_noact_goal5_seed0` | + goal (5 frames ahead) | | | pending |

- First submission (2026-11-30 15:42, jobs 1528187 to 1528190): all four failed within 2 s of their
  start on 2026-12-01 02:06. The clean-up of /scratch had removed the snapshot files that still
  carried a time stamp of August (`warmstart/utils.py`, `config/train/data/*.yaml`). No GPU time was
  used. The files were restored from commit c078e21 and every snapshot file was touched; the md5 of
  every code file equals the value of 2026-11-30. The four runs were resubmitted on 2026-12-01 14:19
  as the jobs above and started between 19:22 and 22:50 the same day.
- Smoke test of the chain (job 1533955, `gpu-a100-small`, `SMOKE=1 SMOKE_BATCH=32`, the + goal run):
  completed in 55 min. Staging, 10 x 20 batches at batch 32, the checkpoint check and the evals
  `cem3`, `policy` and `mean3` on 10 tasks all ran. Its success rates mean nothing after 200 batches.
- A goal frame makes training slower on this data: 13.8 h and 12.9 h against 8.0 h and 7.7 h for the
  same 67,309 steps (1.6 to 1.9 against 2.9 to 3.2 steps per second in the last epoch). The 15 evals
  take 2.2 to 2.4 h in every run.
- Job 1566314 (submitted 2026-12-02 13:07) is the + goal head with the goal at the distance of the
  eval goal: 5 frames (25 env steps) after the last context frame, not the last frame of the
  episode. Its config differs from the + goal config in `goal_source: offset`, `goal_offset: 5`,
  `goal_frame_only: true`, `goal_clip_frames: 12` and the names. A 12-frame clip fits at 141 of the
  191 clip starts of a 200-row episode, so this run trains on 73.8 % of the clips: about 49,700
  optimizer steps in its 10 epochs against 67,309.

### Results, seed 0 (read on 2026-12-02)
Success in % on the 100 held-out tasks, success = buttons and end effector (floor 1 %).
`puzzle_evals_delftblue.csv` has every eval with its planning time.

| eval | naive | + goal (last frame) | displacement | displacement + goal (last frame) |
|---|---:|---:|---:|---:|
| head alone | 4 | 9 | 6 | 12 |
| CEM, 1 iteration | 4 | 4 | 2 | 2 |
| CEM, 2 | 19 | 14 | 16 | 12 |
| CEM, 3 | 27 | 27 | 33 | 27 |
| CEM, 5 | 41 | 37 | 41 | 38 |
| CEM, 10 | 42 | 39 | 39 | 37 |
| CEM, 20 | 36 | 35 | 43 | 39 |
| CEM, 30 | 31 | 33 | 41 | 37 |
| warm-start, 1 iteration | 17 | 30 | 10 | 15 |
| warm-start, 2 | 35 | 35 | 15 | 22 |
| warm-start, 3 | 37 | 41 | 19 | 25 |
| warm-start, 5 | 39 | 43 | 26 | 29 |
| warm-start, 10 | 46 | 45 | 31 | 28 |
| warm-start, 20 | 47 | 41 | 36 | 31 |
| warm-start, 30 | 42 | 46 | 38 | 31 |

Training, in the order of the columns: validation prediction loss 0.00115 / 0.00117 / 0.00111 /
0.00119, validation policy loss 0.2668 / 0.2632 / 0.2695 / 0.2658, mean std of the latent
0.44 / 0.40 / 0.40 / 0.35. No run collapsed.

What the numbers show. This is one seed on 100 tasks, where one entry near 40 % has a standard
error of about 5 points, so none of this is a conclusion.
- Plain CEM reaches about 40 % at 5 to 10 iterations with every head input. More iterations do not
  add to it.
- The head alone solves 4 to 12 % of the tasks (9 and 12 with the last-frame goal, 4 and 6 without).
- With the naive and the + goal head, the warm-start is far above plain CEM at 1 to 3 iterations
  (17 and 30 against 4 and 4 at one iteration). From 5 iterations on it is higher in 7 of the 8
  entries, by 4 to 13 points.
- With the two displacement heads, the warm-start is above plain CEM only at the lowest iteration
  counts: at 1 iteration without the goal (10 against 2), at 1 and 2 iterations with it (15 against 2,
  22 against 12). From 5 iterations on it is below plain CEM in all 8 entries, by 3 to 15 points.
- The last frame as goal changes the validation policy loss by 0.004 (0.2668 to 0.2632, and 0.2695
  to 0.2658). This agrees with the measurement on the true state above, where the last frame adds
  nothing over no goal.

### Not done
- Job 1566314 (the + goal head with the goal 5 frames ahead) was pending on 2026-12-02 15:17.
- Seeds 1 to 4 of every run.
- The weight is Cube's and was not swept.
- Reference rows of SMWM, LeWM, PLDM, DINO-WM and LeWAM without SIGReg do not exist for this task.
  They are listed in `experiments/baselines/handover/runs_todo.tsv`.
