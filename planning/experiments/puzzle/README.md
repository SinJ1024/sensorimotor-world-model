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

## Run it (DelftBlue)
```bash
sbatch planning/experiments/puzzle/prepare_data.sbatch          # split (about 2.3 h on 8 CPUs)
sbatch planning/experiments/puzzle/check_task.sbatch            # task check on a GPU node
python3 planning/experiments/puzzle/make_configs.py --out /scratch/$USER/puzzle/configs --seeds 0
sbatch --job-name=puzzle-<variant>-s0 planning/experiments/puzzle/train_eval_puzzle.sbatch <run> 0 train \
    /scratch/$USER/puzzle/configs <planning dir> 30,10,5,20,3,2,1
```
`train_eval_puzzle.sbatch` is the PointMaze job script with the task constants, the data files and
the eval launcher changed; its header lists the arguments, the code-snapshot variables and the
smoke test.

## Status

### Checked on 2026-11-30
- Download and unpack: sha256 of the archive equals the Hub's; `puzzle_expert.h5` is 84,240,654,301
  bytes, 10,024 episodes of 200 rows, 57 columns.
- Split (DelftBlue job 1527923, compute-p1, 8 CPUs): `puzzle_expert_eval.h5` 4.96 GiB (1,002
  episodes) written in 8 min; `puzzle_expert_train.h5` (9,022 episodes) was still being written when
  this was noted. The job compares every small column in full and 300 sampled frames per file with
  the source and ends with `SPLIT DONE`: read its log before training.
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
- The pass through stable-worldmodel's World (`--world`, job 1528005 on `gpu-a100-small`) had not
  run yet when this was noted; that partition runs one job per user and allows 2 CPUs and 16 GB,
  so the World pass uses the first 25 tasks.
- How much the hindsight goal says about the next action block, read from the true state (qpos and
  button states of 2,000 episodes; ridge and a 2 x 256 MLP, held-out episodes, the measurement of
  the goal-distance ablation): no goal 58 %, goal 1 / 2 / 3 / 5 / 10 frames after the context
  79 / 73 / 70 / 65 / 59 %, last frame of the episode 56 %. So the paper's default goal (the last
  frame) is expected to add nothing over no goal on this data, and a goal at the eval distance
  (5 frames) about 7 points.

### Not done
- No model has been trained (the four configs and the job script are ready; the smoke test of the
  chain has not run).
- The weight is Cube's; SMWM / LeWM / PLDM / DINO-WM / LeWAM reference rows do not exist for this task.
