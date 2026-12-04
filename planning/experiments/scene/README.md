# OGBench Scene: our model, four head inputs

Scene (one cube, two buttons that lock the drawer and the window, a drawer and a window; the UR5e arm,
camera and 5-D action of Cube) as a planning task for the same pipeline as the paper's tasks. The
baselines on Scene (PLDM, DINO-WM, LeWAM without SIGReg, SMWM, LeWM) are run by the collaborator from
`experiments/baselines` (configs `scene_*`, `run_baseline.sh`). Since 2026-12-04 our own model on
Scene is run there as well, on the collaborator's account and not on ours: its 20 configs are in
`experiments/baselines/configs`, its rows in `handover/runs_todo.tsv`, and `run_baseline.sh` gives
its runs the 15 evals below. This folder holds the config generator, the task check and our
DelftBlue scripts (kept for reference).

## Data
- Source: stable-worldmodel's `scripts/data/collect_scene.py` data, Hugging Face
  `galilai-group/ogb_scene_single` (Lance, 37.6 GB, sha256 checked on DelftBlue on 2026-11-25):
  10,000 expert episodes of 201 frames at 224 px, stored as JPEG. Revision
  `fd76faa00136c3fd652f320c7b19a2e293f4089a` (the repo's main since 2026-06-04; our download of
  2026-11-25 matches it in every file's size and in both data files' sha256, checked against the
  Hub API on 2026-12-04).
- Our two h5 files are only on the DAIC share. On the user's decision of 2026-12-04 the collaborator
  builds her own from that revision with the converter versions we used
  (`experiments/baselines/HANDOVER.md`, "Building the Scene files"); the check there is the count of
  44 tasks solved at the start under the objects-only rule.
- `planning/scripts/convert_scene_lance.py` writes the LeWM h5 layout with every column in the
  env's own types and splits 90 / 10 by episode (seed 3072): `scene_single_expert_train.h5`
  (9,000 episodes, 128 GB) and `scene_single_expert_eval.h5` (1,000 episodes, 14 GB). The files are
  three times Cube's size per frame because the decoded JPEG noise compresses badly. Made on DAIC
  on 2026-11-28 (`experiments/baselines/prepare_scene_daic.sbatch`); on DelftBlue with
  `prepare_data.sbatch` (CPU, 16 cores).

## Planning eval and success rule
- `planning/config/eval/env/ogbscene.yaml`: start = the arm, cube, drawer and window state (`qpos`,
  `qvel`) and both button states of a held-out row; goal = the row 25 steps later in the same
  episode; budget 50; task seed 46025, CEM seed 56025 + training seed (the values that
  `run_baseline.sh` uses).
- Success, checked after every step: the cube within 4 cm of the goal row's, both buttons in the
  goal row's state, drawer and window within 4 cm, **and the end effector within 4 cm of the goal
  row's** (LeWAM's protocol). Without the last condition 44 of the 100 eval tasks are solved
  before they start (measured on the data, 2026-11-28): the expert seldom moves more than one object
  in 25 steps. `world.eef_threshold=.inf` gives the objects-only rule. Training does not depend on
  the rule; a change of rule only needs the evals to be repeated.
- `planning/scene_env.py` registers `swm/OGBSceneEEF-v0`: a subclass of the class that
  stable-worldmodel registers `swm/OGBScene-v0` with, adding the goal callable `set_goal_effector`
  and the `eef_threshold` kwarg (adapted from LeWAM's `lewam/envs/scene_env.py`, MIT). `eval.py`
  imports it when the config asks for the env; `run_eval.py` does the same for an eval.py that does
  not (the warm-start copy on the cluster). It checks the attributes the rule reads (`_pinch_site_id`,
  `_data`, `_mode`) after the first reset: OGBench builds the MuJoCo model there, and the first
  version, which checked them in `__init__`, stopped every Scene env with an error (found and fixed
  on 2026-12-04, before any Scene eval had run).
- `check_scene_task.py` (job `check_task.sbatch`: `gpu-v100`, 4 CPUs, 32 GB; the Puzzle check ran out
  of 16 GB on a `gpu-a100-small` slice) checks the task without a model: tasks solved before the
  start from the stored states, the replay of the data's actions, no action and random actions under
  both rules, directly and through stable-worldmodel's World and the eval code. **Run it and read it
  before any Scene eval is reported.**

## Training
`make_configs.py` writes the four head inputs of the paper's ablation (naive, + goal, displacement,
displacement + goal) for seeds 0-4. The base of each seed is the + goal config that
`experiments/baselines/make_configs.py` wrote: the paper's Cube seed-0 config of our model with the
dataset `scene_single_expert_train` and Scene names. Only `loss.policy.input`,
`loss.policy.goal_source` and the names change (checked as parsed YAML); the weight is Cube's (1),
not tuned for Scene. The + goal configs it writes are byte for byte those of the baselines folder.
On 2026-12-04 the 20 configs were compared on DelftBlue with the saved configs of the paper's Cube
runs of the same head input and seed: only the data name, the run names, the environment label and
the Hydra header differ. The collaborator's configs come from

```bash
cd planning/experiments/scene
python3 make_configs.py --out ../baselines/configs --manifest ../baselines/configs/runs.tsv
```

which writes the 20 configs into the baselines folder and merges their rows into its `runs.tsv`
(methods `policy`, `policy_goal`, `policy_delta`, `policy_delta_goal`).

## Run it on our DelftBlue account (not used: the runs are on the collaborator's account)
```bash
sbatch planning/experiments/scene/prepare_data.sbatch                  # only if the h5 files are not there
sbatch planning/experiments/scene/check_task.sbatch                    # task and rule check on a GPU node
python3 planning/experiments/scene/make_configs.py --out /scratch/$USER/scene/configs
sbatch --job-name=scene-<variant>-s<S> planning/experiments/scene/train_eval_scene.sbatch <run> <S> train \
    /scratch/$USER/scene/configs <planning dir> 30,10,5,20,3,2,1
python3 planning/experiments/puzzle/collect_puzzle_evals.py /scratch/$USER/smwm-warmstart-eval/ogbscene > scene_evals_delftblue.csv
```
`train_eval_scene.sbatch` is `experiments/puzzle/train_eval_puzzle.sbatch` with Scene's constants:
training, then 15 evals (`cem<n>`, the head alone `policy`, warm-start `mean<n>` for n = 30, 10, 5,
20, 3, 2, 1), 24 h wall time (`resume` continues a training cut by the limit). Expected cost per run
about the Cube runs' (training about 14.5 h on an A100, plus the evals); not measured on Scene.

## Status
2026-12-04: nothing trained or evaluated. On the user's word none of our Scene runs is submitted on
our account; they are in the collaborator's handover. `check_scene_task.py` passed on a DelftBlue
login node on a 3-episode Scene file (`/scratch/jingyuansun/scene_check/out/scene_single_expert.h5`,
10 tasks, the World part on the first 3): replay 90 % under both rules, no action 30 % with the
objects-only rule and 20 % with the end effector (the tasks solved before the start), random 40 % /
20 %. Through the World, replay and no action gave the same result per task as the direct rollout,
both with the paper's eval.py copy and with the repo's `planning/eval.py`. Not run yet: the check on
the full eval file (100 tasks; a GPU node with 32 GB, part of the collaborator's checks) and
`train_eval_scene.sbatch`.
