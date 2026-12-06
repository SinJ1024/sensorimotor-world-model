# Action scaler of the planning eval (Reacher-PD)

## Question

The models were trained on actions standardized with the training file's mean and std
(`train.py`, `utils.get_column_normalizer`). The planning eval standardizes them with a StandardScaler
fitted on the planning file instead (`eval.py`, `fit_processors`). stable-worldmodel 0.0.6 uses this
scaler for the action history given to the model and, with `inverse_transform`, for every planned action
sent to the env (`WorldModelPolicy._prepare_info`, `get_action`). The model scores a plan `x` as the
actions `x * std_train + mean_train`. The env executes `x * std_eval + mean_eval`.

Action statistics, measured on DelftBlue on 2026-12-05:

| file | mean | std |
|---|---|---|
| `reacher_eval.h5` (the planning file of Reacher-PD runs) | 0.0002, -0.0001 | 0.5781, 0.5766 |
| `reacher_mix_train.h5` (the training file of Reacher-PD runs) | 0.0002, -0.0003 | 0.5547, 0.5631 |

On Reacher-PD the arm therefore gets every planned action 4.2 % / 2.4 % larger (per joint) than the
model scored it. On the other tasks the two files' stds differ by less than 1 %, and their means by
less than 2 % of a std: TwoRoom, Push-T, Cube, Reacher-Random, PointMaze-Large and Puzzle (Scene was
not measured).

The policy head's proposal is converted exactly between the two scalings (`policy_cem.py`). So the
head alone is unaffected, and the warm-start starts from the right actions. Its CEM refinement has the
same mismatch as plain CEM.

`eval.py` has an option for this. `eval.action_stats: train` fits the action scaler on the run's
training file (`fit_train_action_scaler`). With it, the warm-start conversion becomes the identity
(scale 1, shift 0: checked on DelftBlue). The default `eval.action_stats: eval` is the paper protocol
and is unchanged, so every existing and queued eval keeps its meaning. `metrics.json` names the
statistics of each eval (`"action_stats"`), and `eval.log` prints the mean and std that were used.

How much do the Reacher-PD numbers of the paper move?

## Design

| | |
|---|---|
| runs | seed 0 of the main table's methods on Reacher-PD: SMWM (`reacher_mix_inverse_seed0`), LeWM (`reacher_mix_sigreg_seed0`), ours (`reacher_mix_policy_mlp_c2k1_noact_goalfinal_seed0`) |
| evals | `train_cem30`, `train_cem10`, `train_cem5` for every run; `train_mean30`, `train_mean10`, `train_mean5` (warm-start) for ours. All use `eval.action_stats=train`. |
| checks | `paper_cem5` (and `paper_mean5` for ours) in the paper's setting. Each must give the paper's seed-0 number. |
| tasks | the paper's 100 tasks (task seed 43025), CEM seed 53025 + training seed, goal 25 steps ahead, budget 50. No setting is chosen here, so the paper's tasks are the right ones. |
| everything else | as in the paper: 300 samples, top 30, horizon 5 blocks of 5 steps, initial std 1 |
| paper numbers | `paper_reacher_mix.csv`: every `cem<n>` / `mean<n>` eval behind the paper's Reacher-PD numbers (30 runs). Copied on 2026-12-05 from `~/Downloads/iclr2027/results/h1_evals_all.csv` with the paper's rule: the warm-start pipeline first, then the first job. |

All settings of a label are written into its `eval.yaml` (no command-line overrides) and its
`scaler.json`. `check_configs.py` composes every `eval.yaml` the way `eval.py` does, and stops the job
before the first eval if a setting differs.

After each eval the job checks that `metrics.json` names the intended statistics. Code without the
option would silently ignore the key; such a result is set aside as `metrics.unexpected.json`.

The jobs run `eval.py` of a frozen copy of the repository's `planning/`, not `~/smwm-jobs/warmstart`
(the paper's eval code). For the runs here, the two differ only in this option, the model-type dispatch
(DINO-WM, LeWAM) and the Puzzle / Scene env registration. `policy_cem.py` is identical. The checks show
whether the copy still plans like the paper's evals.

## Decision rule (fixed before the results)

1. **Checks.** Each `paper_` label must be within 3 points of the paper's seed-0 number: `cem5` is
   SMWM 79, LeWM 71 and ours 75; `mean5` is ours 73. If one is not, the job does not plan like the
   paper's evals. Find the cause before comparing anything.
2. **Effect.** For each of the 12 cells, take d = train − paper. The tasks and CEM seeds are the same,
   but a different action scale changes every trajectory. So a single cell can move by several points
   with no systematic effect.
   - **No effect beyond one seed's noise:** the mean of d is within ±3 points and no cell moves by more
     than 10. The paper's numbers stay. The measured effect can be stated in one appendix sentence.
     `eval.py` keeps `eval` as its default.
   - **Otherwise:** run seeds 1-4 of the same cells (12 jobs, about 6 GPU h). The proposal is then to
     redo the Reacher-PD column of the main table with `eval.action_stats=train` for every method. On
     the user's word, the appendix cells can follow, about 13 GPU h more:
     - the iteration curves: `ITERS=1,2,3,20` for the same three methods, about 7 GPU h;
     - the four head inputs: `TARGETS="policy policy_delta policy_delta_goal" ITERS=30`, about 6.5 GPU h.

     The LeWAM baseline on Reacher-PD is outside the paper's tables.

## Cost

Single Reacher-PD evals of h1 runs took the following wall time on gpu-a100, start-up included (jobs
1158551 and 1212250 of the paper's evals, 1428296 of the head-architecture sweep):

- plain CEM: 3.5 to 6.6 min;
- warm-start: 6.2 to 8.6 min.

| | evals | GPU time |
|---|---|---|
| seed 0, default targets | 16 (3 jobs) | about 1.5 GPU h |
| seeds 1-4, same cells | 64 (12 jobs) | about 6 GPU h |

The time limit per job is 10 min per eval + 20 min, and at least 1 h. A job that hits its limit can be
submitted again: labels that already have a result are skipped.

## Files

- `eval_action_scaler.sbatch`: one evaluation-only job for one run (`<run> <eval env> <training seed>`).
  `ITERS` sets the iterations of the `train_` labels. `LIST_LABELS=1` prints the labels. `DRY_RUN=1`
  writes the configs and prints the commands without Slurm.
- `check_configs.py`: the config check that the job runs first (eval Python, Hydra).
- `submit_action_scaler.sh`: a dry run by default; `SUBMIT=1` to submit. Settings: `TARGETS`, `SEEDS`,
  `ITERS`, `WALL`. It checks runs, data, code (the `eval.action_stats` option) and the queue first, and
  skips runs that are complete or queued. When submitting, it freezes its `planning/` into
  `/scratch/$USER/smwm-action-scaler/code/<timestamp>/planning` (with the commit) and gives the jobs
  that copy.
- `collect_action_scaler.py`: read-only, standard library only. It writes a CSV of every label (the
  first job with a result) with the paper's number, the difference and the action std used. On stderr
  it prints the per-run table, the checks and the mean difference.
- `paper_reacher_mix.csv`: the paper's numbers (see Design).

Results: `/scratch/$USER/smwm-action-scaler/reacher/<run>/job_<id>/<label>/`. Logs:
`~/smwm-logs/scaler-<run>-<job>.out`.

## Run (DelftBlue)

Queued jobs may read the checkout: `~/smwm-jobs/warmstart` links `jepa.py`, `module.py` and `config/`
to it. So do not pull while jobs wait. A `git archive` copy of the pushed commit avoids the pull:

```bash
cd ~/sensorimotor-world-model && git fetch origin
S=/scratch/$USER/action_scaler/code_$(date +%Y%m%d); mkdir -p $S
git archive origin/main planning | tar -x -m -C $S && git rev-parse origin/main > $S/BASE_COMMIT
bash $S/planning/experiments/action_scaler/submit_action_scaler.sh              # dry run
SUBMIT=1 bash $S/planning/experiments/action_scaler/submit_action_scaler.sh     # seed 0: 3 jobs
python3 $S/planning/experiments/action_scaler/collect_action_scaler.py > action_scaler.csv   # summary on stderr
```

`tar -m` gives the files new modification times: /scratch deletes files by age.

## Status

Prepared and tested on 2026-12-05. Nothing has been submitted.

On the Mac, with stubs for Slurm, the eval Python and `module`, the following were tested:

- the label lists and the input errors;
- dry runs and the stub job;
- skipping labels with a result, and resubmitting;
- a result planned with the wrong statistics (set aside, exit 6);
- code without the option (refused);
- missing runs and data;
- the collector;
- the submit dry run, the queue check, the frozen copy and the sbatch command lines.

Bug found and fixed: `ITERS` with commas cannot go into `--export`, so it now reaches the job through
`ALL`.

On DelftBlue, in a temporary folder that was removed afterwards, with the real runs, data and eval
environment:

- dry runs for the three seed-0 runs;
- `check_configs.py`: 16 of 16 configs as intended, and a wrong `action_stats` is reported;
- the submit dry run: 3 jobs, 16 evals;
- the statistics above. The training-file scaler equals `policy_cem.train_action_stats` to 3e-7
  (sample vs population std). The warm-start conversion is the identity with it, and 0.960 / 0.977
  with the planning-file scaler;
- three CPU evals on the login node (2 tasks, 1 CEM iteration), plain CEM and warm-start with `train`,
  plain CEM with `eval`. Each printed its scaler and wrote `"action_stats"` into `metrics.json`.
