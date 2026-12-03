# Initial sigma of the policy warm-start

## Question

CEM draws its candidates as mean + sigma * noise. sigma starts at `solver.var_scale`, which is 1.0
(`config/eval/base.yaml`) in every eval so far, plain CEM and warm-start alike. After each iteration it
becomes the standard deviation of the 30 elites (no floor), and the final mean is returned (stable-worldmodel
`solver/cem.py`, identical at tags 0.0.5 and 0.1.0; 0.0.6 lies between them). The warm-start
(`policy_cem.py`, mode `mean`) replaces only the initial mean by the head's proposal: it uses where the head
points, not how accurate the head is.

sigma = 1 is the whole spread of the standardized actions. The held-out RMS error of the paper's head
(square root of the validation policy loss, same units) is much smaller on some tasks:

| | Push-T | Cube | Puzzle | TwoRoom | Reacher-PD |
|---|---:|---:|---:|---:|---:|
| RMS error of the head | 0.36 | 0.52 | 0.51-0.52 | 0.95 | 0.93 |

The paper's warm-start gain lies at 1 to 10 CEM iterations, where the initial sigma matters most: in the
directions the cost does not constrain, the elite standard deviation hardly shrinks, so sigma sets the scale
of the search for several iterations. Two questions: does another initial sigma change the warm-start, and
does plain CEM itself prefer sigma = 1?

What the existing results already say (policy + goal, 5 seeds): the warm-start at one iteration is never
below the head alone (25 dataset-seed pairs), so sigma = 1 does not destroy the proposal. On Puzzle (one
seed) the warm-start of the two displacement heads is below plain CEM from 5 iterations on, although their
one-step loss equals that of the other heads: a smaller sigma would not help there, a larger one might.

## Design

| | |
|---|---|
| runs | seed 0 of the paper's head (+ goal): Push-T and Cube (default targets `pusht`, `cube`); optional: Puzzle + goal (`puzzle`) and Puzzle displacement + goal (`puzzle_dz`) |
| warm-start | sigma 0.25, 0.5, 1, 2 x 1, 5, 10, 30 iterations: 16 evals (the head's RMS error, 0.36 / 0.52, lies inside the grid) |
| plain CEM, same model | sigma 0.5, 1, 2 x 5, 30 iterations: 6 evals |
| tasks | 100 validation tasks: task seed = the paper's + 50000 (Push-T 94025, Cube 95025, Puzzle 98025), same held-out episodes, goal 25 steps ahead, budget 50 steps; the collector prints the expected overlap with the paper's tasks |
| check | `paper_mean5_s1`, `paper_cem5_s1`: the paper's tasks at sigma 1 must give the paper's seed-0 numbers (Push-T 84 / 68, Cube 90 / 82, Puzzle + goal 43 / 37, Puzzle dz + goal 29 / 38) within 3 points |
| everything else | as in the paper: eval code `~/smwm-jobs/warmstart` (Puzzle: its snapshot `/scratch/$USER/puzzle/code_20261130`), CEM seed = base + training seed, 300 samples, top 30, horizon 5 blocks of 5 steps |

sigma is chosen on the validation tasks, never on the paper's 100 tasks. All settings of a label are written
into its `eval.yaml` (no command-line overrides) and its `sweep.json`; `check_configs.py` composes every
`eval.yaml` the way `eval.py` does and stops the job before the first eval if a setting differs.

## Decision rule (fixed before the results)

- The warm-start's sigma changes only if one value beats sigma = 1 on both Push-T and Cube at 1 to 10
  iterations by clearly more than about 10 points and is not worse at 30 iterations. About 10 points is the
  noise of one seed on 100 tasks: the eval stores only the rate, so two evals cannot be compared task by task.
- Then: evaluate that sigma with 5 seeds on the paper's 4 goal-directed sets and the paper's tasks
  (warm-start only: 4 x 5 x 7 budgets = 140 evals, about 15 GPU h, no training). The main table, the
  warm-start figure and the numbers in the abstract change.
- If plain CEM is clearly better at another sigma, SMWM and LeWM need the same sweep before any comparison
  changes.
- Otherwise sigma stays 1 and the sweep goes to the appendix as a robustness result.

## Cost

One job per target, 24 evals (22 on the validation tasks + 2 checks). Single evals took 4.3 to 6.7 min on
Push-T, 7.1 to 10.2 min on Cube and 8 to 9 min on Puzzle in earlier jobs; start-up, model loading and the 100
environments dominate (planning itself takes 3.2 s per call at 1 iteration and 95 s at 30). Estimated job
length: Push-T 2 to 2.5 h, Cube 3 to 3.5 h, Puzzle about 3.5 h per head, so about 6 GPU h for the default
targets and about 7 more for both Puzzle heads (estimates, not measured for this job). Time limits: 5 h, 7 h,
6 h. A job that hits its limit can be submitted again: labels with a result are skipped.

## Files

- `eval_sigma_sweep.sbatch`: one evaluation-only job for one run (`<run> <eval env> <training seed>`); the
  grid comes from `SIGMAS`, `WARM_ITERS`, `CEM_SIGMAS`, `CEM_ITERS`. `LIST_LABELS=1` prints the labels,
  `DRY_RUN=1` writes the configs and prints the commands without Slurm.
- `check_configs.py`: the config check the job runs first (eval Python, Hydra).
- `submit_sigma_sweep.sh`: dry run by default, `SUBMIT=1` to submit; `TARGETS`, `SEED`, `WALL`. Checks
  runs, data, eval code and the queue first; skips targets that are complete or queued.
- `collect_sigma_sweep.py`: read-only, standard library only. CSV of every label (first job with a result),
  and on stderr per run the grid of success rates, the check against the paper's numbers and the eval time.

Results: `/scratch/$USER/smwm-sigma-sweep/<eval env>/<run>/job_<id>/<label>/`; logs:
`~/smwm-logs/sigma-<run>-<job>.out`.

## Run (DelftBlue)

```bash
cd ~/sensorimotor-world-model && git pull --no-rebase --no-edit
bash planning/experiments/sigma_sweep/submit_sigma_sweep.sh                       # dry run
SUBMIT=1 bash planning/experiments/sigma_sweep/submit_sigma_sweep.sh              # Push-T + Cube: 2 jobs
TARGETS="puzzle puzzle_dz" SUBMIT=1 bash planning/experiments/sigma_sweep/submit_sigma_sweep.sh   # optional
python3 planning/experiments/sigma_sweep/collect_sigma_sweep.py sigma_sweep.csv   # summary on stderr
```

The scripts need nothing else from the checkout, so they also run from a copy of this folder (for example
`/scratch/$USER/sigma_sweep/code_<date>/`): the submit script passes its own folder to the jobs. Use a copy
when a pull is not wanted, e.g. while queued jobs read code from the checkout. The eval code itself is
`~/smwm-jobs/warmstart`, whose `jepa.py`, `module.py`, `utils.py` and `config/` are links to the checkout:
the two checks on the paper's tasks show whether it still plans like the paper's evals.

## Status

Prepared on 2026-12-04; nothing submitted. Tested on the Mac (bash 3.2: dry runs, skipping, error paths,
the sbatch command lines, the collector on made-up results) and on DelftBlue in a temporary folder that was
removed afterwards: dry runs with the real runs, data and eval code for Push-T, Cube and Puzzle dz + goal;
`check_configs.py` composed all 72 configs with the eval environment's Hydra as intended and reports a
wrong `var_scale`; the installed stable-worldmodel is 0.0.6, whose CEM uses `var_scale` as the initial
standard deviation whether or not an initial mean is given; the submit dry run lists the 2 default and the
2 Puzzle jobs. Not tested: a GPU eval through this job (the two checks on the paper's tasks are its first
evals). The paper's seed-0 evals of the Push-T and Cube runs ran on gpu-a100 (jobs 1241942, 1241973), like
this job.
