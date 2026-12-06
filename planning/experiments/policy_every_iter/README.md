# Policy actions in every CEM iteration

## Question

The paper's warm-start puts the policy head's proposal into CEM once, as the initial mean. Its success first
rises with the CEM iterations and then falls (paper's head with goal, 5 seeds, the paper's tasks):

| | best budget | 30 iterations | seeds below their own best at 30 |
|---|---|---|---|
| Push-T | 86.6 at 10 | 81.6 | 5 of 5 (by 4 to 9 points) |
| Cube | 91.4 at 20 | 88.8 | 4 of 5 (by 3 to 6) |
| Reacher-PD | 73.6 at 3 | 62.0 | 5 of 5 (by 10 to 19) |

Plain CEM falls as well on Cube (83.6 at 10, 78.2 at 30) and Reacher-PD (72.6 at 2, 65.2 at 30), not on
Push-T. Seed 0, the run used here: warm-start 84 / 87 / 83 / 80 at 5 / 10 / 20 / 30 iterations on Push-T,
90 / 92 / 91 / 89 on Cube, 73 / 73 / 62 / 59 on Reacher-PD.

Hypothesis: CEM pulls the plan to actions the world model has not seen. Its cost is not reliable there, and
every further iteration pulls the plan further out. The test: bring the policy's actions, which come from the
training data, back into every CEM iteration, and measure directly how far the plans leave the training
data.

## What the code does

All options are off by default; the paper's evaluations are unchanged (`policy_cem.py`, `eval.py`).

| eval config | effect |
|---|---|
| `warmstart.policy_samples: K` | In every iteration candidates 1..K come from the policy: candidate 1 is the proposal itself, candidates 2..K are CEM's noise draws centred on the proposal instead of the mean (same std). Elites are still chosen by the world model's cost. |
| `warmstart.policy_anchor: b` | Before every iteration the mean moves the fraction b back to the proposal: mean <- (1 - b) mean + b proposal. CEM returns its last elite mean, as usual. |

With the warm-start (`mode: mean`) both act from the second iteration on: in the first the mean already is the
proposal, and the first iteration stays the warm-start's, bit for bit. So `inj<K>_<n>` and `pull<b>_<n>` differ
from `mean<n>` only in iterations 2 to n.
| `eval.diagnostics: true` | `episodes.json`: success of each of the 100 tasks. `cem_trace.npz`: every CEM iteration of both planning calls of every task. |

The trace records, per iteration: the world model's cost of the current mean, of the best candidate and of
the elites; the CEM std; and four numbers for the mean. At the end it records the same four numbers for the
returned plan and for the proposal, and scores both once more with the world model. The four numbers:

- `dist_policy`: RMS distance from the proposal (standardized action units).
- `out_of_range`: share of action values outside the range of the run's training file.
- `maha`: squared Mahalanobis distance of each 5-step action block (the token the forward model reads) from
  the training file's blocks, divided by the block size. Its mean over the training blocks is 1; their median
  is lower (0.44 on Push-T: the training blocks have heavy tails).
- `maha_over_q99`: share of blocks beyond the training blocks' own 99th percentile of that distance; 1 % for
  training-like blocks.

The reference blocks are 500,000 random 5-step windows of the run's training file, standardized as in
training (`action_block_reference`). The eval log prints their 99th percentile and range.

The new CEM loop (`_solve_guided`) is stable-worldmodel 0.0.6's `CEMSolver.solve`, line for line, plus the
two options and the trace. A unit test (outside the repository) compared it with the installed 0.0.6 solver
and with the previous `policy_cem.py`. Plain CEM through the new loop gives the same plans bit for bit, with
and without a head. So does the warm-start. The earlier `inject` mode gives the same plans as before: it is now
`policy_samples: 1` with CEM's own initialisation, and the wrapper class it used is gone. The trace never
changes a plan. `K` and `b` act as described above.

## Design

| | |
|---|---|
| runs | seed 0 of the paper's head with goal: `pusht_`, `reacher_mix_`, `cube_policy_mlp_c2k1_noact_goalfinal_seed0` |
| `mean<n>` | the paper's warm-start, n = 5, 10, 20, 30: the control, and with `cem<n>` the check |
| `cem<n>` | plain CEM, n = 10, 30 |
| `inj1_<n>` | the proposal as one candidate in every iteration (from the second on: in the first it is the mean): the literal "policy actions in every iteration" |
| `inj30_<n>` | 30 of the 300 candidates of every iteration from the policy (as many as there are elites) |
| `pull0p5_<n>` | before every iteration from the second on, the mean moves halfway back to the proposal |
| `rep30` | `mean30` evaluated a second time with the same settings: the tasks that change between two identical evals, the noise of the paired comparisons |
| diagnostics | on for every label (`episodes.json`, `cem_trace.npz`) |
| tasks | the paper's 100 tasks and CEM seeds (Push-T 44025 / 54025, Reacher-PD 43025 / 53025, Cube 45025 / 55025), goal 25 steps ahead, budget 50 steps |
| everything else | as in the paper: 300 samples, top 30, initial std 1, horizon 5 blocks of 5 steps |

The paper's tasks are used because the fall to explain was measured on them. No setting is chosen for the
paper here. If a variant is adopted later, its value of K or b has to be confirmed on other tasks or seeds.

What the hypothesis predicts, written down before the run:

- Control: from 5 to 30 iterations the returned plans leave the training blocks (`maha_over_q99` and
  `out_of_range` rise). The world model scores most of them below the proposal, while the success falls. Tasks
  lost between the best budget and 30 iterations are further out at 30 than tasks solved at both.
- `inj1`: almost no change. One candidate in 300 can move the elite mean by at most 1/30. It also has to beat
  the elites on the same model cost that, by the hypothesis, prefers the plans outside the data.
- `inj30`: helps only if the model scores the policy's region better than where CEM went. Then the fall would
  be a search problem (CEM loses plans it rates well), not a problem of unseen actions.
- `pull0p5`: the plan stays close to the proposal. If the hypothesis holds, the fall disappears. Part of the
  gain at 5 to 10 iterations may be lost.
- `rep30`: the same tasks solved as by `mean30`, or a few changed. In the CPU test two runs of the same eval
  were identical in the first planning call and differed from the second on (small numerical differences
  between processes, then 25 steps of contact). The paper's repeated evals differ by 0 to 3 points.

## Decision rule (fixed before the results)

1. **Checks.** Each `mean<n>` and `cem<n>` must be within 3 points of the paper's seed-0 number. Push-T:
   84 / 87 / 83 / 80 and 80 / 79. Cube: 90 / 92 / 91 / 89 and 86 / 77. Reacher-PD: 73 / 73 / 62 / 59 and
   68 / 65. If one is not, the job does not plan like the paper's evals; find the cause first. Repeated evals
   of one run agree within 0 to 3 points (42 of 55 repeats in the paper's results are identical).
2. **Hypothesis.** Supported by this run if, on at least two of the three tasks, (a) the share of returned
   blocks beyond the training blocks' 99th percentile rises from 5 to 30 iterations in the control, and (b)
   the tasks lost between the control's best budget and 30 iterations have a higher share at 30 than the tasks
   solved at both. Otherwise it is not supported by this run, and the fall needs another explanation (the
   model's errors inside the training data, or CEM's std). The share of values outside the training range is
   reported next to it. On Reacher-PD, whose training actions end at ±1.8 standardized units, it is the more
   direct measure. A task where the two measures disagree counts as not supported, and the disagreement is
   reported. If more than half of the lost tasks also change between `mean30` and `rep30`, they are mostly
   noise and (b) is not read on that task.
3. **Variants.** A variant stops the fall on a task if, at 30 iterations, it is at most 2 points below the
   control's best budget and wins more of the same 100 tasks than it loses against `mean30`, by more tasks than
   change between `mean30` and `rep30`. It is worth more
   seeds only if it stops the fall on at least two tasks and loses no more than 3 points at 5 or 10
   iterations. Then seeds 1-4 of that variant and the control follow (about 4 x 2 GPU h per task, on the
   user's word). One seed decides nothing on its own: 100 tasks carry about 5 points of noise, which is why
   the collector reports the paired task counts and an exact sign test.
4. `pull0p5` tests a single anchor strength. If it stops the fall but loses the gain at low budgets, a
   weaker anchor was not tested: no conclusion about anchoring.

## Cost

19 evals per run. Earlier single evals on gpu-a100, start-up included: Push-T 4.3 to 6.7 min, Cube 7.1 to
10.2 min, Reacher-PD 3.5 to 8.6 min (head-architecture and action-scaler measurements). The trace adds a few
seconds per eval. Estimated GPU time: Push-T about 1.8 h, Reacher-PD about 2.1 h, Cube about 2.7 h, so about
6.6 GPU h for the three tasks and about 3.9 GPU h for Push-T and Reacher-PD alone. Time limits: 10 min per
eval (12 on Cube) plus 20 min: 3 h 30 min, 3 h 30 min and 4 h 08 min. A job that hits its limit can be
submitted again: labels with a result are skipped.

## Files

- `eval_policy_every_iter.sbatch`: one evaluation-only job for one run (`<run> <eval env> <training seed>`).
  `ITERS`, `CEM_ITERS`, `VARIANTS` (`inj<K>`, `pull<b>`) and `REPEAT` (`rep<n>`, empty for none) set the
  labels. `LIST_LABELS=1` prints the labels. `DRY_RUN=1` writes the configs and prints the commands without
  Slurm.
- `check_configs.py`: composes every `eval.yaml` the way `eval.py` does and compares it with `variant.json`
  and the paper protocol before the evals (eval Python, Hydra). With `--result` it checks one finished eval:
  the settings named in `metrics.json`, and `episodes.json` and `cem_trace.npz`. A result that fails is set
  aside as `metrics.unexpected.json`.
- `submit_policy_every_iter.sh`: dry run by default, `SUBMIT=1` to submit. Settings: `TARGETS`, `SEEDS`,
  `ITERS`, `CEM_ITERS`, `VARIANTS`, `REPEAT`, `WALL`. It checks runs, data, code and the queue, and skips runs that are
  complete or queued. When submitting, it freezes its `planning/` into
  `/scratch/$USER/smwm-policy-every-iter/code/<timestamp>/planning` and gives the jobs that copy.
- `collect_policy_every_iter.py`: read-only, needs numpy. CSV of every label (the first job with a result):
  success rate, the paper's number, a summary of the trace. On stderr per task: the success table with the
  check, paired comparisons (tasks won / lost, sign test; `rep30` against `mean30` first, the noise), the trace
  by label, and the trace of the tasks lost in the control's fall against the tasks kept.

Results: `/scratch/$USER/smwm-policy-every-iter/<eval env>/<run>/job_<id>/<label>/`. Logs:
`~/smwm-logs/everyiter-<run>-<job>.out`.

## Run (DelftBlue)

Queued jobs may read the checkout, so the code is taken from the pushed commit without a pull:

```bash
cd ~/sensorimotor-world-model && git fetch origin
S=/scratch/$USER/policy_every_iter/code_$(date +%Y%m%d); mkdir -p $S
git archive origin/main planning | tar -x -m -C $S && git rev-parse origin/main > $S/BASE_COMMIT
bash $S/planning/experiments/policy_every_iter/submit_policy_every_iter.sh              # dry run
SUBMIT=1 bash $S/planning/experiments/policy_every_iter/submit_policy_every_iter.sh     # 3 jobs
~/conda-envs/biased-dreams-dreamer/bin/python $S/planning/experiments/policy_every_iter/collect_policy_every_iter.py every_iter.csv
```

`tar -m` gives the files new modification times: /scratch deletes files by age. `TARGETS="pusht reacher_mix"`
submits the two cheaper tasks only.

## Status

Prepared and tested on 2026-12-06. Nothing has been submitted.

- Unit test on the Mac (outside the repository, with stable-worldmodel 0.0.6's `CEMSolver` copied from
  DelftBlue; 32 checks). Plain CEM through the new loop, the warm-start and the old `inject` mode give the same
  plans as before, bit for bit. `K` and `b` act as described, from the second iteration of the warm-start on.
  The trace matches a computation by hand. The reference blocks stay inside episodes. Wrong settings are
  refused.
- DelftBlue login node, the real eval pipeline on the CPU with the job script's configs (2 tasks, 2 CEM
  iterations): Push-T `mean`, `cem`, `inj1`, `inj30`, `pull0p5`; Reacher-PD and Cube `mean`. Every result
  passed `check_configs.py --result`, and the collector read them. In a second Push-T run with the final code,
  the first iteration of `inj1`, `inj30` and `pull0p5` equals the warm-start's. The two runs of `mean` were
  identical in the first planning call and differed from the second on (hence `rep30`).
- Dry runs on DelftBlue: 19 configs per run as intended (`check_configs.py`); the submit script lists 3 jobs
  with 57 evals.

The reference blocks (eval log, `action-block reference`):

| training file | blocks | median / 99th percentile of `maha` | range of the standardized actions |
|---|---|---|---|
| `pusht_expert_train` | 500,000 | 0.44 / 7.34 | -7.1 to 9.8 |
| `reacher_mix_train` | 497,470 | 0.98 / 2.20 | -1.8 to 1.8 |
| `cube_single_expert_train` | 497,470 | 0.63 / 8.61 | -3.5 to 3.4 (one dimension -1.6 to 1.6) |

The Reacher-PD and Cube files have the same layout (9,000 episodes of 201 steps, the last action of each
empty), hence the same number of blocks. CEM's initial std is 1 standardized unit, so on Reacher-PD a
candidate value beyond ±1.8 already lies outside every training action.
