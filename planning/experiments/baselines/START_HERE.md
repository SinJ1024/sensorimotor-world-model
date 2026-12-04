# Baseline runs and our model on Scene: start here

Thank you for running these experiments: the baselines, and our own model on the Scene task. This
page says what to get and what to run. The details (environments, data, protocol, checks, what to
send back) are in [`HANDOVER.md`](HANDOVER.md) in the same folder.

**The project in two sentences.** We train world models with different regularizers on offline
data and compare them by planning with CEM towards a goal image on eight tasks. The baselines below
are trained and evaluated with exactly the same data, training budget and planner as our own runs,
so that the numbers can go into one table.

## 1. Get the code

```bash
git clone https://github.com/SinJ1024/sensorimotor-world-model.git
cd sensorimotor-world-model
git checkout baselines-v1
```

Everything needed is under `planning/`. Please use this tag for every run, so that all numbers come
from the same code; if we fix something, we will send you a new tag.

## 2. Set up once

1. Two Python environments, one for training and one for evaluation: package lists in
   `handover/requirements_train_env.txt` and `handover/requirements_eval_env.txt`
   (`stable-worldmodel` must be 0.0.6). The evaluation renders with MuJoCo through EGL, so it also
   runs on a GPU node.
2. DINOv2 weights (`facebook/dinov2-small`) in the Hugging Face cache, if the compute nodes have no
   internet (`HANDOVER.md`, section 2).
3. The data: 16 files, about 415 GB, in one folder. Please build all of them yourself with the
   steps of `HANDOVER.md`, section 2 ("Building the other files" and "Building the Scene files"):
   about 154 GB of downloads from Hugging Face and OGBench, CPU jobs of about 5 hours in all, and
   about 3 GPU hours to render PointMaze-Large and to generate Reacher-PD again. While a dataset is
   built, its downloads and unpacked files need up to 300 GB more. Each step uses the revision,
   script and arguments that made our files, and `data_fingerprint.py` shows whether yours equal
   ours.
4. The checks of `HANDOVER.md`, section 4, in this order: the short test of the whole chain (under
   an hour), one finished run repeated (`pusht_pldm_seed0`: we obtained 73 / 69 / 60 at CEM 30 / 10 /
   5), the Scene task check (at least 32 GB of RAM), and the short test with one of our Scene runs.

## 3. What to run

Five baselines on eight tasks, and our model with its four head inputs on Scene, five seeds each,
minus what is already done: **137 runs, about 1,270 GPU hours** (one GPU per run; add 10 to 15 % for
failed starts). Of these, 117 runs (about 1,020 h) are baselines and 20 runs (about 256 h) are ours.
One run = train one model for 10 epochs, then evaluate it with CEM at 30, 10 and 5 iterations (a run
of our model gets 15 evaluations, also with the policy head; the script does this by itself):

```bash
export DATA=/path/to/data OUT=/path/to/output
export TRAIN_PY=/path/to/train-env/bin/python EVAL_PY=/path/to/eval-env/bin/python
bash planning/experiments/baselines/run_baseline.sh <run>
```

The runs are the rows of `handover/runs_todo.tsv` (run name, method, task, seed, the three data files
it reads, and its expected GPU hours). Please go tier by tier:

| tier | what | runs | GPU hours |
|---|---|---:|---:|
| 1 | seed 0 wherever there is no result yet | 21 | 194 |
| 2 | seeds 1 and 2 (three seeds everywhere) | 58 | 540 |
| 3 | seeds 3 and 4 (five seeds everywhere) | 58 | 540 |

If the budget runs short, stopping after tier 2 still gives three seeds for every cell.

| method | TwoRoom | Push-T | Cube | Reacher-Random | Reacher-PD | PointMaze-Large | Puzzle | Scene | runs | GPU hours |
|---|---|---|---|---|---|---|---|---|---:|---:|
| PLDM | 1-4 | 1-4 | 1-4 | 1-4 | 0-4 | 0-4 | 0-4 | 0-4 | 36 | 243 |
| DINO-WM | 1-4 | 1-4 | 1-4 | 1-4 | 0-4 | 0-4 | 0-4 | 0-4 | 36 | 440 |
| LeWAM without SIGReg | done | done | done | done | done | 0-4 | 0-4 | 0-4 | 15 | 124 |
| SMWM | done | done | done | done | done | 0-4 | 0-4 | 0-4 | 15 | 106 |
| LeWM | done | done | done | done | done | 0-4 | 0-4 | 0-4 | 15 | 106 |
| Ours, endpoint input with goal (the paper's model) | us | us | us | us | us | us | us | 0-4 | 5 | 82 |
| Ours, endpoint input | us | us | us | us | us | us | us | 0-4 | 5 | 50 |
| Ours, displacement input | us | us | us | us | us | us | us | 0-4 | 5 | 48 |
| Ours, displacement input with goal | us | us | us | us | us | us | us | 0-4 | 5 | 76 |

(Seeds to run; "done" = we have all five seeds; "us" = we run these ourselves.) If you can only do
part of our Scene runs, the endpoint input with goal comes first: it is the model of the paper's main
table, and the other three are its ablation.

## 4. Please keep fixed

The training settings (10 epochs, batch 256, AdamW with lr 1e-4, the schedule, bf16, 224 px), the
data splits, the planning protocol and all seeds are set by the configs in `configs/` and by
`run_baseline.sh`. They are the same for every method, including ours; only each method's own model
and loss follow its original code. Please do not tune anything per method (our model's Scene configs
are our Cube configs, on purpose), and tell us if a run cannot be done as written (for example, out
of GPU memory) instead of changing it.

## 5. What to send back

For every run, the folder `$OUT/evals/<env>/<run>/` and, from `$OUT/runs/<run>/`, `config.yaml` and
`lightning/local/metrics.csv` (for our 20 Scene runs also `checkpoints/last.ckpt`, about 200 MB each);
a table of all results from
`python3 planning/experiments/baselines/collect_baselines.py --evals $OUT/evals > baseline_evals.csv`;
and the GPU type of every job (planning times are compared across methods). Sending results after
each tier helps us check them early.
