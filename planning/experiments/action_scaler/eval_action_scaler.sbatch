#!/bin/bash
# Action-scaler check (DelftBlue, evaluation only, no training).
# eval.py turns CEM's actions into env actions with a StandardScaler. The paper protocol fits it on the
# planning file (fit_processors); train.py standardized the action with the training file's statistics
# (utils.get_column_normalizer). For Reacher-PD runs the planning file is reacher_eval.h5 (action std
# 0.578 / 0.577) and the training file reacher_mix_train.h5 (0.555 / 0.563): the arm gets every action of
# a CEM plan 2.5-4 % larger than the model scored it. The head's proposal (head alone, initial mean of
# the warm-start) is converted between the two exactly (policy_cem.py). This job evaluates one finished
# run with eval.action_stats=train (the scaler fitted on the run's training file, eval.py) on the paper's
# 100 tasks with the paper's CEM seed, goal (25 steps ahead) and budget (50 steps). Two evals in the paper's
# setting (eval.action_stats=eval) must give the paper's numbers:
#   paper_cem5   paper_mean5     eval.action_stats=eval: the check that this job runs the paper's pipeline
#   train_cem<n> train_mean<n>   eval.action_stats=train: plain CEM / warm-start (mean only with a policy head)
# Every setting is written into the label's eval.yaml (no command-line overrides) and its scaler.json;
# check_configs.py composes each eval.yaml the way eval.py does and stops the job before the first eval if
# a setting differs. After each eval the job checks that metrics.json names the intended statistics (code
# without the option would ignore it). A label with a metrics.json in an earlier job of the same run is
# skipped, so a job that hit its time limit can simply be submitted again.
# Results: /scratch/$USER/smwm-action-scaler/<eval_env>/<run>/job_<id>/<label>/
#          eval.yaml scaler.json metrics.json eval.log timing.txt
#
# Usage (normally through submit_action_scaler.sh):
#   sbatch [opts] eval_action_scaler.sbatch <run_name> <eval_env> <training_seed>
#   ITERS=30,10,5   CEM iterations of the train_ labels (the checks always use 5)
#   CODE_DIR        the planning/ directory to evaluate with (eval.py with eval.action_stats; the submit
#                   script passes its frozen copy)
#   SCALER_DIR      the directory of this script and check_configs.py (Slurm runs a copy of the script)
# Without Slurm: LIST_LABELS=1 prints the labels, DRY_RUN=1 writes the configs and prints the commands.
#SBATCH --job-name=smwm-scaler
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
RUN=${1:?usage: eval_action_scaler.sbatch <run_name> <eval_env> <training_seed>}
ENV_SLUG=${2:?usage: eval_action_scaler.sbatch <run_name> <eval_env> <training_seed>}
TSEED=${3:?usage: eval_action_scaler.sbatch <run_name> <eval_env> <training_seed>}
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${SCALER_ROOT:-/scratch/$USER/smwm-action-scaler}
HERE=${SCALER_DIR:-$HOME/sensorimotor-world-model/planning/experiments/action_scaler}
CODE=${CODE_DIR:-$(cd "$HERE/../.." && pwd)}
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
ITERS=${ITERS:-30,10,5}
die() { echo "ERROR: $*" >&2; exit 2; }

# the paper's task seed and CEM seed base of each eval env (eval_warmstart.sbatch; experiments/baselines)
case "$ENV_SLUG" in
  tworoom)      TASK_SEED=42025; SEED_BASE=52025 ;;
  reacher)      TASK_SEED=43025; SEED_BASE=53025 ;;
  pusht)        TASK_SEED=44025; SEED_BASE=54025 ;;
  ogbcube)      TASK_SEED=45025; SEED_BASE=55025 ;;
  ogbscene)     TASK_SEED=46025; SEED_BASE=56025 ;;
  ogbpointmaze) TASK_SEED=47025; SEED_BASE=57025 ;;
  ogbpuzzle)    TASK_SEED=48025; SEED_BASE=58025 ;;
  *) die "unknown eval env '$ENV_SLUG'" ;;
esac
[[ "$TSEED" =~ ^(0|[1-9][0-9]*)$ ]] || die "training seed must be a number, got '$TSEED'"
[[ "$ITERS" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "ITERS must look like 30,10,5, got '$ITERS'"
CEM_SEED=$((SEED_BASE + TSEED))
HEAD=0; if [[ "$RUN" == *_policy_* ]]; then HEAD=1; fi

# label statistics mode iterations
specs=("paper_cem5 eval cem 5")
if [ "$HEAD" = 1 ]; then specs+=("paper_mean5 eval mean 5"); fi
IFS=, read -r -a iters <<< "$ITERS"
for n in "${iters[@]}"; do
  specs+=("train_cem$n train cem $n")
  if [ "$HEAD" = 1 ]; then specs+=("train_mean$n train mean $n"); fi
done
if [ "${LIST_LABELS:-0}" = 1 ]; then
  for spec in "${specs[@]}"; do echo "${spec%% *}"; done
  exit 0
fi

for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml "config/eval/env/$ENV_SLUG.yaml"; do
  [ -s "$CODE/$f" ] || die "no $CODE/$f (set CODE_DIR)"
done
grep -q 'cfg\["eval"\].get("action_stats"' "$CODE/eval.py" || die "$CODE/eval.py has no eval.action_stats option"
[ -s "$HERE/check_configs.py" ] || die "no $HERE/check_configs.py (set SCALER_DIR)"
if [ ! -s "$R/$RUN/config.yaml" ] || [ ! -s "$R/$RUN/checkpoints/last.ckpt" ]; then
  die "no finished run $R/$RUN (config.yaml, checkpoints/last.ckpt)"
fi
# data: the planning file the tasks come from, and the run's training file (eval.action_stats=train and
# the warm-start read its action statistics)
ENV_CFG=$CODE/config/eval/env/$ENV_SLUG.yaml
EVAL_SET=$(awk '/^eval:/{e=1; next} /^[^ #]/{e=0} e && /^  dataset_name:/{print $2; exit}' "$ENV_CFG")
TRAIN_SET=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$R/$RUN/config.yaml")
for f in "$EVAL_SET" "$TRAIN_SET"; do
  if [ -z "$f" ] || [ ! -s "$SRC/$f.h5" ]; then die "missing data file $SRC/$f.h5"; fi
done

OUT=$ROOT/$ENV_SLUG/$RUN/job_${SLURM_JOB_ID:-manual}
done_before() {  # a metrics.json of this label in another job directory of this run
  local f
  for f in "$ROOT/$ENV_SLUG/$RUN"/job_*/"$1"/metrics.json; do
    if [ -s "$f" ] && [ "${f#"$OUT"/}" = "$f" ]; then return 0; fi
  done
  return 1
}
echo "=== $RUN ($ENV_SLUG, training seed $TSEED) on $(hostname), job ${SLURM_JOB_ID:-manual}, $(date '+%F %T')"
echo "=== CEM seed $CEM_SEED, task seed $TASK_SEED (the paper's); code $CODE"
echo "=== data: tasks and eval statistics from $EVAL_SET, train statistics from $TRAIN_SET"
todo=()
for spec in "${specs[@]}"; do
  read -r LABEL STATS MODE N <<< "$spec"
  if done_before "$LABEL"; then echo "SKIP $LABEL (result in an earlier job)"; continue; fi
  D=$OUT/$LABEL; mkdir -p "$D"
  cat > "$D/eval.yaml" <<YAML
defaults:
  - /eval/base
  - /eval/env/$ENV_SLUG
  - _self_
hydra:
  searchpath: ["file://\${oc.env:REPO_ROOT}/config"]
seed: $CEM_SEED
runs:
  - name: $LABEL
    run_dir: $R/$RUN
solver:
  n_steps: $N
  var_scale: 1.0
eval:
  num_eval: 100
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: $TASK_SEED
  save_video: false
  action_stats: $STATS
YAML
  if [ "$MODE" = mean ]; then printf 'warmstart:\n  mode: mean\n' >> "$D/eval.yaml"; fi
  printf '{"run": "%s", "run_dir": "%s", "eval_env": "%s", "training_seed": %s, "label": "%s", "action_stats": "%s", "mode": "%s", "n_steps": %s, "var_scale": 1.0, "task_seed": %s, "cem_seed": %s, "num_eval": 100, "goal_offset_steps": 25, "eval_budget": 50}\n' \
    "$RUN" "$R/$RUN" "$ENV_SLUG" "$TSEED" "$LABEL" "$STATS" "$MODE" "$N" "$TASK_SEED" "$CEM_SEED" > "$D/scaler.json"
  todo+=("$LABEL")
done
if [ ${#todo[@]} -eq 0 ]; then echo "=== nothing to do: every label has a result"; exit 0; fi
if [ "${DRY_RUN:-0}" = 1 ]; then
  for LABEL in "${todo[@]}"; do echo "would run: RUNS_ROOT=$OUT $EVAL_PY -u $CODE/eval.py --config $OUT/$LABEL/eval.yaml"; done
  echo "dry run: ${#todo[@]} configs written under $OUT, nothing evaluated"
  exit 0
fi

module load 2025; module load cuda
export REPO_ROOT="$CODE" EXTERNAL_DATA_ROOT="$SRC" STABLEWM_HOME="$SRC" MUJOCO_GL=egl WANDB_MODE=offline
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
dirs=()
for LABEL in "${todo[@]}"; do dirs+=("$OUT/$LABEL"); done
echo "=== config check $(date +%T)"
"$EVAL_PY" "$HERE/check_configs.py" "${dirs[@]}" || { echo "config check failed: no eval was run" >&2; exit 7; }
echo "=== ${#todo[@]} evals $(date '+%F %T')"
missing=0
for LABEL in "${todo[@]}"; do
  D=$OUT/$LABEL
  STATS=$(sed -n 's/^  action_stats: //p' "$D/eval.yaml")
  echo "=== $LABEL $(date +%T)"
  T0=$(date +%s)
  RUNS_ROOT="$OUT" "$EVAL_PY" -u "$CODE/eval.py" --config "$D/eval.yaml" > "$D/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$D/eval.log" | grep -E "success_rate|action scaler|warm-start|Sampling evaluation tasks|Error|Traceback|rror:" || true
  # mean time of one planning call: CEM iterations plus, for warm-start evals, the policy proposal
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$D/eval.log" | tee "$D/timing.txt"
  if [ ! -s "$D/metrics.json" ]; then echo "no result for $LABEL (see $D/eval.log)" >&2; missing=1; continue; fi
  # the result must name the statistics it was planned with; otherwise it is set aside, not counted
  GOT=$("$EVAL_PY" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("action_stats", "none"))' "$D/metrics.json")
  if [ "$GOT" != "$STATS" ]; then
    mv "$D/metrics.json" "$D/metrics.unexpected.json"
    echo "$LABEL: planned with action_stats=$GOT, intended $STATS; result set aside" >&2; missing=1
  fi
done
echo "=== success rates of this job (paper_: the paper's setting, train_: the training file's action statistics)"
for LABEL in "${todo[@]}"; do
  if [ -s "$OUT/$LABEL/metrics.json" ]; then
    printf '%-14s %s\n' "$LABEL" "$(grep -o '"success_rate": [0-9.]*' "$OUT/$LABEL/metrics.json" | awk '{print $2}')"
  fi
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
