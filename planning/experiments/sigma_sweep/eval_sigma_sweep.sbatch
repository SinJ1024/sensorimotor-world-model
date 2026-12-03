#!/bin/bash
# Initial-sigma sweep of the policy warm-start (DelftBlue, evaluation only, no training).
# CEM draws its candidates as mean + sigma * noise. sigma starts at solver.var_scale, which is 1.0 in every
# paper eval (plain CEM and warm-start alike), and becomes the standard deviation of the elites after each
# iteration (no floor). The warm-start replaces only the initial mean. This job evaluates one finished run at
# several initial sigmas with the paper's eval code, CEM seed, goal (25 steps ahead) and budget (50 steps), on
# a second set of 100 tasks (validation tasks: task seed = the paper's task seed + 50000), so that no sigma
# is chosen on the paper's tasks. Two evals on the paper's tasks at sigma 1 must give the paper's numbers.
#   paper_mean5_s1  paper_cem5_s1     paper tasks, sigma 1: the check that this job runs the paper's pipeline
#   val_mean<n>_s<sigma>              warm-start: the head's proposal as the initial CEM mean
#   val_cem<n>_s<sigma>               plain CEM from mean 0
# In a label 0p25 means 0.25. Every setting is written into the label's eval.yaml (no command-line
# overrides) and into its sweep.json; check_configs.py composes each eval.yaml the way eval.py does and stops
# the job before the first eval if any setting differs. A label that has a metrics.json in an earlier job of
# the same run is skipped, so a job that hit its time limit can simply be submitted again.
# Results: /scratch/$USER/smwm-sigma-sweep/<eval_env>/<run>/job_<id>/<label>/
#          eval.yaml sweep.json metrics.json eval.log timing.txt
#
# Usage (normally through submit_sigma_sweep.sh):
#   sbatch [opts] eval_sigma_sweep.sbatch <run_name> <eval_env> <training_seed>
#   <eval_env>: pusht | ogbcube | ogbpuzzle
# Grid (environment variables, comma-separated; sbatch --export=ALL passes them on):
#   SIGMAS=0.25,0.5,1,2  WARM_ITERS=1,5,10,30  CEM_SIGMAS=0.5,1,2  CEM_ITERS=5,30
# Code:
#   WARMSTART_DIR  eval code: eval.py policy_cem.py jepa.py module.py utils.py config/
#                  (default $HOME/smwm-jobs/warmstart, the code of the paper's evals)
#   CODE_DIR       ogbpuzzle only: the planning/ directory with puzzle_env.py, config/eval/env/ogbpuzzle.yaml
#                  and experiments/puzzle/run_eval.py (the Puzzle runs: /scratch/$USER/puzzle/code_20261130/planning)
#   SWEEP_DIR      the directory of this script and check_configs.py (Slurm runs a copy of the script)
# Without Slurm: LIST_LABELS=1 prints the labels, DRY_RUN=1 writes the configs and prints the commands.
#SBATCH --job-name=smwm-sigma
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
RUN=${1:?usage: eval_sigma_sweep.sbatch <run_name> <eval_env> <training_seed>}
ENV_SLUG=${2:?usage: eval_sigma_sweep.sbatch <run_name> <eval_env> <training_seed>}
TSEED=${3:?usage: eval_sigma_sweep.sbatch <run_name> <eval_env> <training_seed>}
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${SWEEP_ROOT:-/scratch/$USER/smwm-sigma-sweep}
W=${WARMSTART_DIR:-$HOME/smwm-jobs/warmstart}
HERE=${SWEEP_DIR:-$HOME/sensorimotor-world-model/planning/experiments/sigma_sweep}
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
SIGMAS=${SIGMAS:-0.25,0.5,1,2}; WARM_ITERS=${WARM_ITERS:-1,5,10,30}
CEM_SIGMAS=${CEM_SIGMAS:-0.5,1,2}; CEM_ITERS=${CEM_ITERS:-5,30}
die() { echo "ERROR: $*" >&2; exit 2; }

# the paper's task seed and CEM seed base of each eval env (eval_warmstart.sbatch; experiments/baselines)
case "$ENV_SLUG" in
  pusht)     TASK_SEED=44025; SEED_BASE=54025 ;;
  ogbcube)   TASK_SEED=45025; SEED_BASE=55025 ;;
  ogbpuzzle) TASK_SEED=48025; SEED_BASE=58025 ;;
  *) die "eval env must be pusht, ogbcube or ogbpuzzle, got '$ENV_SLUG'" ;;
esac
[[ "$TSEED" =~ ^(0|[1-9][0-9]*)$ ]] || die "training seed must be a number, got '$TSEED'"
CEM_SEED=$((SEED_BASE + TSEED)); VAL_TASK_SEED=$((TASK_SEED + 50000))
for v in WARM_ITERS CEM_ITERS; do
  [[ "${!v}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "$v must look like 1,5,10,30, got '${!v}'"
done
for v in SIGMAS CEM_SIGMAS; do
  [[ "${!v}" =~ ^[0-9]*\.?[0-9]+(,[0-9]*\.?[0-9]+)*$ ]] || die "$v must look like 0.25,0.5,1,2, got '${!v}'"
done
num() { LC_ALL=C printf '%g' "$1"; }                  # 1.0 -> 1, .5 -> 0.5
tag() { local s; s=$(num "$1"); echo "${s/./p}"; }    # 0.25 -> 0p25

# label task_set mode iterations sigma
specs=("paper_mean5_s1 paper mean 5 1" "paper_cem5_s1 paper cem 5 1")
IFS=, read -r -a sig_w <<< "$SIGMAS"; IFS=, read -r -a it_w <<< "$WARM_ITERS"
IFS=, read -r -a sig_c <<< "$CEM_SIGMAS"; IFS=, read -r -a it_c <<< "$CEM_ITERS"
for s in "${sig_w[@]}"; do
  [ "$(num "$s")" != 0 ] || die "an initial sigma of 0 is not allowed"
  for n in "${it_w[@]}"; do specs+=("val_mean${n}_s$(tag "$s") val mean $n $(num "$s")"); done
done
for s in "${sig_c[@]}"; do
  [ "$(num "$s")" != 0 ] || die "an initial sigma of 0 is not allowed"
  for n in "${it_c[@]}"; do specs+=("val_cem${n}_s$(tag "$s") val cem $n $(num "$s")"); done
done
if [ "${LIST_LABELS:-0}" = 1 ]; then
  for spec in "${specs[@]}"; do echo "${spec%% *}"; done
  exit 0
fi

grep -q "_policy_" <<< "$RUN" || die "$RUN has no policy head; the warm-start needs one"
for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml; do
  [ -s "$W/$f" ] || die "no $W/$f"
done
LAUNCH=("$EVAL_PY" -u "$W/eval.py")
SEARCH="\"file://\${oc.env:REPO_ROOT}/config\""
ENV_CFG=$W/config/eval/env/$ENV_SLUG.yaml
if [ "$ENV_SLUG" = ogbpuzzle ]; then
  # stable-worldmodel has no Puzzle env: run_eval.py registers it and then runs eval.py unchanged
  CODE=${CODE_DIR:?ogbpuzzle needs CODE_DIR, the planning/ directory of the Puzzle code snapshot}
  for f in puzzle_env.py config/eval/env/ogbpuzzle.yaml experiments/puzzle/run_eval.py; do
    [ -s "$CODE/$f" ] || die "no $CODE/$f"
  done
  LAUNCH=("$EVAL_PY" -u "$CODE/experiments/puzzle/run_eval.py" "$W/eval.py")
  SEARCH="\"file://$CODE/config\", $SEARCH"
  ENV_CFG=$CODE/config/eval/env/ogbpuzzle.yaml
fi
[ -s "$ENV_CFG" ] || die "no $ENV_CFG"
[ -s "$HERE/check_configs.py" ] || die "no $HERE/check_configs.py (set SWEEP_DIR)"
if [ ! -s "$R/$RUN/config.yaml" ] || [ ! -s "$R/$RUN/checkpoints/last.ckpt" ]; then
  die "no finished run $R/$RUN (config.yaml, checkpoints/last.ckpt)"
fi
# data: the held-out set the tasks come from, and the run's training set (the warm-start maps the head's
# actions with the training set's action statistics)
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
echo "=== CEM seed $CEM_SEED; task seed: paper $TASK_SEED, validation $VAL_TASK_SEED; eval code $W"
echo "=== data: tasks from $EVAL_SET, action statistics from $TRAIN_SET"
echo "=== grid: warm-start sigma $SIGMAS x iterations $WARM_ITERS; plain CEM sigma $CEM_SIGMAS x iterations $CEM_ITERS"
todo=()
for spec in "${specs[@]}"; do
  read -r LABEL SET MODE N SIG <<< "$spec"
  if done_before "$LABEL"; then echo "SKIP $LABEL (result in an earlier job)"; continue; fi
  if [ "$SET" = paper ]; then TS=$TASK_SEED; else TS=$VAL_TASK_SEED; fi
  D=$OUT/$LABEL; mkdir -p "$D"
  cat > "$D/eval.yaml" <<YAML
defaults:
  - /eval/base
  - /eval/env/$ENV_SLUG
  - _self_
hydra:
  searchpath: [$SEARCH]
seed: $CEM_SEED
runs:
  - name: $LABEL
    run_dir: $R/$RUN
solver:
  n_steps: $N
  var_scale: $SIG
eval:
  num_eval: 100
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: $TS
  save_video: false
YAML
  if [ "$MODE" = mean ]; then printf 'warmstart:\n  mode: mean\n' >> "$D/eval.yaml"; fi
  printf '{"run": "%s", "run_dir": "%s", "eval_env": "%s", "training_seed": %s, "label": "%s", "task_set": "%s", "mode": "%s", "n_steps": %s, "var_scale": %s, "task_seed": %s, "cem_seed": %s, "num_eval": 100, "goal_offset_steps": 25, "eval_budget": 50}\n' \
    "$RUN" "$R/$RUN" "$ENV_SLUG" "$TSEED" "$LABEL" "$SET" "$MODE" "$N" "$SIG" "$TS" "$CEM_SEED" > "$D/sweep.json"
  todo+=("$LABEL")
done
if [ ${#todo[@]} -eq 0 ]; then echo "=== nothing to do: every label has a result"; exit 0; fi
if [ "${DRY_RUN:-0}" = 1 ]; then
  for LABEL in "${todo[@]}"; do echo "would run: RUNS_ROOT=$OUT ${LAUNCH[*]} --config $OUT/$LABEL/eval.yaml"; done
  echo "dry run: ${#todo[@]} configs written under $OUT, nothing evaluated"
  exit 0
fi

module load 2025; module load cuda
export REPO_ROOT="$W" EXTERNAL_DATA_ROOT="$SRC" STABLEWM_HOME="$SRC" MUJOCO_GL=egl WANDB_MODE=offline
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
dirs=()
for LABEL in "${todo[@]}"; do dirs+=("$OUT/$LABEL"); done
echo "=== config check $(date +%T)"
"$EVAL_PY" "$HERE/check_configs.py" "${dirs[@]}" || { echo "config check failed: no eval was run" >&2; exit 7; }
echo "=== ${#todo[@]} evals $(date '+%F %T')"
missing=0
for LABEL in "${todo[@]}"; do
  D=$OUT/$LABEL
  echo "=== $LABEL $(date +%T)"
  T0=$(date +%s)
  RUNS_ROOT="$OUT" "${LAUNCH[@]}" --config "$D/eval.yaml" > "$D/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$D/eval.log" | grep -E "success_rate|warm-start|Sampling evaluation tasks|Error|Traceback|rror:" || true
  # mean time of one planning call: CEM iterations plus, for warm-start evals, the policy proposal
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$D/eval.log" | tee "$D/timing.txt"
  if [ ! -s "$D/metrics.json" ]; then echo "no result for $LABEL (see $D/eval.log)" >&2; missing=1; fi
done
echo "=== success rates of this job (validation tasks unless the label starts with paper_)"
for LABEL in "${todo[@]}"; do
  if [ -s "$OUT/$LABEL/metrics.json" ]; then
    printf '%-20s %s\n' "$LABEL" "$(grep -o '"success_rate": [0-9.]*' "$OUT/$LABEL/metrics.json" | awk '{print $2}')"
  fi
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
