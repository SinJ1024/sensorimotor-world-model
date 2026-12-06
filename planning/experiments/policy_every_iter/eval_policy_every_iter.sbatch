#!/bin/bash
# Policy actions in every CEM iteration (DelftBlue, evaluation only, no training).
# The paper's warm-start puts the policy head's proposal into CEM only as the initial mean. Its success rises
# with the CEM iterations and then falls again (5 seeds: Push-T 86.6 at 10 iterations -> 81.6 at 30, Reacher-PD
# 73.6 at 3 -> 62.0 at 30). The hypothesis: CEM pulls the plan to action blocks the world model has not seen,
# more so with every iteration. This job evaluates one finished run on the paper's 100 tasks (CEM seed, goal 25
# steps ahead, budget 50 steps as in the paper) with the proposal in every CEM iteration, next to the paper's
# warm-start and plain CEM. Every eval writes per-task successes and a trace of every CEM iteration
# (eval.diagnostics: episodes.json, cem_trace.npz).
#   mean<n>          the paper's warm-start (warmstart.mode=mean); with cem<n> the check that this job plans like
#                    the paper's evals
#   cem<n>           plain CEM (no proposal in the plan; the trace still measures the distance from it)
#   inj<K>_<n>       warm-start + candidates 1..K of every iteration from the policy (warmstart.policy_samples=K:
#                    candidate 1 the proposal, 2..K CEM's noise centred on it)
#   pull<b>_<n>      warm-start + before every iteration the mean moves the fraction b back to the proposal
#                    (warmstart.policy_anchor=b); in a label 0p5 means 0.5
#   rep<n>           mean<n> evaluated a second time with the same settings: how many tasks change between two
#                    identical evals, the noise of the paired task comparisons
# Every setting is written into the label's eval.yaml (no command-line overrides) and its variant.json;
# check_configs.py composes each eval.yaml the way eval.py does and stops the job before the first eval if a
# setting differs. After each eval the job checks that metrics.json names the intended settings and that the
# diagnostics were written (code without the options would ignore the keys); otherwise the result is set aside
# as metrics.unexpected.json. A label that has a metrics.json in an earlier job of the same run is skipped, so a
# job that hit its time limit can simply be submitted again.
# Results: /scratch/$USER/smwm-policy-every-iter/<eval_env>/<run>/job_<id>/<label>/
#          eval.yaml variant.json metrics.json episodes.json cem_trace.npz eval.log timing.txt
#
# Usage (normally through submit_policy_every_iter.sh):
#   sbatch [opts] eval_policy_every_iter.sbatch <run_name> <eval_env> <training_seed>
#   ITERS=5,10,20,30      CEM iterations of the mean<n> and variant labels
#   CEM_ITERS=10,30       CEM iterations of the cem<n> labels
#   VARIANTS="inj1 inj30 pull0p5"   inj<K> (1 <= K <= 299) and pull<b> (0 < b <= 1) labels
#   REPEAT=30             CEM iterations of the rep<n> labels (empty: none)
#   CODE_DIR              the planning/ directory to evaluate with (the submit script passes its frozen copy)
#   EVERY_DIR             the directory of this script and check_configs.py (Slurm runs a copy of the script)
# Without Slurm: LIST_LABELS=1 prints the labels, DRY_RUN=1 writes the configs and prints the commands.
#SBATCH --job-name=smwm-everyiter
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
RUN=${1:?usage: eval_policy_every_iter.sbatch <run_name> <eval_env> <training_seed>}
ENV_SLUG=${2:?usage: eval_policy_every_iter.sbatch <run_name> <eval_env> <training_seed>}
TSEED=${3:?usage: eval_policy_every_iter.sbatch <run_name> <eval_env> <training_seed>}
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${EVERY_ROOT:-/scratch/$USER/smwm-policy-every-iter}
HERE=${EVERY_DIR:-$HOME/sensorimotor-world-model/planning/experiments/policy_every_iter}
CODE=${CODE_DIR:-$HERE/../..}
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
ITERS=${ITERS:-5,10,20,30}; CEM_ITERS=${CEM_ITERS:-10,30}; VARIANTS=${VARIANTS:-inj1 inj30 pull0p5}
REPEAT=${REPEAT-30}
die() { echo "ERROR: $*" >&2; exit 2; }

# the paper's task seed and CEM seed base of each eval env (eval_warmstart.sbatch; experiments/baselines)
case "$ENV_SLUG" in
  tworoom)      TASK_SEED=42025; SEED_BASE=52025 ;;
  reacher)      TASK_SEED=43025; SEED_BASE=53025 ;;
  pusht)        TASK_SEED=44025; SEED_BASE=54025 ;;
  ogbcube)      TASK_SEED=45025; SEED_BASE=55025 ;;
  *) die "eval env must be tworoom, reacher, pusht or ogbcube, got '$ENV_SLUG'" ;;
esac
[[ "$TSEED" =~ ^(0|[1-9][0-9]*)$ ]] || die "training seed must be a number, got '$TSEED'"
for v in ITERS CEM_ITERS; do
  [[ "${!v}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "$v must look like 5,10,20,30, got '${!v}'"
done
[ -z "$REPEAT" ] || [[ "$REPEAT" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || die "REPEAT must look like 30 or be empty, got '$REPEAT'"
CEM_SEED=$((SEED_BASE + TSEED))

# label mode iterations policy_samples policy_anchor
specs=()
IFS=, read -r -a iters <<< "$ITERS"; IFS=, read -r -a cem_iters <<< "$CEM_ITERS"
for n in "${iters[@]}"; do specs+=("mean$n mean $n 0 0"); done
for n in "${cem_iters[@]}"; do specs+=("cem$n cem $n 0 0"); done
if [ -n "$REPEAT" ]; then
  IFS=, read -r -a rep_iters <<< "$REPEAT"
  for n in "${rep_iters[@]}"; do specs+=("rep$n mean $n 0 0"); done
fi
for var in $VARIANTS; do
  if [[ "$var" =~ ^inj([1-9][0-9]*)$ ]]; then
    k=${BASH_REMATCH[1]}; [ "$k" -le 299 ] || die "inj<K> needs K <= 299 (300 samples, candidate 0 is the mean): $var"
    for n in "${iters[@]}"; do specs+=("${var}_$n mean $n $k 0"); done
  elif [[ "$var" =~ ^pull(1|0p[0-9]*[1-9])$ ]]; then
    b=${BASH_REMATCH[1]/p/.}
    for n in "${iters[@]}"; do specs+=("${var}_$n mean $n 0 $b"); done
  else
    die "unknown variant '$var' (inj<K>, pull<b> with b written as 0p5 or 1)"
  fi
done
if [ "${LIST_LABELS:-0}" = 1 ]; then
  for spec in "${specs[@]}"; do echo "${spec%% *}"; done
  exit 0
fi

[[ "$RUN" == *_policy_* ]] || die "$RUN has no policy head; the variants need one"
for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml "config/eval/env/$ENV_SLUG.yaml"; do
  [ -s "$CODE/$f" ] || die "no $CODE/$f (set CODE_DIR)"
done
grep -q 'cfg\["eval"\].get("diagnostics"' "$CODE/eval.py" || die "$CODE/eval.py has no eval.diagnostics option"
grep -q 'policy_anchor' "$CODE/policy_cem.py" || die "$CODE/policy_cem.py has no policy_samples / policy_anchor"
[ -s "$HERE/check_configs.py" ] || die "no $HERE/check_configs.py (set EVERY_DIR)"
if [ ! -s "$R/$RUN/config.yaml" ] || [ ! -s "$R/$RUN/checkpoints/last.ckpt" ]; then
  die "no finished run $R/$RUN (config.yaml, checkpoints/last.ckpt)"
fi
# data: the planning file the tasks come from, and the run's training file (the warm-start's action statistics
# and the action blocks the trace compares the plans with)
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
echo "=== data: tasks from $EVAL_SET, action statistics and reference blocks from $TRAIN_SET"
echo "=== iterations: $ITERS (mean, variants), $CEM_ITERS (plain CEM), ${REPEAT:-none} (repeat); variants: $VARIANTS"
todo=()
for spec in "${specs[@]}"; do
  read -r LABEL MODE N K B <<< "$spec"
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
  diagnostics: true
YAML
  if [ "$MODE" = mean ]; then
    printf 'warmstart:\n  mode: mean\n' >> "$D/eval.yaml"
    if [ "$K" != 0 ]; then printf '  policy_samples: %s\n' "$K" >> "$D/eval.yaml"; fi
    if [ "$B" != 0 ]; then printf '  policy_anchor: %s\n' "$B" >> "$D/eval.yaml"; fi
  fi
  printf '{"run": "%s", "run_dir": "%s", "eval_env": "%s", "training_seed": %s, "label": "%s", "mode": "%s", "n_steps": %s, "policy_samples": %s, "policy_anchor": %s, "var_scale": 1.0, "task_seed": %s, "cem_seed": %s, "num_eval": 100, "goal_offset_steps": 25, "eval_budget": 50, "diagnostics": true}\n' \
    "$RUN" "$R/$RUN" "$ENV_SLUG" "$TSEED" "$LABEL" "$MODE" "$N" "$K" "$B" "$TASK_SEED" "$CEM_SEED" > "$D/variant.json"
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
  echo "=== $LABEL $(date +%T)"
  T0=$(date +%s)
  RUNS_ROOT="$OUT" "$EVAL_PY" -u "$CODE/eval.py" --config "$D/eval.yaml" > "$D/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$D/eval.log" | grep -E "success_rate|warm-start|action-block reference|diagnostics:|Sampling evaluation tasks|Error|Traceback|rror:" || true
  # mean time of one planning call: CEM iterations plus, for warm-start evals, the policy proposal (the trace
  # adds a little: these times are not the paper's planning times)
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$D/eval.log" | tee "$D/timing.txt"
  if [ ! -s "$D/metrics.json" ]; then echo "no result for $LABEL (see $D/eval.log)" >&2; missing=1; continue; fi
  # the result must name the settings it was planned with and come with its diagnostics; otherwise it is set
  # aside, not counted
  if ! BAD=$("$EVAL_PY" "$HERE/check_configs.py" --result "$D"); then
    mv "$D/metrics.json" "$D/metrics.unexpected.json"
    echo "$LABEL: $BAD; result set aside" >&2; missing=1
  fi
done
echo "=== success rates of this job (the paper's tasks)"
for LABEL in "${todo[@]}"; do
  if [ -s "$OUT/$LABEL/metrics.json" ]; then
    printf '%-14s %s\n' "$LABEL" "$(grep -o '"success_rate": [0-9.]*' "$OUT/$LABEL/metrics.json" | awk '{print $2}')"
  fi
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
