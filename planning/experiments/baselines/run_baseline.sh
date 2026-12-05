#!/bin/bash
# One run on any machine with one GPU: train the run <run> (its config is
# experiments/baselines/configs/<run>.yaml), then the paper's planning evaluation (100 held-out tasks,
# goal 25 steps ahead, budget 50): plain CEM at 30, 10 and 5 iterations for a baseline, 15 evaluations
# for a run of our model (see below). No scheduler is assumed:
# call it from your own job script. It is the logic of train_eval_delftblue.sbatch / train_eval_daic.sbatch
# without anything that belongs to those two clusters.
#
# Usage: run_baseline.sh <run> [label:overrides ...]
#   default evals: "cem30:solver.n_steps=30" "cem10:solver.n_steps=10" "cem5:solver.n_steps=5"
#   runs of our model (method policy, policy_goal, policy_delta, policy_delta_goal in runs.tsv): 15
#   evals, the labels of our runs on the other tasks: plain CEM (cem<n>) and CEM whose initial mean is
#   the policy head's proposal (mean<n>, warmstart.mode=mean) at 30, 10, 5, 20, 3, 2 and 1 iterations,
#   and the head alone (policy, warmstart.mode=policy)
# Environment variables:
#   DATA        folder with the data files (handover/runs_todo.tsv names the three files of a run)  (required)
#   OUT         output root: $OUT/runs/<run>, $OUT/evals/<env>/<run>/job_<id>/<label>     (required)
#   TRAIN_PY    python of the training environment                                       (required)
#   EVAL_PY     python of the evaluation environment                                     (required)
#   CODE        the repository's planning/ directory (default: the one this script is in)
#   NUM_WORKERS data-loader workers (default 8)
#   STAGE       optional node-local folder: the run's two data files are copied for training into a
#               folder of this attempt inside it (smwm-data-<run>-<JOB_ID>-<pid>), removed after training
#               and on exit, so several runs can share one STAGE
#   TRAIN_OVERRIDES  extra overrides of the training config, only for a short test of the chain, e.g.
#               "+trainer.limit_train_batches=20 trainer.val_check_interval=20 trainer.limit_val_batches=2"
#               (keep the 10 epochs: eval.py refuses any other checkpoint); use a separate OUT for it
#   JOB_ID      label of this attempt in the eval folder (default: $SLURM_JOB_ID, else date and time)
# The eval environment and the training seed of <run> are read from configs/runs.tsv.
# A run with checkpoints/last.ckpt but no final_embeddings.pt is resumed; a finished run is only
# evaluated; an eval that already has a result under another JOB_ID is run again (cheap to skip: pass
# only the labels you still need).
# Exit codes: 2 missing input, 3 run folder without a checkpoint, 4 / 5 training did not finish,
# 6 an eval wrote no result.
set -euo pipefail
RUN=${1:?usage: run_baseline.sh <run> [label:overrides ...]}; shift
LABELS=("$@")
CODE=${CODE:-$(cd "$(dirname "$0")/../.." && pwd)}
: "${DATA:?set DATA}" "${OUT:?set OUT}" "${TRAIN_PY:?set TRAIN_PY}" "${EVAL_PY:?set EVAL_PY}"
CFG_DIR=$CODE/experiments/baselines/configs
RUNS=$OUT/runs
JOB_ID=${JOB_ID:-${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}}
[ -f "$CFG_DIR/$RUN.yaml" ] || { echo "missing config $CFG_DIR/$RUN.yaml" >&2; exit 2; }
ROW=$(awk -F'\t' -v r="$RUN" '$1 == r' "$CFG_DIR/runs.tsv")
[ -n "$ROW" ] || { echo "$RUN is not in $CFG_DIR/runs.tsv" >&2; exit 2; }
METHOD=$(cut -f2 <<< "$ROW"); ENV_SLUG=$(cut -f4 <<< "$ROW"); TSEED=$(cut -f5 <<< "$ROW"); F=$(cut -f6 <<< "$ROW")
if [ ${#LABELS[@]} -eq 0 ]; then
  case "$METHOD" in
    policy|policy_*)  # our model: the three reported budgets first
      for n in 30 10 5; do LABELS+=("cem$n:solver.n_steps=$n" "mean$n:solver.n_steps=$n warmstart.mode=mean"); done
      LABELS+=("policy:warmstart.mode=policy")
      for n in 20 3 2 1; do LABELS+=("cem$n:solver.n_steps=$n" "mean$n:solver.n_steps=$n warmstart.mode=mean"); done ;;
    *) LABELS=("cem30:solver.n_steps=30" "cem10:solver.n_steps=10" "cem5:solver.n_steps=5") ;;
  esac
fi
# task seed and base of the CEM seed per evaluation environment (the paper's values; CEM seed = base + training seed)
case "$ENV_SLUG" in
  tworoom) TASK_SEED=42025; SEED_BASE=52025 ;;
  reacher) TASK_SEED=43025; SEED_BASE=53025 ;;
  pusht)   TASK_SEED=44025; SEED_BASE=54025 ;;
  ogbcube) TASK_SEED=45025; SEED_BASE=55025 ;;
  ogbscene) TASK_SEED=46025; SEED_BASE=56025 ;;
  ogbpointmaze) TASK_SEED=47025; SEED_BASE=57025 ;;
  ogbpuzzle) TASK_SEED=48025; SEED_BASE=58025 ;;
  *) echo "unknown eval env $ENV_SLUG" >&2; exit 2 ;;
esac
[ -s "$DATA/$F.h5" ] && [ -s "$DATA/${F%_train}_eval.h5" ] || { echo "data of $F not in $DATA" >&2; exit 2; }
# the planning tasks come from the eval environment's own held-out file (Reacher-PD runs: reacher_eval.h5)
PLAN_FILE=$(awk '/^  dataset_name:/{print $2; exit}' "$CODE/config/eval/env/$ENV_SLUG.yaml").h5
[ -s "$DATA/$PLAN_FILE" ] || { echo "planning file $PLAN_FILE not in $DATA" >&2; exit 2; }
export WANDB_MODE=${WANDB_MODE:-offline} WANDB__SERVICE_WAIT=300
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
echo "=== $RUN ($ENV_SLUG, training seed $TSEED) on $(hostname), attempt $JOB_ID, $(date '+%F %T'); code $CODE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
mkdir -p "$RUNS"

if [ ! -s "$RUNS/$RUN/final_embeddings.pt" ]; then
  EXTRA=()
  if [ -s "$RUNS/$RUN/checkpoints/last.ckpt" ]; then
    EXTRA=(training.resume=true); echo "resuming from $RUNS/$RUN/checkpoints/last.ckpt"
  elif [ -e "$RUNS/$RUN" ]; then
    echo "$RUNS/$RUN exists without a checkpoint; move it away first" >&2; exit 3
  fi
  TRAIN_DATA=$DATA; STAGE_DIR=""
  if [ -n "${STAGE:-}" ]; then
    # a folder of this attempt only: two runs on one node never overwrite or delete each other's copy
    STAGE_DIR=$STAGE/smwm-data-$RUN-$JOB_ID-$$
    mkdir -p "$STAGE_DIR"; trap 'rm -rf "$STAGE_DIR"' EXIT
    T0=$(date +%s)
    cp "$DATA/$F.h5" "$DATA/${F%_train}_eval.h5" "$STAGE_DIR/"
    echo "staged the data in $STAGE_DIR in $(( $(date +%s) - T0 )) s"; TRAIN_DATA=$STAGE_DIR
  fi
  echo "=== train $(date '+%F %T')"
  ( cd "$CODE" && REPO_ROOT="$CODE" RUNS_ROOT="$RUNS" EXTERNAL_DATA_ROOT="$TRAIN_DATA" \
      "$TRAIN_PY" -u train.py --config-path "$CFG_DIR" --config-name "$RUN" \
      num_workers="${NUM_WORKERS:-8}" ${EXTRA[@]+"${EXTRA[@]}"} ${TRAIN_OVERRIDES:-} )
  [ -s "$RUNS/$RUN/checkpoints/last.ckpt" ] || { echo "training produced no checkpoint" >&2; exit 4; }
  [ -s "$RUNS/$RUN/final_embeddings.pt" ] || { echo "training did not finish (no final_embeddings.pt)" >&2; exit 5; }
  # the evaluations read $DATA: free the node's disk now
  if [ -n "$STAGE_DIR" ]; then rm -rf "$STAGE_DIR"; fi
fi

CEM_SEED=$((SEED_BASE + TSEED))
EVAL_OUT=$OUT/evals/$ENV_SLUG/$RUN/job_$JOB_ID
mkdir -p "$EVAL_OUT"
echo "=== evaluate $RUN ($ENV_SLUG, task seed $TASK_SEED, CEM seed $CEM_SEED): ${#LABELS[@]} evals $(date '+%F %T')"
missing=0
for spec in "${LABELS[@]}"; do
  LABEL=${spec%%:*}; OVR=${spec#*:}
  mkdir -p "$EVAL_OUT/$LABEL"; CONFIG=$EVAL_OUT/$LABEL/eval.yaml
  cat > "$CONFIG" <<YAML
defaults:
  - /eval/base
  - /eval/env/$ENV_SLUG
  - _self_
hydra:
  searchpath: ["file://\${oc.env:REPO_ROOT}/config"]
seed: $CEM_SEED
runs:
  - name: $LABEL
    run_dir: $RUNS/$RUN
eval:
  num_eval: 100
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: $TASK_SEED
  save_video: false
YAML
  echo "=== $LABEL ($OVR) $(date +%T)"
  T0=$(date +%s)
  REPO_ROOT="$CODE" EXTERNAL_DATA_ROOT="$DATA" STABLEWM_HOME="$DATA" RUNS_ROOT="$EVAL_OUT" \
      "$EVAL_PY" -u "$CODE/eval.py" --config "$CONFIG" $OVR > "$EVAL_OUT/$LABEL/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$EVAL_OUT/$LABEL/eval.log" | grep -E "success_rate|Error|Traceback|rror:|valid starting" || true
  # mean time of one planning call (100 tasks)
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$EVAL_OUT/$LABEL/eval.log" | tee "$EVAL_OUT/$LABEL/timing.txt"
  [ -s "$EVAL_OUT/$LABEL/metrics.json" ] || { echo "no result for $LABEL (see $EVAL_OUT/$LABEL/eval.log)" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $EVAL_OUT"
