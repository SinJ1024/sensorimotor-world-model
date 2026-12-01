#!/bin/bash
# Baseline run on DelftBlue: the same job as train_eval_daic.sbatch (train one run of
# experiments/baselines/configs in the h1 setting, then the paper's CEM evaluation), with DelftBlue's
# own environments, the ones the paper's runs used:
#   training    /scratch/$USER/envs/smwm-eval-py312-torch251-cu121 (Python 3.12.8, torch 2.5.1+cu121)
#   evaluation  ~/conda-envs/biased-dreams-dreamer (torch 2.6.0+cu118, mujoco 3.3.0, dm_control 1.0.28,
#               pymunk 7.3.0), with the tasks, seeds and eval.yaml of ~/smwm-jobs/warmstart/eval_warmstart.sbatch
# and a frozen copy of this repository's planning/ as the code of both (so uncommitted model types such
# as lewam run without touching the checkout that other jobs train from).
#
# Usage (normally through submit_baselines.sh --cluster delftblue, which sets CODE):
#   sbatch --export=ALL,CODE=<snapshot>/planning train_eval_delftblue.sbatch <run> <eval_env> <training_seed> [label:overrides ...]
#   default labels: cem30 cem10 cem5 (the three CEM budgets of the paper's main table)
# Layout: B=/scratch/$USER/baselines with code/<timestamp>, runs/<run>, runs/<run>.provenance,
# evals/<env>/<run>/job_<id>/<label>, logs/. A run that has last.ckpt but no final_embeddings.pt is
# resumed; a finished run is only evaluated.
#SBATCH --job-name=smwm-baseline
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
#SBATCH --output=/scratch/jingyuansun/baselines/logs/%x-%j.out
set -euo pipefail
RUN=$1; ENV_SLUG=$2; TSEED=$3; shift 3
LABELS=("$@")
[ ${#LABELS[@]} -gt 0 ] || LABELS=("cem30:solver.n_steps=30" "cem10:solver.n_steps=10" "cem5:solver.n_steps=5")

B=/scratch/$USER/baselines
CODE=${CODE:?set CODE to the code snapshot (submit_baselines.sh does)}
CFG_DIR=$CODE/experiments/baselines/configs
DATA=/scratch/$USER/smwm-data
RUNS=$B/runs
TRAIN_PY=/scratch/$USER/envs/smwm-eval-py312-torch251-cu121/bin/python
EVAL_PY=$HOME/conda-envs/biased-dreams-dreamer/bin/python
module load 2025; module load cuda
export WANDB_MODE=offline WANDB__SERVICE_WAIT=300
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
echo "=== $RUN on $(hostname) job ${SLURM_JOB_ID:-local} $(date '+%F %T'); code $CODE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
[ -f "$CFG_DIR/$RUN.yaml" ] || { echo "missing config $CFG_DIR/$RUN.yaml" >&2; exit 2; }

if [ ! -s "$RUNS/$RUN/final_embeddings.pt" ]; then
  EXTRA=()
  if [ -s "$RUNS/$RUN/checkpoints/last.ckpt" ]; then
    EXTRA=(training.resume=true); echo "resuming from $RUNS/$RUN/checkpoints/last.ckpt"
  elif [ -e "$RUNS/$RUN" ]; then
    echo "$RUNS/$RUN exists without a checkpoint; move it away first" >&2; exit 3
  fi
  F=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$CFG_DIR/$RUN.yaml")
  [ -s "$DATA/$F.h5" ] && [ -s "$DATA/${F%_train}_eval.h5" ] || { echo "data of $F not in $DATA" >&2; exit 2; }
  # stage the training and held-out h5 to node-local disk if they fit (as the paper's jobs do)
  STAGE="${TMPDIR:-/tmp}/$USER/smwm-data-${SLURM_JOB_ID:-$$}"; mkdir -p "$STAGE"
  trap 'rm -rf "$STAGE"' EXIT
  NEED=$(( ( $(stat -c %s "$DATA/$F.h5") + $(stat -c %s "$DATA/${F%_train}_eval.h5") ) / 1073741824 + 5 ))
  AVAIL=$(df -BG --output=avail "$STAGE" | tail -1 | tr -dc 0-9)
  echo "node-local disk ${AVAIL}G free, need ${NEED}G for $F"
  if [ "$AVAIL" -gt "$NEED" ]; then
    T0=$(date +%s)
    cp "$DATA/$F.h5" "$DATA/${F%_train}_eval.h5" "$STAGE/"
    echo "staged in $(( $(date +%s) - T0 )) s"
    export EXTERNAL_DATA_ROOT="$STAGE"
  else
    echo "not enough node-local disk: reading from $DATA"; export EXTERNAL_DATA_ROOT="$DATA"
  fi
  mkdir -p "$RUNS/$RUN.provenance"
  cp "$CODE/../BASE_COMMIT" "$CODE/../PATCH_vs_BASE.diff" "$CFG_DIR/$RUN.yaml" "$RUNS/$RUN.provenance/" 2>/dev/null || true
  echo "$CODE" > "$RUNS/$RUN.provenance/code_snapshot"
  echo "=== train $(date '+%F %T')"
  cd "$CODE"
  REPO_ROOT="$CODE" RUNS_ROOT="$RUNS" srun "$TRAIN_PY" -u train.py --config-path "$CFG_DIR" --config-name "$RUN" \
      num_workers="${SLURM_CPUS_PER_TASK:-12}" ${EXTRA[@]+"${EXTRA[@]}"}
  [ -s "$RUNS/$RUN/checkpoints/last.ckpt" ] || { echo "training produced no checkpoint" >&2; exit 4; }
  [ -s "$RUNS/$RUN/final_embeddings.pt" ] || { echo "training did not finish (no final_embeddings.pt)" >&2; exit 5; }
  rm -rf "$STAGE"
fi

case "$ENV_SLUG" in
  tworoom) TASK_SEED=42025; SEED_BASE=52025 ;;
  reacher) TASK_SEED=43025; SEED_BASE=53025 ;;
  pusht)   TASK_SEED=44025; SEED_BASE=54025 ;;
  ogbcube) TASK_SEED=45025; SEED_BASE=55025 ;;
  ogbscene) TASK_SEED=46025; SEED_BASE=56025 ;;   # new task: next values of the same pattern
  ogbpointmaze) TASK_SEED=47025; SEED_BASE=57025 ;;
  ogbpuzzle) TASK_SEED=48025; SEED_BASE=58025 ;;
  *) echo "unknown eval env $ENV_SLUG" >&2; exit 2 ;;
esac
CEM_SEED=$((SEED_BASE + TSEED))
OUT=$B/evals/$ENV_SLUG/$RUN/job_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
echo "=== evaluate $RUN ($ENV_SLUG, task seed $TASK_SEED, CEM seed $CEM_SEED): ${#LABELS[@]} evals $(date '+%F %T')"
missing=0
for spec in "${LABELS[@]}"; do
  LABEL=${spec%%:*}; OVR=${spec#*:}
  mkdir -p "$OUT/$LABEL"; CONFIG=$OUT/$LABEL/eval.yaml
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
  REPO_ROOT="$CODE" EXTERNAL_DATA_ROOT="$DATA" STABLEWM_HOME="$DATA" RUNS_ROOT="$OUT" \
      "$EVAL_PY" -u "$CODE/eval.py" --config "$CONFIG" $OVR > "$OUT/$LABEL/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$OUT/$LABEL/eval.log" | grep -E "success_rate|Error|Traceback|rror:|valid starting" || true
  # mean time of one planning call: CEM iterations plus, for warm-start evals, the policy proposal
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$OUT/$LABEL/eval.log" | tee "$OUT/$LABEL/timing.txt"
  [ -s "$OUT/$LABEL/metrics.json" ] || { echo "no result for $LABEL (see $OUT/$LABEL/eval.log)" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
