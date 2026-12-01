#!/bin/bash
# PLDM / DINO-WM baseline on DAIC (daic01.hpc.tudelft.nl): train one run in the h1 setting, then
# run the paper's CEM evaluation on it.
#
# Usage (normally through submit_baselines.sh, which sets CODE to a frozen copy of planning/):
#   sbatch --export=ALL,CODE=<snapshot> train_eval_daic.sbatch <run> <eval_env> <training_seed> [label:overrides ...]
#   default labels: cem30 cem10 cem5 (the three CEM budgets of the paper's main table)
#
# Training: the run's config (experiments/baselines/configs/<run>.yaml) in the env that copies
# DelftBlue's training env (Python 3.12.8, torch 2.5.1+cu121). The training and held-out h5 are
# staged to node-local disk first (random reads from network storage are slow). A run that already
# has last.ckpt but no final_embeddings.pt is resumed (training.resume=true); a finished run is
# only evaluated.
# Evaluation: identical to DelftBlue's eval_warmstart.sbatch: eval.py of the same code, 100 tasks
# from the held-out episodes sampled with the env's task seed, goal 25 steps ahead, budget 50,
# CEM seed = env base + training seed, in the env that copies DelftBlue's eval env
# (torch 2.6.0+cu118, mujoco 3.3.0, dm_control 1.0.28, pymunk 7.3.0).
#
# Not on the RTX Pro 6000 nodes (gpu36-56): their Blackwell GPUs need a newer torch than the
# paper's environments.
#SBATCH --job-name=smwm-baseline
#SBATCH --account=daic-eemcs-insy-sdm
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu[36-56]
#SBATCH --time=2-00:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines/logs/%x-%j.out
set -euo pipefail
RUN=$1; ENV_SLUG=$2; TSEED=$3; shift 3
LABELS=("$@")
[ ${#LABELS[@]} -gt 0 ] || LABELS=("cem30:solver.n_steps=30" "cem10:solver.n_steps=10" "cem5:solver.n_steps=5")

B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines
CODE=${CODE:?set CODE to the code snapshot (submit_baselines.sh does)}
CFG_DIR=$CODE/experiments/baselines/configs
DATA=/tudelft.net/staff-umbrella/mscworldmodels/smwm-data
RUNS=$B/runs
TRAIN_PY=$B/envs/smwm-py312-torch251-cu121/bin/python
EVAL_PY=$B/envs/smwm-evalenv-py312-torch260-cu118/bin/python
source "$B/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline WANDB__SERVICE_WAIT=300
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
mkdir -p "/tmp/$USER/mpl"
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
  STAGE=/tmp/$USER/smwm-data-${SLURM_JOB_ID:-$$}; mkdir -p "$STAGE"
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
  # daic_pyhooks/sitecustomize.py: Lightning moves each checkpoint from node-local TMPDIR into the
  # run dir; across file systems that ends in a chmod which the share refuses (EPERM) after the data
  # is copied. The hook ignores that error. (A TMPDIR on the share instead breaks multiprocessing:
  # its Unix socket paths get too long.)
  PYTHONPATH="$CODE/experiments/baselines/daic_pyhooks" \
  REPO_ROOT="$CODE" RUNS_ROOT="$RUNS" "$TRAIN_PY" -u train.py --config-path "$CFG_DIR" --config-name "$RUN" \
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
  # eval.py's exit status is dropped above so that one failed eval does not stop the others; the job
  # itself must still fail, or Slurm reports COMPLETED for a run without results.
  [ -s "$OUT/$LABEL/metrics.json" ] || { echo "no result for $LABEL (see $OUT/$LABEL/eval.log)" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
