#!/bin/bash
# Smoke test of the PLDM / DINO-WM baselines on DAIC before the real runs, on TwoRoom:
#   1) throughput: 1 epoch x 200 full batches (batch 256) of each method, timed from the line
#      "Verified LR scheduler" (training starts) to the end of the process;
#   2) pipeline: 10 epochs x 3 batches (a complete epoch-9 checkpoint, as eval.py requires), then
#      the CEM eval of eval.py on 10 tasks in the eval env (load, plan, success rate, plan time).
# Usage: sbatch --export=ALL,CODE=<planning dir> smoke_daic.sbatch [methods...]   (default: pldm dinowm)
#SBATCH --job-name=bl-smoke
#SBATCH --account=daic-eemcs-insy-sdm
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu[36-56]
#SBATCH --time=03:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines/logs/%x-%j.out
set -euo pipefail
METHODS=("$@"); [ ${#METHODS[@]} -gt 0 ] || METHODS=(pldm dinowm)
B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines
CODE=${CODE:-$B/repo/planning}
CFG=$CODE/experiments/baselines/configs
DATA=/tudelft.net/staff-umbrella/mscworldmodels/smwm-data
TRAIN_PY=$B/envs/smwm-py312-torch251-cu121/bin/python
EVAL_PY=$B/envs/smwm-evalenv-py312-torch260-cu118/bin/python
source "$B/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
mkdir -p "/tmp/$USER/mpl"
SM=$B/smoke/${SLURM_JOB_ID:-local}; mkdir -p "$SM"
echo "=== smoke on $(hostname) $(date '+%F %T'), code $CODE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
df -h /tmp | tail -1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 20 > "$SM/gpu.csv" &
GPUMON=$!
STAGE=/tmp/$USER/smwm-smoke-${SLURM_JOB_ID:-$$}; mkdir -p "$STAGE"
trap 'rm -rf "$STAGE"; kill $GPUMON 2>/dev/null || true' EXIT
T0=$(date +%s); cp "$DATA/tworoom_train.h5" "$DATA/tworoom_eval.h5" "$STAGE/"; echo "staged TwoRoom in $(( $(date +%s) - T0 )) s"
cd "$CODE"
# checkpoint moves onto the share: see daic_pyhooks/sitecustomize.py and train_eval_daic.sbatch
export PYTHONPATH="$CODE/experiments/baselines/daic_pyhooks"
stamp() { gawk '{ print strftime("%H:%M:%S"), $0; fflush() }'; }
for M in "${METHODS[@]}"; do
  RUN=tworoom_${M}_seed0
  echo "=== [$M] throughput: 200 steps"
  EXTERNAL_DATA_ROOT="$STAGE" RUNS_ROOT="$SM/runs" REPO_ROOT="$CODE" "$TRAIN_PY" -u train.py --config-path "$CFG" --config-name "$RUN" \
      subdir="thr_$M" trainer.max_epochs=1 +trainer.limit_train_batches=200 trainer.val_check_interval=200 \
      trainer.limit_val_batches=5 +trainer.enable_progress_bar=false wandb.enabled=false \
      artifacts.embedding_subset_size=256 num_workers="${SLURM_CPUS_PER_TASK:-12}" 2>&1 | stamp > "$SM/thr_$M.log" || true
  grep -E "model.type|Verified LR|Error|Traceback" "$SM/thr_$M.log" | tail -5
  # (|| true: a failed throughput run must not stop the pipeline test below)
  s=$(grep -m1 "Verified LR" "$SM/thr_$M.log" | cut -c1-8 || true); e=$(tail -1 "$SM/thr_$M.log" | cut -c1-8 || true)
  [ -n "$s" ] && echo "[$M] 200 steps (+5 val batches) from $s to $e: $(( $(date -d "$e" +%s) - $(date -d "$s" +%s) )) s"
  tail -3 "$SM/runs/thr_$M/lightning/local/metrics.csv" 2>/dev/null | cut -c1-300 || true

  echo "=== [$M] pipeline: 10 epochs x 3 steps, then eval on 10 tasks"
  EXTERNAL_DATA_ROOT="$STAGE" RUNS_ROOT="$SM/runs" REPO_ROOT="$CODE" "$TRAIN_PY" -u train.py --config-path "$CFG" --config-name "$RUN" \
      subdir="pipe_$M" trainer.max_epochs=10 +trainer.limit_train_batches=3 trainer.val_check_interval=3 \
      trainer.limit_val_batches=2 +trainer.enable_progress_bar=false wandb.enabled=false \
      artifacts.embedding_subset_size=256 num_workers="${SLURM_CPUS_PER_TASK:-12}" > "$SM/pipe_$M.log" 2>&1 || true
  grep -E "Error|Traceback" "$SM/pipe_$M.log" | tail -3 || true
  ls -la "$SM/runs/pipe_$M/checkpoints/" "$SM/runs/pipe_$M/final_embeddings.pt" 2>&1 | tail -3
  mkdir -p "$SM/eval_$M"
  cat > "$SM/eval_$M/eval.yaml" <<YAML
defaults:
  - /eval/base
  - /eval/env/tworoom
  - _self_
hydra:
  searchpath: ["file://\${oc.env:REPO_ROOT}/config"]
seed: 52025
runs:
  - name: smoke
    run_dir: $SM/runs/pipe_$M
eval:
  num_eval: 10
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: 42025
  save_video: false
YAML
  T0=$(date +%s)
  REPO_ROOT="$CODE" EXTERNAL_DATA_ROOT="$DATA" STABLEWM_HOME="$DATA" RUNS_ROOT="$SM/eval_$M" \
      "$EVAL_PY" -u "$CODE/eval.py" --config "$SM/eval_$M/eval.yaml" > "$SM/eval_$M/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$SM/eval_$M/eval.log" | grep -E "success_rate|CEM solve time|Error|Traceback|rror:" | tail -6 || true
  echo "[$M] eval wall $(( $(date +%s) - T0 )) s"
done
echo "=== GPU memory peak (MiB): $(cut -d, -f2 "$SM/gpu.csv" | tr -dc '0-9\n' | sort -n | tail -1)"
echo "=== done $(date '+%F %T'); logs in $SM"
