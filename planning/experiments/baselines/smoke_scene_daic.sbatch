#!/bin/bash
# Smoke test of the OGBench Scene setup on DAIC, run after prepare_scene_daic.sbatch and before any Scene training:
#   1) the eval config (config/eval/env/ogbscene.yaml) with a random policy on 10 held-out tasks: restoring the
#      start state and the goal (callables), the success flag and the rendering in the eval env;
#   2) for each run, 10 epochs x 3 batches of training on the Scene data (loader keys, proprio merge, goal frames,
#      a complete epoch-9 checkpoint), then the CEM eval of eval.py on a few tasks (10; DINO-WM 2, it plans slowly).
# Usage: sbatch --export=ALL,CODE=<planning dir> smoke_scene_daic.sbatch [runs...]
#        (default: scene_sigreg_seed0 scene_policy_mlp_c2k1_noact_goalfinal_seed0 scene_pldm_seed0 scene_dinowm_seed0)
#SBATCH --job-name=bl-scene-smoke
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
RUNS=("$@")
[ ${#RUNS[@]} -gt 0 ] || RUNS=(scene_sigreg_seed0 scene_policy_mlp_c2k1_noact_goalfinal_seed0 scene_pldm_seed0 scene_dinowm_seed0)
B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines
CODE=${CODE:-$B/repo/planning}
CFG=$CODE/experiments/baselines/configs
DATA=/tudelft.net/staff-umbrella/mscworldmodels/smwm-data
TRAIN_PY=$B/envs/smwm-py312-torch251-cu121/bin/python
EVAL_PY=$B/envs/smwm-evalenv-py312-torch260-cu118/bin/python
source "$B/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HYDRA_FULL_ERROR=1
mkdir -p "/tmp/$USER/mpl"
SM=$B/smoke/scene-${SLURM_JOB_ID:-local}; mkdir -p "$SM"
echo "=== Scene smoke on $(hostname) $(date '+%F %T'), code $CODE"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
ls -la "$DATA"/scene_single_expert_{train,eval}.h5
cd "$CODE"
# checkpoint moves onto the share: see daic_pyhooks/sitecustomize.py and train_eval_daic.sbatch
# (TMPDIR stays node-local: on the share the Unix socket paths of multiprocessing get too long)
export PYTHONPATH="$CODE/experiments/baselines/daic_pyhooks"

eval_yaml() {  # <out yaml> <runs block> <num_eval> <seed>
  cat > "$1" <<YAML
defaults:
  - /eval/base
  - /eval/env/ogbscene
  - _self_
hydra:
  searchpath: ["file://\${oc.env:REPO_ROOT}/config"]
seed: $4
runs:
$2
eval:
  num_eval: $3
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: 46025
  save_video: false
YAML
}
run_eval() {  # <dir>
  local T0; T0=$(date +%s)
  REPO_ROOT="$CODE" EXTERNAL_DATA_ROOT="$DATA" STABLEWM_HOME="$DATA" RUNS_ROOT="$1" \
      "$EVAL_PY" -u "$CODE/eval.py" --config "$1/eval.yaml" > "$1/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$1/eval.log" | grep -E "success_rate|valid starting|CEM solve time|Error|Traceback|rror:" | tail -6 || true
  echo "  eval wall $(( $(date +%s) - T0 )) s"
}

echo "=== [random policy] 10 tasks"
mkdir -p "$SM/eval_random"
eval_yaml "$SM/eval_random/eval.yaml" "  - name: random
    policy: random" 10 56025
run_eval "$SM/eval_random"

for RUN in "${RUNS[@]}"; do
  echo "=== [$RUN] pipeline: 10 epochs x 3 steps"
  EXTERNAL_DATA_ROOT="$DATA" RUNS_ROOT="$SM/runs" REPO_ROOT="$CODE" "$TRAIN_PY" -u train.py --config-path "$CFG" --config-name "$RUN" \
      subdir="pipe_$RUN" trainer.max_epochs=10 +trainer.limit_train_batches=3 trainer.val_check_interval=3 \
      trainer.limit_val_batches=2 +trainer.enable_progress_bar=false wandb.enabled=false \
      artifacts.embedding_subset_size=256 num_workers="${SLURM_CPUS_PER_TASK:-12}" > "$SM/pipe_$RUN.log" 2>&1 || true
  grep -E "model.type|trainable|Error|Traceback" "$SM/pipe_$RUN.log" | tail -4 || true
  ls -la "$SM/runs/pipe_$RUN/checkpoints/" 2>&1 | tail -2
  N=10; [[ "$RUN" == *dinowm* ]] && N=2
  echo "=== [$RUN] CEM eval on $N tasks"
  mkdir -p "$SM/eval_$RUN"
  eval_yaml "$SM/eval_$RUN/eval.yaml" "  - name: smoke
    run_dir: $SM/runs/pipe_$RUN" "$N" 56025
  run_eval "$SM/eval_$RUN"
done
echo "=== done $(date '+%F %T'); logs in $SM"
