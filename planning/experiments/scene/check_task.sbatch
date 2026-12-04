#!/bin/bash
# Check the Scene planning task and its end-effector rule on a GPU node (the env is built as in the
# evals), without a model: experiments/scene/check_scene_task.py on the held-out file, including
# the pass through stable-worldmodel's World and the cluster's eval code (25 envs). It runs on a V100:
# the same check of Puzzle on a gpu-a100-small slice ran out of that partition's 16 GB while building
# the second World, and EGL fell back to a software renderer there (1 h).
# Usage: sbatch check_task.sbatch [<code_dir> [<warmstart_dir> [extra args of check_scene_task.py ...]]]
#SBATCH --job-name=scene-check
#SBATCH --partition=gpu-v100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
CODE=${1:-$HOME/sensorimotor-world-model/planning}
W=${2:-$HOME/smwm-jobs/warmstart}
shift $(( $# < 2 ? $# : 2 ))
SRC=/scratch/$USER/smwm-data
PYTHON=$HOME/conda-envs/biased-dreams-dreamer/bin/python
module load 2025; module load cuda
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 STABLEWM_HOME="$SRC" REPO_ROOT="$W" WANDB_MODE=offline
echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-local}; code $CODE; eval code $W"
nvidia-smi -L || true
[ -s "$SRC/scene_single_expert_eval.h5" ] || { echo "missing $SRC/scene_single_expert_eval.h5: run prepare_data.sbatch first" >&2; exit 2; }
"$PYTHON" -u "$CODE/experiments/scene/check_scene_task.py" "$SRC/scene_single_expert_eval.h5" \
    --world --eval-py "$W/eval.py" "$@"
echo "=== done $(date '+%F %T')"
