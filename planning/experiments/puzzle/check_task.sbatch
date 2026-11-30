#!/bin/bash
# Check the Puzzle planning task on a GPU node (EGL rendering as in the evals), without a model:
# experiments/puzzle/check_puzzle_task.py on the held-out file, including the pass through
# stable-worldmodel's World and the cluster's eval code. One slice of gpu-a100-small is enough
# (that partition allows at most 2 CPUs per task and 8000 MB per CPU, so the World pass uses 25 envs).
# Usage: sbatch check_task.sbatch [<code_dir> [<warmstart_dir> [extra args of check_puzzle_task.py ...]]]
#SBATCH --job-name=puzzle-check
#SBATCH --partition=gpu-a100-small
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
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
[ -s "$SRC/puzzle_expert_eval.h5" ] || { echo "missing $SRC/puzzle_expert_eval.h5: run prepare_data.sbatch first" >&2; exit 2; }
"$PYTHON" -u "$CODE/experiments/puzzle/check_puzzle_task.py" "$SRC/puzzle_expert_eval.h5" \
    --png "/scratch/$USER/puzzle/logs/check_frames_${SLURM_JOB_ID:-local}.png" --world --eval-py "$W/eval.py" "$@"
echo "=== done $(date '+%F %T')"
