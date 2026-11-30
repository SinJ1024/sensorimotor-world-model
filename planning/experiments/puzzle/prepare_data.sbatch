#!/bin/bash
# OGBench Puzzle data on DelftBlue: split LeWAM's puzzle_expert.h5 (downloaded and unpacked on a
# login node beforehand; the compute nodes have no internet) 90 / 10 by episode into
# /scratch/$USER/smwm-data/puzzle_expert_{train,eval}.h5 (experiments/puzzle/split_puzzle.py).
# CPU only. The task check (check_puzzle_task.py) needs a GPU node for rendering: check_task.sbatch.
#
# Usage: sbatch prepare_data.sbatch [<code_dir> [<source h5> [<out_dir>]]]
#   <code_dir>  the planning/ directory with experiments/puzzle (default: the checkout)
#   the split rule itself is always scripts/make_episode_splits.py of the checkout
#SBATCH --job-name=puzzle-data
#SBATCH --partition=compute-p1
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900M
set -euo pipefail
CODE=${1:-$HOME/sensorimotor-world-model/planning}
SOURCE=${2:-/scratch/$USER/smwm-data/hf/lewam-puzzle/puzzle_expert.h5}
OUT=${3:-/scratch/$USER/smwm-data}
PYTHON=$HOME/conda-envs/biased-dreams-dreamer/bin/python
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 BLOSC_NTHREADS=${SLURM_CPUS_PER_TASK:-8}
echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-local}; code $CODE"
[ -s "$SOURCE" ] || { echo "missing $SOURCE" >&2; exit 2; }
"$PYTHON" -u "$CODE/experiments/puzzle/split_puzzle.py" "$SOURCE" "$OUT" \
    --splits-script "$HOME/sensorimotor-world-model/planning/scripts/make_episode_splits.py"
ls -la "$OUT"/puzzle_expert_*.h5
echo "=== done $(date '+%F %T')"
