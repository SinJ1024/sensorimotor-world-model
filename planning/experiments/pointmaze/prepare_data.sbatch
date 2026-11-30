#!/bin/bash
# PointMaze-Large data on DelftBlue: render the official OGBench state dataset into our h5 layout
# (scripts/convert_pointmaze_ogbench.py), then check the planning task without a model
# (check_pointmaze_task.py). Runs on a GPU node with MUJOCO_GL=egl, in the Python env of the planning
# evals, so the stored frames are the frames an eval renders.
#
# The two source files must already be in <src_dir> (a login node has to download them, the
# compute nodes have no internet):
#   https://rail.eecs.berkeley.edu/datasets/ogbench/pointmaze-large-navigate-v0.npz      (20.4 MB)
#   https://rail.eecs.berkeley.edu/datasets/ogbench/pointmaze-large-navigate-v0-val.npz  ( 2.0 MB)
#
# Usage: sbatch prepare_data.sbatch [<code_dir> [<src_dir> [<out_dir>]]]
#   <code_dir>  the planning/ directory to take the two scripts from
#               (default $HOME/sensorimotor-world-model/planning)
#   <src_dir>   default /scratch/$USER/pointmaze/src
#   <out_dir>   default /scratch/$USER/smwm-data  (pointmaze_large_train.h5, pointmaze_large_eval.h5)
#SBATCH --job-name=pmaze-data
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
CODE=${1:-$HOME/sensorimotor-world-model/planning}
SRC=${2:-/scratch/$USER/pointmaze/src}
OUT=${3:-/scratch/$USER/smwm-data}
PYTHON=$HOME/conda-envs/biased-dreams-dreamer/bin/python
module load 2025; module load cuda
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-local}; code $CODE"
nvidia-smi -L
for f in pointmaze-large-navigate-v0.npz pointmaze-large-navigate-v0-val.npz; do
  [ -s "$SRC/$f" ] || { echo "missing $SRC/$f (download it on a login node)" >&2; exit 2; }
done
if [ -s "$OUT/pointmaze_large_train.h5" ] && [ -s "$OUT/pointmaze_large_eval.h5" ]; then
  echo "both h5 files exist in $OUT: conversion skipped"
else
  echo "=== convert $(date +%T)"
  "$PYTHON" -u "$CODE/scripts/convert_pointmaze_ogbench.py" "$SRC" "$OUT" --workers "$(( ${SLURM_CPUS_PER_TASK:-12} - 4 ))"
fi
ls -la "$OUT"/pointmaze_large_*.h5
echo "=== check the task $(date +%T)"
"$PYTHON" -u "$CODE/experiments/pointmaze/check_pointmaze_task.py" "$OUT/pointmaze_large_eval.h5"
echo "=== done $(date '+%F %T')"
