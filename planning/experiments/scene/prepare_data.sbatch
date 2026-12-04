#!/bin/bash
# OGBench Scene data on DelftBlue: convert stable-worldmodel's Lance dataset (Hugging Face
# galilai-group/ogb_scene_single, downloaded on a login node beforehand; the compute nodes have no
# internet) to the LeWM h5 layout and split it 90 / 10 by episode (planning/scripts/convert_scene_lance.py,
# split of scripts/make_episode_splits.py, seed 3072): scene_single_expert_{train,eval}.h5 in
# $OUT (default /scratch/$USER/smwm-data). The same conversion made DAIC's copies (experiments/baselines/prepare_scene_daic.sbatch:
# 9,000 + 1,000 episodes of 201 frames, 128 + 14 GB). CPU only; the work folder is on /scratch
# (the unsplit file is 142 GB) and is removed at the end.
#
# Usage: sbatch [--account=<your account>] prepare_data.sbatch [<code_dir>]
#   <code_dir>  the planning/ directory with scripts/convert_scene_lance.py (default: the checkout)
#   SRC=<dir>   the downloaded Lance dataset (default /scratch/$USER/smwm-data/hf/ogb_scene_single)
#   PY=<python> a Python with pylance, pyarrow, h5py, hdf5plugin, Pillow and numpy
#               (default /scratch/$USER/envs/tools-lance/bin/python)
#   OUT=<dir>   where the two files go (default /scratch/$USER/smwm-data)
# The --account below is ours: on another account, pass yours to sbatch. Our files came from
# revision fd76faa00136c3fd652f320c7b19a2e293f4089a of the Hugging Face repo, converted on DAIC with
# Python 3.12.8, pylance 14.0.3, pyarrow 20.0.0, h5py 3.16.0, hdf5plugin 7.1.0, numpy 2.5.2,
# pillow 12.3.0 (experiments/baselines/HANDOVER.md, section 2, has the download and the checks).
# Disk: about 285 GB on /scratch during the job (the unsplit file and the two split files), 142 GB after.
# This DelftBlue version has not been run yet; the DAIC version of the same steps made our files.
#SBATCH --job-name=scene-data
#SBATCH --partition=compute-p1
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3900M
set -euo pipefail
CODE=${1:-$HOME/sensorimotor-world-model/planning}
SRC=${SRC:-/scratch/$USER/smwm-data/hf/ogb_scene_single}
PY=${PY:-/scratch/$USER/envs/tools-lance/bin/python}
OUT=${OUT:-/scratch/$USER/smwm-data}
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 BLOSC_NTHREADS=${SLURM_CPUS_PER_TASK:-16}
echo "=== $(date '+%F %T') on $(hostname), job ${SLURM_JOB_ID:-local}; code $CODE; python $PY"
[ -x "$PY" ] || { echo "no python at $PY (set PY)" >&2; exit 2; }
for f in scene_single_expert_train.h5 scene_single_expert_eval.h5; do
  [ -e "$OUT/$f" ] && { echo "$OUT/$f exists: not overwritten" >&2; exit 3; }
done
# (skip huggingface_hub's .cache folder, which mirrors the repo layout)
LANCE_DIR=$( [ -d "$SRC/_versions" ] && echo "$SRC" || dirname "$(find "$SRC" -maxdepth 4 -name .cache -prune -o -type d -name _versions -print | head -1)" )
[ -d "$LANCE_DIR/_versions" ] || { echo "no Lance dataset under $SRC" >&2; exit 2; }
echo "Lance dataset: $LANCE_DIR"
WORK=/scratch/$USER/scene-convert-${SLURM_JOB_ID:-$$}; mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
"$PY" -u "$CODE/scripts/convert_scene_lance.py" "$LANCE_DIR" "$WORK" --workers "${SLURM_CPUS_PER_TASK:-16}"
ls -la "$WORK"
for f in scene_single_expert_train.h5 scene_single_expert_eval.h5; do
  mv "$WORK/$f" "$OUT/$f.partial" && mv "$OUT/$f.partial" "$OUT/$f"
done
ls -la "$OUT"/scene_single_expert_*.h5
echo "=== done $(date '+%F %T')"
