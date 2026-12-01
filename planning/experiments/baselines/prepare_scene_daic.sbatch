#!/bin/bash
# Build the OGBench Scene h5 files on DAIC from stable-worldmodel's Lance dataset (Hugging Face
# galilai-group/ogb_scene_single, downloaded beforehand to $SRC): convert to the LeWM h5 layout and
# split 90 / 10 by episode (planning/scripts/convert_scene_lance.py), working on node-local disk,
# then copy scene_single_expert_{train,eval}.h5 to the shared data folder.
# Usage: sbatch --export=ALL,CODE=<planning dir> prepare_scene_daic.sbatch
#SBATCH --job-name=bl-scene-data
#SBATCH --account=daic-eemcs-insy-sdm
#SBATCH --partition=all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines/logs/%x-%j.out
set -euo pipefail
B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines
CODE=${CODE:?set CODE to the planning dir}
DATA=/tudelft.net/staff-umbrella/mscworldmodels/smwm-data
SRC=$DATA/hf/ogb_scene_single
PY=$B/envs/tools-lance/bin/python
source "$B/env.sh"
echo "=== $(hostname) $(date '+%F %T')"; df -h /tmp | tail -1
# (skip huggingface_hub's .cache folder, which mirrors the repo layout)
LANCE_DIR=$( [ -d "$SRC/_versions" ] && echo "$SRC" || dirname "$(find "$SRC" -maxdepth 4 -name .cache -prune -o -type d -name _versions -print | head -1)" )
[ -d "$LANCE_DIR/_versions" ] || { echo "no Lance dataset under $SRC" >&2; exit 2; }
echo "Lance dataset: $LANCE_DIR"
WORK=/tmp/$USER/scene-${SLURM_JOB_ID:-$$}; mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
"$PY" -u "$CODE/scripts/convert_scene_lance.py" "$LANCE_DIR" "$WORK" --workers "${SLURM_CPUS_PER_TASK:-16}"
ls -la "$WORK"
for f in scene_single_expert_train.h5 scene_single_expert_eval.h5; do
  cp "$WORK/$f" "$DATA/$f.partial" && mv "$DATA/$f.partial" "$DATA/$f"
done
ls -la "$DATA"/scene_single_expert_*.h5
echo "=== done $(date '+%F %T')"
