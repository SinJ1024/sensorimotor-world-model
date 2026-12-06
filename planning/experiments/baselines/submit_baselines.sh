#!/bin/bash
# Submit the baseline runs listed in configs/runs.tsv, one train+eval job each, on DAIC
# (train_eval_daic.sbatch, the default) or on DelftBlue (train_eval_delftblue.sbatch). Run on the
# cluster's login node from the synced code:
#   bash $B/repo/planning/experiments/baselines/submit_baselines.sh [--cluster daic|delftblue] [--dry-run] [--only REGEX]
#   B = /tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines (DAIC), /scratch/$USER/baselines (DelftBlue)
# It first freezes the synced code ($B/repo: planning/, BASE_COMMIT, PATCH_vs_BASE.diff) into
# $B/code/<timestamp>, so later edits do not change queued jobs, and skips runs that are already
# queued or running (by job name), already evaluated (every eval has a metrics.json), or whose data
# files are missing. A run with only some of its evals is resubmitted for the missing ones.
# Since 2026-12-06 PLDM and DINO-WM are no longer run (the baselines are LeWM, SMWM and LeWAM without
# SIGReg), but configs/runs.tsv still lists them: always pass --only, e.g. --only '_(lewam_nosigreg|sigreg|inverse)'.
set -euo pipefail
DRY=0; ONLY=.; CLUSTER=daic
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --only) ONLY=$2; shift ;;
    --cluster) CLUSTER=$2; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
case "$CLUSTER" in
  daic)      B=/tudelft.net/staff-umbrella/mscworldmodels/jingyuansun/baselines
             DATA=/tudelft.net/staff-umbrella/mscworldmodels/smwm-data; JOB=train_eval_daic.sbatch ;;
  delftblue) B=/scratch/$USER/baselines; DATA=/scratch/$USER/smwm-data; JOB=train_eval_delftblue.sbatch ;;
  *) echo "unknown cluster $CLUSTER (daic | delftblue)" >&2; exit 2 ;;
esac

# wall time per method and dataset (A40 / L40); resubmitting a timed-out run resumes it
walltime() {
  case "$1:$2" in
    pldm:tworoom) echo 08:00:00 ;;   pldm:pusht) echo 16:00:00 ;;   pldm:cube) echo 24:00:00 ;;
    pldm:reacher*) echo 20:00:00 ;;
    dinowm:tworoom) echo 16:00:00 ;; dinowm:pusht) echo 1-12:00:00 ;; dinowm:cube) echo 2-00:00:00 ;;
    dinowm:reacher*) echo 2-00:00:00 ;;
    dinowm:scene) echo 2-12:00:00 ;;
    # LeWAM, measured on DelftBlue's A100 (2026-11-29): 0.33-0.39 s per step, i.e. 3.3 h (TwoRoom) to 7.5 h
    # of training, plus staging, start-up and about 0.5 h for the three evals
    lewam*:tworoom) echo 06:00:00 ;;
    *:scene) echo 1-12:00:00 ;;
    lewam*:*) echo 12:00:00 ;;
    *) echo 1-00:00:00 ;;
  esac
}
# DelftBlue (education account): at most 24 h per job; a longer run is resumed by a second job
cap() { if [ "$CLUSTER" = delftblue ] && [[ "$1" == *-* ]]; then echo 24:00:00; else echo "$1"; fi; }

STAMP=$(date +%Y%m%d-%H%M%S)
SNAP=$B/code/$STAMP
if [ "$DRY" = 0 ]; then
  mkdir -p "$SNAP"
  cp -r "$B/repo/planning" "$SNAP/planning" 2>/dev/null
  cp "$B/repo/BASE_COMMIT" "$B/repo/PATCH_vs_BASE.diff" "$SNAP/" 2>/dev/null
  find "$SNAP" -name __pycache__ -prune -exec rm -rf {} +
  echo "code snapshot $SNAP (base $(cat "$SNAP/BASE_COMMIT"))"
fi
CODE=$SNAP/planning
MANIFEST=$B/repo/planning/experiments/baselines/configs/runs.tsv
QUEUED=$(squeue -h -u "$USER" -o "%j" | sort -u)
n=0
while IFS=$'\t' read -r run method dataset env seed train_file; do
  [ "$run" = run ] && continue
  [[ "$run" =~ $ONLY ]] || continue
  name="bl-$run"
  if grep -qx "$name" <<< "$QUEUED"; then echo "skip $run: queued or running"; continue; fi
  # Every eval of the run, the default labels of run_baseline.sh (keep the two lists the same; the job
  # itself defaults to the first three): plain CEM at 30 / 10 / 5 iterations for a baseline; for a run
  # of our model (policy, policy_goal, policy_delta, policy_delta_goal) 15 evals: plain CEM (cem<n>)
  # and CEM started from the head's proposal (mean<n>) at 30, 10, 5, 20, 3, 2 and 1 iterations, and
  # the head alone (policy).
  case "$method" in
    policy|policy_*)
      all=()
      for k in 30 10 5; do all+=("cem$k:solver.n_steps=$k" "mean$k:solver.n_steps=$k warmstart.mode=mean"); done
      all+=("policy:warmstart.mode=policy")
      for k in 20 3 2 1; do all+=("cem$k:solver.n_steps=$k" "mean$k:solver.n_steps=$k warmstart.mode=mean"); done ;;
    *) all=("cem30:solver.n_steps=30" "cem10:solver.n_steps=10" "cem5:solver.n_steps=5") ;;
  esac
  # A run is evaluated only when each of them has a result in one of its jobs. cem30 alone says
  # nothing: it runs first, and a job that is cut off or fails later leaves the other evals missing.
  # Such a run is submitted again with the missing evals only.
  labels=()
  for spec in "${all[@]}"; do
    ls "$B/evals/$env/$run"/job_*/"${spec%%:*}"/metrics.json >/dev/null 2>&1 || labels+=("$spec")
  done
  if [ ${#labels[@]} = 0 ]; then echo "skip $run: evaluated"; continue; fi
  if [ ! -s "$DATA/$train_file.h5" ] || [ ! -s "$DATA/${train_file%_train}_eval.h5" ]; then
    echo "skip $run: $train_file data not in $DATA"; continue
  fi
  [ ${#labels[@]} = ${#all[@]} ] || echo "$run: evals still missing: $(printf '%s ' "${labels[@]%%:*}")"
  t=$(cap "$(walltime "$method" "$dataset")")
  cmd=(sbatch --job-name="$name" --time="$t" --export=ALL,CODE="$CODE"
       "$CODE/experiments/baselines/$JOB" "$run" "$env" "$seed" "${labels[@]}")
  if [ "$DRY" = 1 ]; then echo "${cmd[*]}"; else echo "$run ($t): $("${cmd[@]}")"; fi
  n=$((n + 1))
done < "$MANIFEST"
echo "$n jobs $([ "$DRY" = 1 ] && echo 'would be ' )submitted"
