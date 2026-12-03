#!/bin/bash
# Initial-sigma sweep of the policy warm-start on DelftBlue: one evaluation-only job per target
# (eval_sigma_sweep.sbatch: 2 check evals on the paper's tasks + the grid on the validation tasks).
# Targets whose labels all have a result, and jobs already in the queue, are skipped.
# Usage: bash submit_sigma_sweep.sh            # dry run: checks and the job list, submits nothing
#        SUBMIT=1 bash submit_sigma_sweep.sh   # submit
# Settings (environment variables):
#   TARGETS="pusht cube"   pusht cube puzzle puzzle_dz (the seed-SEED run of the paper's default head
#                          (+ goal); puzzle_dz = the displacement + goal head, whose warm-start is below plain CEM)
#   SEED=0                 training seed of the runs (also the CEM seed offset of the evals)
#   SIGMAS WARM_ITERS CEM_SIGMAS CEM_ITERS   the grid (defaults in eval_sigma_sweep.sbatch)
#   WALL=hh:mm:ss          time limit per job (default pusht 5 h, cube 7 h, puzzle 6 h; estimated job
#                          length 2-2.5 h, 3-3.5 h and 3.5 h from the measured length of single evals)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${SWEEP_ROOT:-/scratch/$USER/smwm-sigma-sweep}; L=${SMWM_LOGS:-$HOME/smwm-logs}
W_PAPER=${WARMSTART_DIR:-$HOME/smwm-jobs/warmstart}            # eval code of the paper's evals
PUZZLE_SNAP=${PUZZLE_SNAP:-/scratch/$USER/puzzle/code_20261130}  # code of the Puzzle runs' evals
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
read -r -a TARGETS <<< "${TARGETS:-pusht cube}"
SEED=${SEED:-0}; SUBMIT=${SUBMIT:-0}
export SIGMAS WARM_ITERS CEM_SIGMAS CEM_ITERS 2>/dev/null || true

problem() {  # fatal when submitting, a warning in a dry run
  if [ "$SUBMIT" = 1 ]; then echo "ERROR: $*" >&2; exit 1; else echo "WARNING: $*"; fi
}
target() {  # $1 = target -> "<run> <eval env> <default time limit>"
  case "$1" in
    pusht)     echo "pusht_policy_mlp_c2k1_noact_goalfinal_seed$SEED pusht 05:00:00" ;;
    cube)      echo "cube_policy_mlp_c2k1_noact_goalfinal_seed$SEED ogbcube 07:00:00" ;;
    puzzle)    echo "puzzle_policy_mlp_c2k1_noact_goalfinal_seed$SEED ogbpuzzle 06:00:00" ;;
    puzzle_dz) echo "puzzle_policy_mlp_c2k1_noact_delta_goalfinal_seed$SEED ogbpuzzle 06:00:00" ;;
    *) echo "unknown target '$1' (pusht cube puzzle puzzle_dz)" >&2; exit 1 ;;
  esac
}
for t in "${TARGETS[@]}"; do target "$t" > /dev/null; done   # stops on an unknown target
[ -s "$HERE/eval_sigma_sweep.sbatch" ] && [ -s "$HERE/check_configs.py" ] || problem "job files missing in $HERE"
[ -x "$EVAL_PY" ] || problem "no eval Python $EVAL_PY"

queued=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)
in_queue=$(squeue -u "$USER" -h 2>/dev/null | wc -l | tr -d ' ' || true)
echo "targets: ${TARGETS[*]}   seed: $SEED   results: $ROOT"
jobs=(); n_skip=0
for t in "${TARGETS[@]}"; do
  read -r run slug wall_time <<< "$(target "$t")"
  if [ "$slug" = ogbpuzzle ]; then w=$PUZZLE_SNAP/warmstart; code=$PUZZLE_SNAP/planning
  else w=$W_PAPER; code=; fi
  # the same checks as the job, so that a job never waits in the queue for a missing file
  for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml; do
    [ -s "$w/$f" ] || problem "$t: no $w/$f"
  done
  env_cfg=$w/config/eval/env/$slug.yaml
  if [ -n "$code" ]; then
    env_cfg=$code/config/eval/env/$slug.yaml
    for f in puzzle_env.py experiments/puzzle/run_eval.py; do [ -s "$code/$f" ] || problem "$t: no $code/$f"; done
  fi
  [ -s "$env_cfg" ] || problem "$t: no $env_cfg"
  if [ ! -s "$R/$run/config.yaml" ] || [ ! -s "$R/$run/checkpoints/last.ckpt" ]; then
    problem "$t: no finished run $R/$run"; continue
  fi
  eval_set=$(awk '/^eval:/{e=1; next} /^[^ #]/{e=0} e && /^  dataset_name:/{print $2; exit}' "$env_cfg" 2>/dev/null || true)
  train_set=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$R/$run/config.yaml")
  for f in "$eval_set" "$train_set"; do
    if [ -z "$f" ] || [ ! -s "$SRC/$f.h5" ]; then problem "$t: missing data file $SRC/$f.h5"; fi
  done
  labels=$(LIST_LABELS=1 bash "$HERE/eval_sigma_sweep.sbatch" "$run" "$slug" "$SEED")
  n_labels=$(wc -l <<< "$labels" | tr -d ' '); n_done=0
  for l in $labels; do
    if ls "$ROOT/$slug/$run"/job_*/"$l"/metrics.json >/dev/null 2>&1; then n_done=$((n_done + 1)); fi
  done
  if [ "$n_done" -eq "$n_labels" ]; then echo "SKIP  $run (all $n_labels evals done)"; n_skip=$((n_skip + 1)); continue; fi
  if grep -qx "sigma-$run" <<< "$queued"; then echo "SKIP  $run (already in the queue)"; n_skip=$((n_skip + 1)); continue; fi
  jobs+=("$run $slug ${WALL:-$wall_time} $w ${code:--} $((n_labels - n_done))")
done

if [ "$SUBMIT" = 1 ] && [ $((in_queue + ${#jobs[@]})) -gt 100 ]; then
  echo "ERROR: ${#jobs[@]} new jobs + $in_queue in the queue exceed the limit of 100 submitted jobs" >&2; exit 1
fi
[ "$SUBMIT" = 1 ] && mkdir -p "$L"
for job in ${jobs[@]+"${jobs[@]}"}; do
  read -r run slug wall_time w code n_todo <<< "$job"
  exports="ALL,WARMSTART_DIR=$w,SWEEP_DIR=$HERE,SWEEP_ROOT=$ROOT,SMWM_RUNS=$R,SMWM_DATA=$SRC,EVAL_PY=$EVAL_PY"
  [ "$code" = - ] || exports+=",CODE_DIR=$code"
  cmd=(sbatch --time="$wall_time" -J "sigma-$run" --output="$L/sigma-$run-%j.out"
       --export="$exports" "$HERE/eval_sigma_sweep.sbatch" "$run" "$slug" "$SEED")
  if [ "$SUBMIT" = 1 ]; then printf '%-54s ' "$run"; "${cmd[@]}"
  else printf '%-54s %-9s %2d evals, limit %s\n' "$run" "$slug" "$n_todo" "$wall_time"; fi
done
echo "jobs: ${#jobs[@]}, skipped: $n_skip   (jobs of this account in the queue now: $in_queue)"
[ "$SUBMIT" = 1 ] || echo "dry run: nothing was submitted (SUBMIT=1 to submit)"
