#!/bin/bash
# Action-scaler check of the Reacher-PD runs on DelftBlue: one evaluation-only job per run
# (eval_action_scaler.sbatch: the paper's setting as a check + the training file's action statistics).
# Runs whose labels all have a result, and jobs already in the queue, are skipped. When submitting, the
# code is first frozen into $SCALER_ROOT/code/<timestamp>/planning (with the commit and the uncommitted
# changes), so later pulls do not change queued jobs.
# Usage: bash submit_action_scaler.sh            # dry run: checks and the job list, submits nothing
#        SUBMIT=1 bash submit_action_scaler.sh   # freeze the code and submit
# Settings (environment variables):
#   TARGETS="inverse lewm policy_goal"   methods of the paper's main table (default); also policy,
#                          policy_delta, policy_delta_goal (the other head inputs of the appendix)
#   SEEDS="0"              training seeds (also the CEM seed offsets of the evals)
#   ITERS=30,10,5          CEM iterations of the train_ labels (the paper's main table; 1,2,3,5,10,20,30
#                          for the iterations table)
#   WALL=hh:mm:ss          time limit per job (default: 10 min per eval + 20 min, at least 1 h; a Reacher
#                          eval took 4 to 9 min on gpu-a100 at 5 to 30 iterations)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(cd "$HERE/../.." && pwd)
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${SCALER_ROOT:-/scratch/$USER/smwm-action-scaler}; L=${SMWM_LOGS:-$HOME/smwm-logs}
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
read -r -a TARGETS <<< "${TARGETS:-inverse lewm policy_goal}"
read -r -a SEEDS <<< "${SEEDS:-0}"
ITERS=${ITERS:-30,10,5}; SUBMIT=${SUBMIT:-0}
SLUG=reacher   # Reacher-PD runs plan on the Reacher env (tasks from reacher_eval.h5)
export ITERS

problem() {  # fatal when submitting, a warning in a dry run
  if [ "$SUBMIT" = 1 ]; then echo "ERROR: $*" >&2; exit 1; else echo "WARNING: $*"; fi
}
run_name() {  # $1 = method, $2 = seed -> the paper's Reacher-PD run
  case "$1" in
    inverse)           echo "reacher_mix_inverse_seed$2" ;;
    lewm)              echo "reacher_mix_sigreg_seed$2" ;;
    policy_goal)       echo "reacher_mix_policy_mlp_c2k1_noact_goalfinal_seed$2" ;;
    policy)            echo "reacher_mix_policy_mlp_c2k1_noact_seed$2" ;;
    policy_delta)      echo "reacher_mix_policy_mlp_c2k1_noact_delta_seed$2" ;;
    policy_delta_goal) echo "reacher_mix_policy_mlp_c2k1_noact_delta_goalfinal_seed$2" ;;
    *) echo "unknown target '$1' (inverse lewm policy_goal policy policy_delta policy_delta_goal)" >&2; exit 1 ;;
  esac
}
for t in "${TARGETS[@]}"; do run_name "$t" 0 > /dev/null; done   # stops on an unknown target
for s in "${SEEDS[@]}"; do [[ "$s" =~ ^[0-4]$ ]] || { echo "seeds are 0-4, got '$s'" >&2; exit 1; }; done
[ -s "$HERE/eval_action_scaler.sbatch" ] && [ -s "$HERE/check_configs.py" ] || problem "job files missing in $HERE"
[ -x "$EVAL_PY" ] || problem "no eval Python $EVAL_PY"
for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml "config/eval/env/$SLUG.yaml"; do
  [ -s "$CODE/$f" ] || problem "no $CODE/$f"
done
grep -q 'cfg\["eval"\].get("action_stats"' "$CODE/eval.py" || problem "$CODE/eval.py has no eval.action_stats option"
eval_set=$(awk '/^eval:/{e=1; next} /^[^ #]/{e=0} e && /^  dataset_name:/{print $2; exit}' "$CODE/config/eval/env/$SLUG.yaml")

queued=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)
in_queue=$(squeue -u "$USER" -h 2>/dev/null | wc -l | tr -d ' ' || true)
echo "targets: ${TARGETS[*]}   seeds: ${SEEDS[*]}   iterations: $ITERS   code: $CODE   results: $ROOT"
jobs=(); n_skip=0; n_evals=0
for t in "${TARGETS[@]}"; do
  for s in "${SEEDS[@]}"; do
    run=$(run_name "$t" "$s")
    if [ ! -s "$R/$run/config.yaml" ] || [ ! -s "$R/$run/checkpoints/last.ckpt" ]; then
      problem "no finished run $R/$run"; continue
    fi
    train_set=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$R/$run/config.yaml")
    for f in "$eval_set" "$train_set"; do
      if [ -z "$f" ] || [ ! -s "$SRC/$f.h5" ]; then problem "$run: missing data file $SRC/$f.h5"; fi
    done
    labels=$(LIST_LABELS=1 bash "$HERE/eval_action_scaler.sbatch" "$run" "$SLUG" "$s")
    n_labels=$(wc -l <<< "$labels" | tr -d ' '); n_done=0
    for l in $labels; do
      if ls "$ROOT/$SLUG/$run"/job_*/"$l"/metrics.json >/dev/null 2>&1; then n_done=$((n_done + 1)); fi
    done
    if [ "$n_done" -eq "$n_labels" ]; then echo "SKIP  $run (all $n_labels evals done)"; n_skip=$((n_skip + 1)); continue; fi
    if grep -qx "scaler-$run" <<< "$queued"; then echo "SKIP  $run (already in the queue)"; n_skip=$((n_skip + 1)); continue; fi
    n_todo=$((n_labels - n_done)); mins=$((10 * n_todo + 20)); [ "$mins" -ge 60 ] || mins=60
    jobs+=("$run $s ${WALL:-$(printf '%02d:%02d:00' $((mins / 60)) $((mins % 60)))} $n_todo")
    n_evals=$((n_evals + n_todo))
  done
done

if [ "$SUBMIT" = 1 ] && [ $((in_queue + ${#jobs[@]})) -gt 100 ]; then
  echo "ERROR: ${#jobs[@]} new jobs + $in_queue in the queue exceed the limit of 100 submitted jobs" >&2; exit 1
fi
SNAP=$CODE
if [ "$SUBMIT" = 1 ] && [ ${#jobs[@]} -gt 0 ]; then
  # freeze the code: the jobs read the copy, so a later pull does not change them
  STAMP=$(date +%Y%m%d-%H%M%S)
  mkdir -p "$ROOT/code/$STAMP" "$L"
  cp -r "$CODE" "$ROOT/code/$STAMP/planning"
  find "$ROOT/code/$STAMP/planning" -name __pycache__ -type d -prune -exec rm -rf {} +
  if commit=$(git -C "$CODE" rev-parse HEAD 2>/dev/null); then
    echo "$commit" > "$ROOT/code/$STAMP/BASE_COMMIT"
    git -C "$CODE" diff HEAD -- . > "$ROOT/code/$STAMP/PATCH_vs_BASE.diff"
  elif [ -s "$CODE/../BASE_COMMIT" ]; then   # a git-archive copy (README): its commit is noted next to it
    cp "$CODE/../BASE_COMMIT" "$ROOT/code/$STAMP/BASE_COMMIT"
  fi
  SNAP=$ROOT/code/$STAMP/planning
  echo "code frozen in $SNAP (commit $(cat "$ROOT/code/$STAMP/BASE_COMMIT" 2>/dev/null || echo unknown))"
fi
for job in ${jobs[@]+"${jobs[@]}"}; do
  read -r run s wall_time n_todo <<< "$job"
  # ITERS reaches the job through ALL (exported above): a value with commas cannot be listed in --export
  exports="ALL,CODE_DIR=$SNAP,SCALER_DIR=$SNAP/experiments/action_scaler,SCALER_ROOT=$ROOT,SMWM_RUNS=$R,SMWM_DATA=$SRC,EVAL_PY=$EVAL_PY"
  cmd=(sbatch --time="$wall_time" -J "scaler-$run" --output="$L/scaler-$run-%j.out"
       --export="$exports" "$SNAP/experiments/action_scaler/eval_action_scaler.sbatch" "$run" "$SLUG" "$s")
  if [ "$SUBMIT" = 1 ]; then printf '%-58s ' "$run"; "${cmd[@]}"
  else printf '%-58s %2d evals, limit %s\n' "$run" "$n_todo" "$wall_time"; fi
done
echo "jobs: ${#jobs[@]} ($n_evals evals), skipped: $n_skip   (jobs of this account in the queue now: $in_queue)"
[ "$SUBMIT" = 1 ] || echo "dry run: nothing was submitted (SUBMIT=1 to submit)"
