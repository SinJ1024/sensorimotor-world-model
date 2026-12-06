#!/bin/bash
# Policy actions in every CEM iteration, on DelftBlue: one evaluation-only job per run
# (eval_policy_every_iter.sbatch). Runs whose labels all have a result, and jobs already in the queue, are
# skipped. When submitting, the code is first frozen into $EVERY_ROOT/code/<timestamp>/planning (with the
# commit and the uncommitted changes), so later pulls do not change queued jobs.
# Usage: bash submit_policy_every_iter.sh            # dry run: checks and the job list, submits nothing
#        SUBMIT=1 bash submit_policy_every_iter.sh   # freeze the code and submit
# Settings (environment variables):
#   TARGETS="pusht reacher_mix cube"   datasets of the paper's head (+ goal); the warm-start falls from its peak
#                          to 30 iterations on all three (5 seeds)
#   SEEDS="0"              training seeds (also the CEM seed offsets of the evals)
#   ITERS=5,10,20,30  CEM_ITERS=10,30  VARIANTS="inj1 inj30 pull0p5"  REPEAT=30   the labels (see the job script)
#   WALL=hh:mm:ss          time limit per job (default: per eval 10 min, 12 on Cube, + 20 min, at least 1 h)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(cd "$HERE/../.." && pwd)
R=${SMWM_RUNS:-/scratch/$USER/smwm-runs}; SRC=${SMWM_DATA:-/scratch/$USER/smwm-data}
ROOT=${EVERY_ROOT:-/scratch/$USER/smwm-policy-every-iter}; L=${SMWM_LOGS:-$HOME/smwm-logs}
EVAL_PY=${EVAL_PY:-$HOME/conda-envs/biased-dreams-dreamer/bin/python}
read -r -a TARGETS <<< "${TARGETS:-pusht reacher_mix cube}"
read -r -a SEEDS <<< "${SEEDS:-0}"
ITERS=${ITERS:-5,10,20,30}; CEM_ITERS=${CEM_ITERS:-10,30}; VARIANTS=${VARIANTS:-inj1 inj30 pull0p5}
REPEAT=${REPEAT-30}
SUBMIT=${SUBMIT:-0}
export ITERS CEM_ITERS VARIANTS REPEAT

problem() {  # fatal when submitting, a warning in a dry run
  if [ "$SUBMIT" = 1 ]; then echo "ERROR: $*" >&2; exit 1; else echo "WARNING: $*"; fi
}
target() {  # $1 = dataset -> "<eval env> <minutes per eval>"
  case "$1" in
    pusht)       echo "pusht 10" ;;
    reacher_mix) echo "reacher 10" ;;   # Reacher-PD runs plan on the Reacher env (tasks from reacher_eval.h5)
    cube)        echo "ogbcube 12" ;;
    *) echo "unknown target '$1' (pusht reacher_mix cube)" >&2; exit 1 ;;
  esac
}
for t in "${TARGETS[@]}"; do target "$t" > /dev/null; done   # stops on an unknown target
for s in "${SEEDS[@]}"; do [[ "$s" =~ ^[0-4]$ ]] || { echo "seeds are 0-4, got '$s'" >&2; exit 1; }; done
[ -s "$HERE/eval_policy_every_iter.sbatch" ] && [ -s "$HERE/check_configs.py" ] || problem "job files missing in $HERE"
[ -x "$EVAL_PY" ] || problem "no eval Python $EVAL_PY"
for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml; do
  [ -s "$CODE/$f" ] || problem "no $CODE/$f"
done
grep -q 'cfg\["eval"\].get("diagnostics"' "$CODE/eval.py" || problem "$CODE/eval.py has no eval.diagnostics option"
grep -q 'policy_anchor' "$CODE/policy_cem.py" || problem "$CODE/policy_cem.py has no policy_samples / policy_anchor"

queued=$(squeue -u "$USER" -h -o %j 2>/dev/null || true)
in_queue=$(squeue -u "$USER" -h 2>/dev/null | wc -l | tr -d ' ' || true)
echo "targets: ${TARGETS[*]}   seeds: ${SEEDS[*]}   iterations: $ITERS (cem $CEM_ITERS, repeat ${REPEAT:-none})   variants: $VARIANTS"
echo "code: $CODE   results: $ROOT"
jobs=(); n_skip=0; n_evals=0; n_minutes=0
for t in "${TARGETS[@]}"; do
  read -r slug per_eval <<< "$(target "$t")"
  eval_set=$(awk '/^eval:/{e=1; next} /^[^ #]/{e=0} e && /^  dataset_name:/{print $2; exit}' "$CODE/config/eval/env/$slug.yaml")
  for s in "${SEEDS[@]}"; do
    run="${t}_policy_mlp_c2k1_noact_goalfinal_seed$s"
    if [ ! -s "$R/$run/config.yaml" ] || [ ! -s "$R/$run/checkpoints/last.ckpt" ]; then
      problem "no finished run $R/$run"; continue
    fi
    train_set=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$R/$run/config.yaml")
    for f in "$eval_set" "$train_set"; do
      if [ -z "$f" ] || [ ! -s "$SRC/$f.h5" ]; then problem "$run: missing data file $SRC/$f.h5"; fi
    done
    labels=$(EVERY_DIR="$HERE" CODE_DIR="$CODE" LIST_LABELS=1 bash "$HERE/eval_policy_every_iter.sbatch" "$run" "$slug" "$s")
    n_labels=$(wc -l <<< "$labels" | tr -d ' '); n_done=0
    for l in $labels; do
      if ls "$ROOT/$slug/$run"/job_*/"$l"/metrics.json >/dev/null 2>&1; then n_done=$((n_done + 1)); fi
    done
    if [ "$n_done" -eq "$n_labels" ]; then echo "SKIP  $run (all $n_labels evals done)"; n_skip=$((n_skip + 1)); continue; fi
    if grep -qx "everyiter-$run" <<< "$queued"; then echo "SKIP  $run (already in the queue)"; n_skip=$((n_skip + 1)); continue; fi
    n_todo=$((n_labels - n_done)); mins=$((per_eval * n_todo + 20)); [ "$mins" -ge 60 ] || mins=60
    jobs+=("$run $slug $s ${WALL:-$(printf '%02d:%02d:00' $((mins / 60)) $((mins % 60)))} $n_todo")
    n_evals=$((n_evals + n_todo)); n_minutes=$((n_minutes + mins))
  done
done

if [ "$SUBMIT" = 1 ] && [ $((in_queue + ${#jobs[@]})) -gt 100 ]; then
  echo "ERROR: ${#jobs[@]} new jobs + $in_queue in the queue exceed the limit of 100 submitted jobs" >&2; exit 1
fi
SNAP=$CODE
if [ "$SUBMIT" = 1 ] && [ ${#jobs[@]} -gt 0 ]; then
  # freeze the code: the jobs read the copy, so a later pull does not change them (cp without -p: new
  # modification times, which /scratch's clean-up goes by)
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
  read -r run slug s wall_time n_todo <<< "$job"
  # ITERS, CEM_ITERS, VARIANTS, REPEAT reach the job through ALL (exported above): values with commas or spaces cannot
  # be listed in --export
  exports="ALL,CODE_DIR=$SNAP,EVERY_DIR=$SNAP/experiments/policy_every_iter,EVERY_ROOT=$ROOT,SMWM_RUNS=$R,SMWM_DATA=$SRC,EVAL_PY=$EVAL_PY"
  cmd=(sbatch --time="$wall_time" -J "everyiter-$run" --output="$L/everyiter-$run-%j.out"
       --export="$exports" "$SNAP/experiments/policy_every_iter/eval_policy_every_iter.sbatch" "$run" "$slug" "$s")
  if [ "$SUBMIT" = 1 ]; then printf '%-50s ' "$run"; "${cmd[@]}"
  else printf '%-50s %2d evals, limit %s\n' "$run" "$n_todo" "$wall_time"; fi
done
echo "jobs: ${#jobs[@]} ($n_evals evals, at most $((n_minutes / 60)) h $((n_minutes % 60)) min of GPU time), skipped: $n_skip   (jobs of this account in the queue now: $in_queue)"
[ "$SUBMIT" = 1 ] || echo "dry run: nothing was submitted (SUBMIT=1 to submit)"
