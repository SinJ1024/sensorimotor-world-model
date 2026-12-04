#!/bin/bash
# OGBench Scene on DelftBlue: train one run (config from make_configs.py: the paper's Cube
# config with the dataset swapped), then the paper's planning evals with the warm-start eval code
# (the copy of ~/smwm-jobs/warmstart/eval.py that every paper eval ran with, started through
# run_eval.py, which registers the Scene env of the end-effector rule): 100 held-out tasks, goal
# 25 steps ahead, budget 50, task seed 46025, CEM seed 56025 + training seed (Scene's values of the
# per-task pattern 42025 / 52025 ... 48025 / 58025; run_baseline.sh uses the same). Success rule:
# config/eval/env/ogbscene.yaml (cube, both buttons, drawer and window as in the goal row and the
# end effector within 4 cm of the goal row's).
#   every run:              plain CEM                                 cem<n>
#   runs with a policy head: the head alone                           policy
#                            its proposal as the initial CEM mean     mean<n>
#   <iters> = 30,10,5,20,3,2,1 covers the seven budgets of the paper's warm-start figure, the three
#   reported ones first.
# Results: /scratch/$USER/smwm-warmstart-eval/ogbscene/<run>/job_<id>/<label>/metrics.json
#
# Usage: sbatch [opts] train_eval_scene.sbatch <run_name> <seed> <train|resume|evalonly> [<config_dir> [<code_dir> [<iters>]]]
#   train:    train from scratch; refuses to train over an existing run directory
#   resume:   continue a run whose training hit the time limit (last.ckpt, no final_embeddings.pt)
#   evalonly: evaluate a run that finished training
#   <config_dir>: default /scratch/$USER/scene/configs
#   <code_dir>:   the planning/ directory that holds scene_env.py, config/eval/env/ogbscene.yaml
#                 and experiments/scene/run_eval.py (default: the checkout's planning/)
#   <iters>:      CEM iteration counts to evaluate, comma-separated, in this order (default 30,10,5)
# Code that the job runs (set with --export=ALL,NAME=dir to pin a snapshot, so that a later pull of
# the checkout cannot change a queued or running job):
#   PLANNING_DIR   training code: train.py, jepa.py, module.py, utils.py (default: the checkout's planning/)
#   WARMSTART_DIR  eval code: eval.py, policy_cem.py, jepa.py, module.py, utils.py, config/
#                  (default: $HOME/smwm-jobs/warmstart, whose jepa / module / utils / config are links to the checkout)
# Smoke test of the whole chain (10 epochs of 20 training batches, 10 tasks, 3 CEM iterations; run and
# results under /scratch/$USER/scene/smoke-*, nothing in smwm-runs):
#   SMOKE=1 sbatch --time=02:00:00 --export=ALL,SMOKE=1 train_eval_scene.sbatch <run_name> <seed> train ...
# SMOKE_BATCH=<n> (smoke runs only) trains with a smaller batch, for a GPU slice with little memory
# (gpu-a100-small: 9.5 GiB per slice, at most 2 CPUs and 8000 MB per CPU).
# Copied from experiments/puzzle/train_eval_puzzle.sbatch; the two differ in the task constants,
# the data files, the env module of the eval launcher and the time limit only.
#SBATCH --job-name=smwm-scene
#SBATCH --partition=gpu-a100
#SBATCH --account=education-eemcs-msc-dsait
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8000M
set -euo pipefail
RUN=$1; SEED=$2; MODE=$3; C=${4:-/scratch/$USER/scene/configs}; CODE=${5:-$HOME/sensorimotor-world-model/planning}
ITERS=${6:-30,10,5}
SMOKE=${SMOKE:-0}
W=${WARMSTART_DIR:-$HOME/smwm-jobs/warmstart}; SRC=/scratch/$USER/smwm-data
PLANNING=${PLANNING_DIR:-$HOME/sensorimotor-world-model/planning}
ENV_SLUG=ogbscene; TASK_SEED=46025; POLICY_SEED=$((56025 + SEED))
if [ "$SMOKE" = 1 ]; then
  R=/scratch/$USER/scene/smoke-runs; EVAL_ROOT=/scratch/$USER/scene/smoke-evals; NUM_EVAL=10
  # eval.py only accepts a run with trainer.max_epochs=10 and an epoch-9 checkpoint, so the smoke run
  # keeps the 10 epochs and shortens each one (10 x 20 batches).
  TRAIN_OVR=(trainer.max_epochs=10 +trainer.limit_train_batches=20 trainer.val_check_interval=20 trainer.limit_val_batches=2)
  if [ -n "${SMOKE_BATCH:-}" ]; then TRAIN_OVR+=(loader.batch_size="$SMOKE_BATCH"); fi
else
  R=/scratch/$USER/smwm-runs; EVAL_ROOT=/scratch/$USER/smwm-warmstart-eval; NUM_EVAL=100
  TRAIN_OVR=()
fi
case "$MODE" in train|resume|evalonly) ;; *) echo "mode must be train, resume or evalonly, got '$MODE'" >&2; exit 2 ;; esac
[[ "$ITERS" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "iters must look like 30,10,5, got '$ITERS'" >&2; exit 2; }
[ -s "$PLANNING/train.py" ] || { echo "no $PLANNING/train.py" >&2; exit 2; }
for f in eval.py policy_cem.py jepa.py module.py utils.py config/eval/base.yaml; do
  [ -s "$W/$f" ] || { echo "no $W/$f" >&2; exit 2; }
done
for f in config/eval/env/$ENV_SLUG.yaml scene_env.py experiments/scene/run_eval.py; do
  [ -s "$CODE/$f" ] || { echo "no $CODE/$f" >&2; exit 2; }
done
for f in scene_single_expert_train.h5 scene_single_expert_eval.h5; do
  [ -s "$SRC/$f" ] || { echo "missing $SRC/$f: run prepare_data.sbatch first" >&2; exit 2; }
done
echo "=== $RUN (seed $SEED, $MODE, smoke $SMOKE) on $(hostname), job ${SLURM_JOB_ID:-local}, $(date '+%F %T')"
echo "=== code: train $PLANNING | eval $W | env config $CODE | CEM iterations $ITERS"

if [ "$MODE" = train ] || [ "$MODE" = resume ]; then
  CFG=$C/$RUN.yaml
  [ -s "$CFG" ] || { echo "no config $CFG: run make_configs.py first" >&2; exit 2; }
  EXTRA=()
  if [ "$MODE" = train ]; then
    if [ -e "$R/$RUN" ]; then echo "run dir $R/$RUN already exists; refusing to train over it" >&2; exit 3; fi
  else
    [ -s "$R/$RUN/checkpoints/last.ckpt" ] || { echo "resume: no $R/$RUN/checkpoints/last.ckpt" >&2; exit 3; }
    [ -e "$R/$RUN/final_embeddings.pt" ] && { echo "resume: $RUN already finished training" >&2; exit 3; }
    EXTRA=(training.resume=true)
  fi
  module load 2025; module load cuda
  export PATH=/scratch/$USER/envs/smwm-eval-py312-torch251-cu121/bin:$PATH
  # stage the training h5 to node-local disk if it fits (as the other train jobs do)
  F=$(awk '/^data:/{d=1} d && /^    name:/{print $2; exit}' "$CFG").h5
  STAGE="${TMPDIR:-/tmp}/$USER/smwm-data-${SLURM_JOB_ID:-$$}"; mkdir -p "$STAGE"
  NEED=$(( $(stat -c %s "$SRC/$F") / 1073741824 + 2 ))
  AVAIL=$(df -BG --output=avail "$STAGE" | tail -1 | tr -dc 0-9)
  echo "node-local disk ${AVAIL}G, need ${NEED}G for $F"
  if [ "$AVAIL" -gt "$NEED" ]; then
    ln -s "$SRC"/* "$STAGE"/ 2>/dev/null || true; rm -f "$STAGE/$F"
    echo "staging $F"; time cp "$SRC/$F" "$STAGE/"
    trap 'rm -rf "$STAGE"' EXIT
    export EXTERNAL_DATA_ROOT="$STAGE"
  else
    echo "not enough local disk; reading from $SRC"; export EXTERNAL_DATA_ROOT="$SRC"
  fi
  mkdir -p "$R"
  export REPO_ROOT="$PLANNING" GENERATED_DATA_ROOT=/scratch/$USER/smwm-generated RUNS_ROOT="$R" WANDB_MODE=offline
  export WANDB__SERVICE_WAIT=300
  echo "=== $MODE $(date '+%F %T')"
  cd "$PLANNING"
  srun python -u train.py --config-path "$C" --config-name "$RUN" num_workers="${SLURM_CPUS_PER_TASK:-12}" \
      ${EXTRA[@]+"${EXTRA[@]}"} ${TRAIN_OVR[@]+"${TRAIN_OVR[@]}"}
  [ -s "$R/$RUN/checkpoints/last.ckpt" ] || { echo "training produced no checkpoint" >&2; exit 4; }
fi
# train.py writes final_embeddings.pt only after the last epoch: never evaluate a partial run
[ -s "$R/$RUN/final_embeddings.pt" ] || { echo "training of $RUN did not finish (no final_embeddings.pt)" >&2; exit 5; }

if [ "$SMOKE" = 1 ]; then iters=(3); else IFS=, read -r -a iters <<< "$ITERS"; fi
labels=()
for n in "${iters[@]}"; do labels+=("cem$n:solver.n_steps=$n"); done
if grep -q "_policy_" <<< "$RUN"; then
  labels+=("policy:warmstart.mode=policy")
  for n in "${iters[@]}"; do labels+=("mean$n:solver.n_steps=$n warmstart.mode=mean"); done
fi

PYTHON=$HOME/conda-envs/biased-dreams-dreamer/bin/python
module load 2025; module load cuda
export REPO_ROOT="$W" EXTERNAL_DATA_ROOT="$SRC" STABLEWM_HOME="$SRC" MUJOCO_GL=egl WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
OUT=$EVAL_ROOT/$ENV_SLUG/$RUN/job_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
echo "=== evaluate $RUN ($ENV_SLUG, task seed $TASK_SEED, CEM seed $POLICY_SEED, $NUM_EVAL tasks): ${#labels[@]} evals $(date '+%F %T')"
for spec in "${labels[@]}"; do
  LABEL=${spec%%:*}; OVR=${spec#*:}
  mkdir -p "$OUT/$LABEL"; CONFIG=$OUT/$LABEL/eval.yaml
  # the env config is looked up in <code_dir> first, so the job also works before the checkout has it
  cat > "$CONFIG" <<YAML
defaults:
  - /eval/base
  - /eval/env/$ENV_SLUG
  - _self_
hydra:
  searchpath: ["file://$CODE/config", "file://\${oc.env:REPO_ROOT}/config"]
seed: $POLICY_SEED
runs:
  - name: $LABEL
    run_dir: $R/$RUN
eval:
  num_eval: $NUM_EVAL
  goal_offset_steps: 25
  eval_budget: 50
  task_seed: $TASK_SEED
  save_video: false
YAML
  echo "=== $LABEL ($OVR) $(date +%T)"
  T0=$(date +%s)
  RUNS_ROOT="$OUT" "$PYTHON" -u "$CODE/experiments/scene/run_eval.py" "$W/eval.py" --config "$CONFIG" $OVR > "$OUT/$LABEL/eval.log" 2>&1 || true
  grep -vE "Warn|warn" "$OUT/$LABEL/eval.log" | grep -E "success_rate|warm-start|Error|Traceback|rror:|valid starting" || true
  awk -v L="$LABEL" -v W=$(( $(date +%s) - T0 )) '/CEM solve time/{c+=$4;nc++} /policy propose time/{p+=$4;np++}
    END{c=nc?c/nc:0; p=np?p/np:0; printf "[%s] plan_time_per_call: %.3f s (cem %.3f s x%d, propose %.3f s x%d); wall %d s\n", L, c+p, c, nc, p, np, W}' \
      "$OUT/$LABEL/eval.log" | tee "$OUT/$LABEL/timing.txt"
done
missing=0
for spec in "${labels[@]}"; do
  [ -s "$OUT/${spec%%:*}/metrics.json" ] || { echo "no result for ${spec%%:*} (see $OUT/${spec%%:*}/eval.log)" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 6
echo "=== done $(date '+%F %T'); results under $OUT"
