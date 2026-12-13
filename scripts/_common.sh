# Sourced by every scripts/<who>/*.sh. Moves to the repo root and sets up a quiet, offline run.
#   train DIR SCRIPT ARGS...  run SCRIPT (train.py, train_topdrop.py, ...) unless DIR/validation_metrics.json exists;
#                             best model -> DIR; checkpoints -> outputs/ckpt/..., deleted after a successful run.
#   exp LAYERS LOSS           experiments/experiment.py for each seed in $SEEDS (it skips finished runs itself).
#   sfx SEED                  "" for seed 42, "_seed<N>" otherwise (A's run-folder naming).
cd "$(dirname "$0")/../.." || exit 1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
PY=${PY:-.venv/Scripts/python}
train() {
  dir=$1; shift
  [ -f "$dir/validation_metrics.json" ] && { echo "skip $dir"; return; }
  ckpt="outputs/ckpt/${dir#*/}"
  $PY "$@" --no-wandb --model-dir "$dir" --output-dir "$ckpt" && { rm -rf "$ckpt"; echo "done $dir"; } || echo "FAILED $dir"
}
exp() {
  mkdir -p experiments/logs
  for S in ${SEEDS:-42 43 44 45 46}; do
    $PY experiments/experiment.py --layers "$1" --loss "$2" --seed "$S" > "experiments/logs/l$1_$2_s$S.log" 2>&1 \
      && echo "done l$1 $2 s$S" || echo "FAILED l$1 $2 s$S"
  done
}
sfx() { [ "$1" = 42 ] || echo "_seed$1"; }
