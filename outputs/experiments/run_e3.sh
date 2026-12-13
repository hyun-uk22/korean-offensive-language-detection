#!/bin/sh
# E3: 1-layer weighted, 1-layer oversample, 12-layer weighted; seeds 42-46, 30 epochs. Resumable.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
for C in "1 weighted" "1 oversample" "12 weighted"; do set -- $C; for S in 42 43 44 45 46; do
  .venv/Scripts/python outputs/experiments/experiment.py --layers $1 --loss $2 --seed $S \
    > outputs/experiments/logs/l$1_$2_s$S.log 2>&1 && echo "done l$1 $2 s$S" || echo "FAILED l$1 $2 s$S"
done; done
echo E3_FINISHED
