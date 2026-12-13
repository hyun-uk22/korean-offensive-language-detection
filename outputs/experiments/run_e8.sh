#!/bin/sh
# E8: 1-layer undersample (False dropped to 1:1); seeds 42-46, 30 epochs. Resumable.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
for S in 42 43 44 45 46; do
  .venv/Scripts/python outputs/experiments/experiment.py --layers 1 --loss undersample --seed $S \
    > outputs/experiments/logs/l1_undersample_s$S.log 2>&1 && echo "done s$S" || echo "FAILED s$S"
done
echo E8_FINISHED
