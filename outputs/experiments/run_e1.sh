#!/bin/sh
# E1: depth {1,12} x CE x seeds 42-46, 30 epochs. Resumable: finished runs are skipped.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
mkdir -p outputs/experiments/logs
for L in 1 12; do for S in 42 43 44 45 46; do
  .venv/Scripts/python outputs/experiments/experiment.py --layers $L --loss ce --seed $S \
    > outputs/experiments/logs/l${L}_ce_s${S}.log 2>&1 && echo "done l$L s$S" || echo "FAILED l$L s$S"
done; done
echo E1_FINISHED
