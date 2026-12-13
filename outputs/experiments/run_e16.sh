#!/bin/sh
# E16 toxic: hate+offensive vs none, binary CE on all rows (1, 12 layers); seeds 42-46, 30 epochs. Resumable.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
for L in 1 12; do
  for S in 42 43 44 45 46; do
    .venv/Scripts/python outputs/experiments/experiment.py --layers $L --loss toxic --seed $S \
      > outputs/experiments/logs/l${L}_toxic_s$S.log 2>&1 && echo "done l$L toxic s$S" || echo "FAILED l$L toxic s$S"
  done
done
echo ALL_FINISHED
