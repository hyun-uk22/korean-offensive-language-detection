#!/bin/sh
# E9 focal (1,12) -> E10 ce3 (1,12) -> E11 aeda (12) -> E12 undersample_none (1); seeds 42-46, 30 epochs. Resumable.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
for C in "1 focal" "12 focal" "1 ce3" "12 ce3" "12 aeda" "1 undersample_none"; do
  set -- $C
  for S in 42 43 44 45 46; do
    .venv/Scripts/python outputs/experiments/experiment.py --layers $1 --loss $2 --seed $S \
      > outputs/experiments/logs/l$1_$2_s$S.log 2>&1 && echo "done l$1 $2 s$S" || echo "FAILED l$1 $2 s$S"
  done
  echo "FINISHED l$1 $2"
done
echo ALL_FINISHED
