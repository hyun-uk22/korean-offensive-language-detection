#!/bin/sh
# Remaining E10/E11/E12 runs, then E13 (pairwise boundaries) and E14 (news title). Resumable: finished runs are skipped.
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
for C in "12 ce3" "12 aeda" "1 undersample_none" \
         "1 pair_ho" "1 pair_hn" "1 pair_on" "12 pair_ho" "12 pair_hn" "12 pair_on" \
         "12 title"; do
  set -- $C
  for S in 42 43 44 45 46; do
    .venv/Scripts/python outputs/experiments/experiment.py --layers $1 --loss $2 --seed $S \
      > outputs/experiments/logs/l$1_$2_s$S.log 2>&1 && echo "$(date +%H:%M) done l$1 $2 s$S" || echo "$(date +%H:%M) FAILED l$1 $2 s$S"
  done
  echo "FINISHED l$1 $2"
done
echo ALL_FINISHED
