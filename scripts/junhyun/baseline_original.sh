#!/bin/sh
# Original-code baseline, seeds 43-46 (seed 42 = outputs/ratio_study/l{1,12}_natural, same command): 12 layers = train.py,
# 1 layer = train_topdrop.py --drop-count 11; 50 epochs with the repo's default early stopping. Scored by experiments/eval_baseline.py.
. "$(dirname "$0")/../_common.sh"
for S in 43 44 45 46; do
  train outputs/baseline_original/l1_s$S train_topdrop.py --drop-count 11 --epochs 50 --seed $S
  train outputs/baseline_original/l12_s$S train.py --epochs 50 --seed $S
done
