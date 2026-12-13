#!/bin/sh
# A, 2.md: depth 1-11 layers (top layers removed); 12 layers = base.sh.
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
. "$(dirname "$0")/../_common.sh"
for L in 1 2 3 4 5 6 7 8 9 10 11; do for S in 42 43 44; do
  train runs/khs_depth_multiseed/khs_depth_L${L}_seed$S train_topdrop.py --drop-count $((12 - L)) --epochs 50 --seed $S
done; done
