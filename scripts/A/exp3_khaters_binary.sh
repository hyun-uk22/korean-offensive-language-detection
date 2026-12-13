#!/bin/sh
# A, experiment 3: K-HATERS binary, 12 layers (train.py) vs 1 layer (train_topdrop.py).
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
# NOTE: data/khaters/binary has no generator in the repo (only fourclass does); ask A how it was built.
. "$(dirname "$0")/../_common.sh"
for S in 42 43 44; do
  train runs/khaters_base$(sfx $S) train.py --data-dir data/khaters/binary --epochs 50 --seed $S
  train runs/khaters_topdrop_11$(sfx $S) train_topdrop.py --data-dir data/khaters/binary --drop-count 11 --epochs 50 --seed $S
done
