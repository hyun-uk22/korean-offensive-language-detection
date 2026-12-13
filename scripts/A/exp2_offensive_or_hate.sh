#!/bin/sh
# A, experiment 2: offensive merged into hate (True), binary, 12 vs 1 layer.
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
. "$(dirname "$0")/../_common.sh"
$PY -m preprocessing.prepare_khs_label_experiments
for S in 42 43 44; do for L in 12 1; do
  train runs/khs_label_experiments/offensive_or_hate_L${L}_seed$S train_topdrop.py --data-dir presentation/khs_label_experiments/data/offensive_or_hate \
    --drop-count $((12 - L)) --epochs 50 --seed $S
done; done
