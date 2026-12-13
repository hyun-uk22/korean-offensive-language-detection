#!/bin/sh
# A, experiment 5: drop pretrained weights (random / embeddings-only / encoder-only), 12 vs 1 layer.
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
. "$(dirname "$0")/../_common.sh"
for M in random embeddings-only encoder-only; do for L in 12 1; do for S in 42 43 44; do
  D=runs/multiseed/khs_init_${M}_L${L}_seed$S
  [ $S = 42 ] && D=runs/khs_$(echo $M | tr - _)_$L  # seed 42 ran first, in its own folder
  train $D train_topdrop.py --init-mode $M --drop-count $((12 - L)) --epochs 50 --seed $S
done; done; done
