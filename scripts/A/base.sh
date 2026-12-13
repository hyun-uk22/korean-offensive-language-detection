#!/bin/sh
# A, base result (1.md "기본 훈련 결과"): pretrained 12 vs 1 layer. Also the 12-layer point of depth_1to12.sh.
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
. "$(dirname "$0")/../_common.sh"
for S in 42 43 44; do for L in 12 1; do
  train runs/multiseed/khs_init_pretrained_L${L}_seed$S train_topdrop.py --init-mode pretrained --drop-count $((12 - L)) --epochs 50 --seed $S
done; done
