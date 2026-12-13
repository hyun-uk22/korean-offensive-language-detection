#!/bin/sh
# B: fine-tune klue/roberta-base with CKA-selected encoder layers removed (original 1-based numbering).
# Replaces the 8 Colab notebooks on the cka branch, same settings: pretrained weights, max 30 / min 10 epochs,
# early stopping patience 5 on validation Macro F1, lr 2e-5, batch 32, full train-set eval each epoch, no AEDA,
# seeds 42-44. (The 9L 4-6-7 notebook also scored the test split after training; that does not change training.)
. "$(dirname "$0")/../_common.sh"
for LAYERS in "4 6 7" "4 7 8" "7 8 11" "3 4 5 6 7 8" "4 5 6 7 8 9" "5 6 7 8 9 11" \
              "2 3 4 5 6 7 8 9 11" "2 4 5 6 7 8 9 10 11"; do
  for S in 42 43 44; do
    train runs/cka_layer_remove/remove_$(echo $LAYERS | tr ' ' _)_seed$S train_topdrop.py --drop-layers $LAYERS \
      --epochs 30 --min-epochs 10 --early-stopping-patience 5 --train-eval --no-aeda --seed $S
  done
done
