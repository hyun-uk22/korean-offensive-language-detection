#!/bin/sh
# B: fine-tune klue/roberta-base with CKA-selected encoder layers removed (1-based original numbering).
# Replaces the 8 Colab notebooks on the cka branch; settings match them: pretrained weights, max 30 / min 10 epochs,
# early stopping patience 5 on validation Macro F1, lr 2e-5, batch 32, full train-set eval each epoch, no AEDA,
# seeds 42-44. (The 9L 4-6-7 notebook also scored the test split after training; that does not change training.)
# Run from the repo root. Skips runs whose model dir already has validation_metrics.json.
set -u
PY=${PY:-.venv/Scripts/python}
for LAYERS in "4 6 7" "4 7 8" "7 8 11" "3 4 5 6 7 8" "4 5 6 7 8 9" "5 6 7 8 9 11" \
              "2 3 4 5 6 7 8 9 11" "2 4 5 6 7 8 9 10 11"; do
  for S in 42 43 44; do
    TAG=cka_remove_$(echo $LAYERS | tr ' ' _)_seed$S
    [ -f models/$TAG/validation_metrics.json ] && { echo "skip $TAG"; continue; }
    $PY train_topdrop.py --drop-layers $LAYERS --seed $S --epochs 30 --min-epochs 10 \
      --early-stopping --early-stopping-patience 5 --train-eval --no-aeda --no-wandb \
      --model-dir models/$TAG --output-dir outputs/$TAG && echo "done $TAG" || echo "FAILED $TAG"
  done
done
