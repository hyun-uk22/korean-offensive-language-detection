#!/bin/sh
# A, experiment 4-1: KHS 3-class; 4-2: K-HATERS 3-class and 4-class (2-class = exp3). 12 vs 1 layer.
# Settings as recorded in each run's training_metadata.json: max 50 epochs, early stopping (min 10, patience 5) on validation
# Macro F1, lr 2e-5, batch 32, seeds 42-44.
# NOTE: data/khaters/threeclass has no generator in the repo; its metadata maps normal->none, offensive, L1/L2_hate->hate.
. "$(dirname "$0")/../_common.sh"
$PY -m preprocessing.data_preprocessing_3class
$PY -m preprocessing.data_preprocessing_khaters
for S in 42 43 44; do
  E=; [ $S = 42 ] && E=_es  # seed 42 folders carry an _es suffix
  for L in 12 1; do train runs/multiseed/khs_3class_L${L}_seed$S$E train_3class.py --drop-count $((12 - L)) --epochs 50 --seed $S; done
  train runs/khaters_3class$(sfx $S) train_3class.py --data-dir data/khaters/threeclass --drop-count 0 --epochs 50 --seed $S
  train runs/khaters_3class_topdrop_11$(sfx $S) train_3class.py --data-dir data/khaters/threeclass --drop-count 11 --epochs 50 --seed $S
  train runs/khaters_4class$(sfx $S) train_4class.py --drop-count 0 --epochs 50 --seed $S
  train runs/khaters_4class_topdrop_11$(sfx $S) train_4class.py --drop-count 11 --epochs 50 --seed $S
done
