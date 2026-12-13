#!/bin/sh
# A, early single-seed exploration (middle report), seed 42, 50 epochs unless named.
# These runs predate early stopping and used since-deleted train_drop_layer*.py scripts, so they are replayed with
# --no-early-stopping and train_topdrop.py --drop-layers: same settings, not bit-identical code.
. "$(dirname "$0")/../_common.sh"
N="--no-early-stopping --seed 42"
train runs/base train.py --epochs 50 $N
train runs/base_augmentation train.py --epochs 50 --aeda $N
train runs/batch_16 train.py --epochs 50 --batch-size 16 $N
train runs/batch_64 train.py --epochs 50 --batch-size 64 $N
train runs/epochs_25 train.py --epochs 25 $N
train runs/epochs_75 train.py --epochs 75 $N
train runs/lr2e-4 train.py --epochs 50 --learning-rate 2e-4 $N
train runs/lr2e-6 train.py --epochs 50 --learning-rate 2e-6 $N
train runs/base_drop_layer2 train_topdrop.py --drop-layers 2 --epochs 50 $N
train runs/base_drop_layer3_6 train_topdrop.py --drop-layers 3 6 --epochs 50 $N
train runs/base_drop_layer6 train_topdrop.py --drop-layers 6 --epochs 50 $N
for C in 1 2 3 4 5 6 7 8 9 10 11; do train models/topdrop_$(printf %02d $C) train_topdrop.py --drop-count $C --epochs 50 $N; done
for C in 0 11; do train models/threeclass_topdrop_$(printf %02d $C) train_3class.py --drop-count $C --epochs 50 $N; done
