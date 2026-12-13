#!/bin/sh
# Original-code baseline: train.py (12 layers) / train_topdrop.py --drop-count 11 (1 layer), 50 epochs, as the original runs.
# Seed 42 already exists in outputs/ratio_study/{l1,l12}_natural (same command). This adds seeds 43-46.
# Skips finished runs; deletes intermediate checkpoints after each run (best model is kept in --model-dir).
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 WANDB_MODE=disabled HF_HUB_OFFLINE=1
PY=.venv/Scripts/python; O=outputs/baseline_original; N=korean-hate-speech/preprocessed
mkdir -p $O
for s in 43 44 45 46; do
  [ -f $O/l1_s$s/model.safetensors ] || { $PY train_topdrop.py --drop-count 11 --data-dir $N --epochs 50 --seed $s --no-wandb \
      --output-dir $O/ckpt/l1_s$s --model-dir $O/l1_s$s > $O/l1_s$s.log 2>&1 && rm -rf $O/ckpt/l1_s$s || echo "FAILED l1 s$s"; }
done
for s in 43 44 45 46; do
  [ -f $O/l12_s$s/model.safetensors ] || { $PY train.py --data-dir $N --epochs 50 --seed $s --no-wandb \
      --output-dir $O/ckpt/l12_s$s --model-dir $O/l12_s$s > $O/l12_s$s.log 2>&1 && rm -rf $O/ckpt/l12_s$s || echo "FAILED l12 s$s"; }
done
echo ALL_FINISHED
