# Encoder depth: training and inference timing

GPU: NVIDIA GeForce RTX 4070; dtype: float32; fixed sequence length: 128.

Inference uses the same validation inputs, batches 1 and 32, eval/inference_mode, 10 warmups and 30 measurements per case. Values are median wall time with CUDA synchronization. Model loading, tokenization and input transfer are excluded.

Training times come from separate historical runs: 50 epochs, train/eval batch 32, max length 128, seed 42, AEDA off. Total includes training, evaluation, checkpoint saves and best-model restore. Historical hardware load and disk/cache state were not controlled.

| Removed | Remaining | Total training (s) | Mean training/epoch (s) | Batch 1 inference (ms) | Batch 32 inference (ms/batch) | Validation Macro F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 12 | 1807.162 | 23.613 | 5.977 | 56.954 | 0.808613 |
| 1 | 11 | 1743.664 | 21.891 | 5.060 | 52.806 | 0.792825 |
| 2 | 10 | 1753.105 | 20.718 | 5.554 | 47.691 | 0.791440 |
| 3 | 9 | 1570.817 | 19.021 | 5.920 | 43.503 | 0.802942 |
| 4 | 8 | 1442.498 | 17.313 | 4.224 | 38.844 | 0.790496 |
| 5 | 7 | 1167.218 | 14.663 | 3.995 | 34.592 | 0.783033 |
| 6 | 6 | 1141.463 | 14.270 | 3.626 | 29.744 | 0.787100 |
| 7 | 5 | 842.755 | 10.197 | 3.291 | 24.948 | 0.783579 |

A single desktop GPU measurement session does not establish isolated hardware or production end-to-end latency. Raw timings and settings are in measurements.json. Existing model/checkpoint files were read only.
