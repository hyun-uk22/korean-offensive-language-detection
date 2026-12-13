#!/bin/sh
# Copies the shared files into both extension folders and the transformers.js runtime into onnx/lib.
# Usage (repo root): sh extension/build.sh [path/to/node_modules]
#   node_modules: a folder where `npm install @huggingface/transformers` was run (needed once for onnx/lib).
set -e
cd "$(dirname "$0")"
for d in server onnx; do [ -d "$d" ] && cp common/* "$d"/; done  # server/ is optional
NM="${1:-}"
if [ -n "$NM" ]; then
  mkdir -p onnx/lib
  cp "$NM/@huggingface/transformers/dist/transformers.min.js" onnx/lib/
  cp "$NM/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.mjs" "$NM/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm" onnx/lib/
fi
[ -f onnx/lib/transformers.min.js ] || echo "note: onnx/lib missing, pass node_modules path"
[ -f onnx/models/hate/onnx/model_quantized.onnx ] || echo "note: onnx model missing, run extension/export_onnx.py"
echo built
