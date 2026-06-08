#!/usr/bin/env bash
#
# Phase 2 — Download the pre-built ONNX bundle for the multilingual Nemotron 3.5
# model in the layout the `parakeet-rs` engine expects. No GPU, no conversion;
# runs on any machine including Apple Silicon.
#
# Source: https://huggingface.co/altunenes/parakeet-rs/tree/main/nemotron-3.5-asr-streaming-0.6b-onnx
# Files:  encoder.onnx, encoder.onnx.data, decoder_joint.onnx, tokenizer.model, config.json
#
# NOTE: This is ~2.6 GB (fp32). The onnx-community int4 export is much smaller but
# uses a DIFFERENT layout (decoder.onnx + joint.onnx + tokenizer.json, built for
# onnxruntime-genai) that parakeet-rs cannot load. To shrink this bundle, int8-quantize
# it after download — see scripts/nemotron/README.md, "Quantize for production".
#
# Usage:
#     ./fetch_community_onnx.sh [out-dir]
# Default out-dir: ./nemotron-3.5-asr-streaming-0.6b-onnx  (matches ModelInfo.filename)
#
set -euo pipefail

REPO="altunenes/parakeet-rs"
SUBDIR="nemotron-3.5-asr-streaming-0.6b-onnx"
OUT_DIR="${1:-./nemotron-3.5-asr-streaming-0.6b-onnx}"

# Recent huggingface_hub ships `hf`; older ones shipped `huggingface-cli`.
if command -v hf >/dev/null 2>&1; then
  HF=hf
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF=huggingface-cli
else
  echo "error: neither 'hf' nor 'huggingface-cli' found. Install with:" >&2
  echo "  pip install -U 'huggingface_hub[cli]'" >&2
  exit 1
fi

echo "[fetch] downloading $REPO/$SUBDIR -> $OUT_DIR (~2.6 GB)"
# Pull only the multilingual subfolder, flattened into OUT_DIR.
"$HF" download "$REPO" \
  --include "$SUBDIR/*" \
  --local-dir ./_parakeet_rs_dl

mkdir -p "$OUT_DIR"
cp -f "./_parakeet_rs_dl/$SUBDIR/"* "$OUT_DIR/" 2>/dev/null || true
rm -rf ./_parakeet_rs_dl

echo "[fetch] done. Contents:"
ls -lh "$OUT_DIR"
echo
echo "Next:"
echo "  - (recommended) int8-quantize the encoder to shrink ~2.6 GB -> ~600 MB; see README."
echo "  - ./package_model.sh $OUT_DIR"
