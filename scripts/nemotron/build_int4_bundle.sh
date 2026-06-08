#!/usr/bin/env bash
#
# One command, Apple-Silicon friendly: download the multilingual Nemotron 3.5 ONNX
# bundle, int4-quantize the encoder (parakeet-rs layout), and package it into a
# tar.gz + sha256 ready to host for Handy.
#
#   download (~2.6 GB fp32) → int4-quantize encoder (~700 MB-1 GB) → tar.gz + sha256
#
# Everything runs locally on macOS (CPU). No NVIDIA GPU, no NeMo. Verified with
# Python 3.13 / onnxruntime 1.26 on arm64. The quantize step is CPU-heavy and needs
# several GB of free RAM + disk for the fp32 model.
#
# Usage:
#     ./build_int4_bundle.sh
#     ./build_int4_bundle.sh --skip-quantize     # ship fp32 (~2.6 GB) instead
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="altunenes/parakeet-rs"
SUBDIR="nemotron-3.5-asr-streaming-0.6b-onnx"
BUNDLE_DIR="${HERE}/${SUBDIR}"
VENV="${HERE}/.venv"
SKIP_QUANTIZE=0
[[ "${1:-}" == "--skip-quantize" ]] && SKIP_QUANTIZE=1

# --- 1. Python venv with all deps (isolated; doesn't touch system Python) --------
if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "[build] creating venv at ${VENV}"
  python3 -m venv "${VENV}"
fi
echo "[build] installing deps (onnx, onnxruntime, sympy, onnx_ir, huggingface_hub) ..."
"${VENV}/bin/pip" install --quiet --upgrade pip
"${VENV}/bin/pip" install --quiet onnx onnxruntime sympy onnx_ir "huggingface_hub[cli]"

HF="${VENV}/bin/hf"            # current HF CLI (huggingface-cli is removed in recent hub)
PY="${VENV}/bin/python"

# --- 2. Download the bundle in parakeet-rs's layout ------------------------------
echo "[build] downloading ${REPO}/${SUBDIR} (~2.6 GB) ..."
"${HF}" download "${REPO}" --include "${SUBDIR}/*" --local-dir "${HERE}/_dl"
mkdir -p "${BUNDLE_DIR}"
cp -f "${HERE}/_dl/${SUBDIR}/"* "${BUNDLE_DIR}/" 2>/dev/null || true
rm -rf "${HERE}/_dl"
# Handy supplies its own VAD; drop a bundled one if present.
rm -f "${BUNDLE_DIR}/silero_vad.onnx"

# --- 3. int4-quantize the encoder (preserving encoder.onnx + .data names) --------
if [[ "${SKIP_QUANTIZE}" -eq 0 ]]; then
  echo "[build] int4-quantizing encoder (CPU; minutes + several GB RAM) ..."
  TMPOUT="${HERE}/_int4_out"
  rm -rf "${TMPOUT}"
  "${PY}" "${HERE}/quantize_int4.py" --in "${BUNDLE_DIR}/encoder.onnx" --out-dir "${TMPOUT}"
  # Replace fp32 encoder with the int4 one (names parakeet-rs expects).
  mv -f "${TMPOUT}/encoder.onnx"      "${BUNDLE_DIR}/encoder.onnx"
  mv -f "${TMPOUT}/encoder.onnx.data" "${BUNDLE_DIR}/encoder.onnx.data"
  rm -rf "${TMPOUT}"
else
  echo "[build] --skip-quantize: keeping fp32 encoder (~2.6 GB bundle)"
fi

# --- 4. Package (tar.gz + sha256) ------------------------------------------------
echo "[build] packaging ..."
"${HERE}/package_model.sh" "${BUNDLE_DIR}"

echo
echo "[build] DONE. The tar.gz + sha256 above are ready to host. Then in model.rs set"
echo "        url / sha256 / size_mb, and run: cargo tauri dev --features nemotron"
