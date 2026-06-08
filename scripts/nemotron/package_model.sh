#!/usr/bin/env bash
#
# Phase 3 — Package the int8 ONNX bundle produced by export_onnx.py into the
# tar.gz + sha256 format Handy's ModelManager downloads and verifies.
#
# Handy expects a `.tar.gz` whose contents extract into a single directory whose
# name matches the `filename` field of the ModelInfo entry in model.rs:
#     filename: "nemotron-3.5-asr-streaming-0.6b-int8"   (is_directory: true)
#
# Usage:
#     ./package_model.sh ./nemotron-3.5-asr-streaming-0.6b-int8
#
# Produces:
#     <dir>.tar.gz                      <- upload this; put its URL in model.rs
#     prints the sha256                 <- put this in the ModelInfo `sha256` field
#
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 <bundle-dir>" >&2
  echo "  <bundle-dir> must be named exactly as the ModelInfo.filename, e.g." >&2
  echo "  nemotron-3.5-asr-streaming-0.6b-int8" >&2
  exit 2
fi

BUNDLE_DIR="${1%/}"
DIR_NAME="$(basename "$BUNDLE_DIR")"
PARENT_DIR="$(dirname "$BUNDLE_DIR")"
TARBALL="${BUNDLE_DIR}.tar.gz"

if [[ ! -d "$BUNDLE_DIR" ]]; then
  echo "error: not a directory: $BUNDLE_DIR" >&2
  exit 1
fi

# Sanity-check the bundle has the files parakeet-rs expects (the layout published at
# altunenes/parakeet-rs/nemotron-3.5-asr-streaming-0.6b-onnx). encoder.onnx.data is
# the ONNX external-data sidecar — large (~2.4 GB fp32) and required next to its graph.
REQUIRED=(
  encoder.onnx encoder.onnx.data
  decoder_joint.onnx
  tokenizer.model
)
missing=0
for f in "${REQUIRED[@]}"; do
  if [[ ! -f "$BUNDLE_DIR/$f" ]]; then
    echo "warning: missing expected file: $f" >&2
    missing=1
  fi
done
[[ "$missing" -eq 1 ]] && echo "(continuing anyway; fix before shipping)" >&2

echo "[package] creating $TARBALL ..."
# Archive the directory itself (not just its contents) so extraction yields
# <filename>/... matching is_directory + filename in model.rs.
tar -czf "$TARBALL" -C "$PARENT_DIR" "$DIR_NAME"

# sha256 — Handy verifies this when sha256 is Some(...) in the ModelInfo.
if command -v sha256sum >/dev/null 2>&1; then
  SHA="$(sha256sum "$TARBALL" | awk '{print $1}')"
else
  SHA="$(shasum -a 256 "$TARBALL" | awk '{print $1}')"  # macOS
fi
SIZE_MB="$(( $(wc -c < "$TARBALL") / 1024 / 1024 ))"

cat <<EOF

[package] DONE
  tarball : $TARBALL
  size    : ${SIZE_MB} MB
  sha256  : $SHA

Next steps:
  1. Upload "$TARBALL" to your host (R2/S3/HF) and copy the public URL.
  2. In src-tauri/src/managers/model.rs, in the #[cfg(feature = "nemotron")]
     ModelInfo block, set:
         url:    Some("<your-public-url>".to_string()),
         sha256: Some("$SHA".to_string()),
         size_mb: ${SIZE_MB},
  3. Build/run Handy with:  cargo tauri dev --features nemotron
EOF
