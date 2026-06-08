#!/usr/bin/env python3
"""
int4 weight-only quantization of the Nemotron encoder, preserving parakeet-rs's
file layout (single encoder.onnx + encoder.onnx.data). Runs on CPU / Apple Silicon.

Verified against onnxruntime 1.26 (MatMulNBitsQuantizer). Required deps:
    onnx onnxruntime sympy onnx_ir
(build_int4_bundle.sh installs these into a venv for you.)

Usage:
    python quantize_int4.py --in <bundle>/encoder.onnx --out-dir <tmp-out>
Then move <tmp-out>/encoder.onnx (+ .data) over the originals in the bundle.

The output ModelProto records its external-data location as "encoder.onnx.data",
so the two output files must keep those exact names when placed in the bundle.
"""

import argparse
import sys
from pathlib import Path


def log(msg: str) -> None:
    print(f"[quantize_int4] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, help="Path to fp32 encoder.onnx")
    ap.add_argument("--out-dir", required=True, help="Output directory for encoder.onnx + .data")
    ap.add_argument("--block-size", type=int, default=128)
    args = ap.parse_args()

    inp = Path(args.inp)
    out_dir = Path(args.out_dir)
    if not inp.is_file():
        log(f"ERROR: input not found: {inp}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model = out_dir / "encoder.onnx"
    out_data = "encoder.onnx.data"  # external-data filename recorded in the proto

    try:
        import onnx
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    except ImportError as e:
        log(f"ERROR: missing dependency: {e}")
        log("Install: pip install onnx onnxruntime sympy onnx_ir")
        return 1

    log(f"loading {inp} (external data loads alongside) ...")
    # Pass the path (str) so MatMulNBitsQuantizer resolves the external .data file.
    quant = MatMulNBitsQuantizer(
        model=str(inp),
        bits=4,
        block_size=args.block_size,
        is_symmetric=True,
    )
    log("quantizing MatMul weights to int4 (this is CPU-heavy; minutes + several GB RAM) ...")
    quant.process()

    log(f"saving {out_model} (+ {out_data}) ...")
    onnx.save_model(
        quant.model.model,
        str(out_model),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=out_data,
    )

    # Sanity: confirm both files exist.
    if not out_model.is_file() or not (out_dir / out_data).is_file():
        log("ERROR: expected output files were not produced")
        return 2
    size_mb = (out_model.stat().st_size + (out_dir / out_data).stat().st_size) / (1024 * 1024)
    log(f"done. int4 encoder ~{size_mb:.0f} MB at {out_model}")
    log("Move encoder.onnx + encoder.onnx.data over the fp32 originals in the bundle, "
        "keeping decoder_joint.onnx + tokenizer.model as-is.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
