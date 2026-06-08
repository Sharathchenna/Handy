#!/usr/bin/env python3
"""
Phase 2 (FALLBACK) — Convert nvidia/nemotron-3.5-asr-streaming-0.6b (.nemo) to an
int8 ONNX bundle consumable by `transcribe-rs`'s Nemotron engine.

>>> You probably do NOT need this. <<<
A pre-built int4 ONNX export already exists:
    onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4
Use scripts/nemotron/fetch_community_onnx.sh to download it (no GPU, runs on Mac).

This script is only for re-exporting from the raw `.nemo` checkpoint at a different
quantization. It requires a CUDA/Linux box (NeMo).

Requirements (run on a Linux box with an NVIDIA GPU):
    pip install "nemo_toolkit[asr]" onnx onnxruntime onnxruntime-tools huggingface_hub
    # CUDA + a recent cuDNN must be installed for NeMo.

Usage:
    huggingface-cli download nvidia/nemotron-3.5-asr-streaming-0.6b \
        nemotron-3.5-asr-streaming-0.6b.nemo --local-dir ./_nemo
    python export_onnx.py \
        --nemo ./_nemo/nemotron-3.5-asr-streaming-0.6b.nemo \
        --out  ./nemotron-3.5-asr-streaming-0.6b-int8

Output directory layout (what the Rust engine expects to find):
    <out>/
      encoder.onnx          # cache-aware FastConformer encoder (int8)
      decoder.onnx          # RNN-T prediction network         (int8)
      joiner.onnx           # RNN-T joint network               (int8)
      tokenizer.model       # SentencePiece vocab / BPE model
      preprocessor.json     # mel-feature params (sample_rate, n_mels, window, ...)
      streaming.json        # cache-aware streaming config (chunk + cache sizes)
      vocab.txt             # plain token list (debugging / fallback)

IMPORTANT — this is the de-risking step. Cache-aware streaming RNN-T export from
NeMo is finicky and the prompt-conditioning path may not trace to a static graph
cleanly. Validate the exported graph against NeMo's own inference (see
--validate-audio) BEFORE writing/relying on the Rust engine (Phase 1).
"""

import argparse
import json
import os
import sys
from pathlib import Path


def log(msg: str) -> None:
    print(f"[export_onnx] {msg}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemo", required=True, help="Path to the .nemo checkpoint")
    ap.add_argument("--out", required=True, help="Output bundle directory")
    ap.add_argument(
        "--chunk-ms",
        type=int,
        default=480,
        help="Streaming chunk size in ms (model card supports 80-1120). 480ms is a good latency/accuracy default.",
    )
    ap.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip int8 dynamic quantization (export fp32 — larger, for WER comparison).",
    )
    ap.add_argument(
        "--validate-audio",
        default=None,
        help="Optional 16kHz mono WAV. If given, runs NeMo inference and prints the transcript so you can compare against the ONNX engine output.",
    )
    args = ap.parse_args()

    nemo_path = Path(args.nemo)
    out_dir = Path(args.out)
    if not nemo_path.is_file():
        log(f"ERROR: .nemo checkpoint not found: {nemo_path}")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        log("ERROR: NeMo not installed. Run: pip install 'nemo_toolkit[asr]'")
        return 1

    log(f"Restoring model from {nemo_path} (this loads ~2.4 GB) ...")
    model = nemo_asr.models.ASRModel.restore_from(str(nemo_path), map_location="cpu")
    model.eval()

    # --- Configure cache-aware streaming export ---------------------------------
    # FastConformer cache-aware models expose att_context_size / chunk config. The
    # exact API has shifted across NeMo releases; we set the streaming chunk via the
    # documented setup hook and fall back gracefully.
    log(f"Configuring cache-aware streaming: chunk={args.chunk_ms}ms")
    try:
        # Convert ms -> encoder frames (FastConformer subsampling factor is 8 @ 16kHz,
        # i.e. 80ms per frame). chunk_frames = chunk_ms / 80.
        chunk_frames = max(1, round(args.chunk_ms / 80))
        if hasattr(model, "encoder") and hasattr(model.encoder, "setup_streaming_params"):
            model.encoder.setup_streaming_params(chunk_size=chunk_frames)
        else:
            log("WARN: setup_streaming_params not found; exporting with model defaults. "
                "Verify the resulting graph is cache-aware (encoder must accept cache tensors).")
    except Exception as e:  # noqa: BLE001 - export is best-effort + validated downstream
        log(f"WARN: streaming setup raised {e!r}; continuing with defaults.")

    # --- Export ONNX ------------------------------------------------------------
    # RNN-T models export to 3 graphs (encoder / decoder / joint). NeMo's export()
    # writes them with derived suffixes when given a single path.
    encoder_path = out_dir / "encoder.onnx"
    log(f"Exporting ONNX graphs to {out_dir} ...")
    try:
        # onnx=True triggers the split encoder/decoder/joint export for RNN-T.
        model.export(str(encoder_path), onnx_opset_version=17)
    except Exception as e:  # noqa: BLE001
        log(f"ERROR: NeMo export failed: {e!r}")
        log("This is the known high-risk step (cache-aware streaming RNN-T export). "
            "Options: try a different opset, pin a NeMo version matching the checkpoint's "
            "runtime (v26.06), or export the offline graph first to confirm the checkpoint loads.")
        return 2

    # NeMo names the split graphs e.g. encoder-<name>.onnx / decoder_joint-<name>.onnx.
    # Normalize them to the fixed names the Rust engine looks for.
    _normalize_rnnt_filenames(out_dir)

    # --- Tokenizer + preprocessor + streaming sidecars --------------------------
    _dump_tokenizer(model, out_dir)
    _dump_preprocessor(model, out_dir)
    _dump_streaming_config(out_dir, args.chunk_ms)

    # --- int8 dynamic quantization ----------------------------------------------
    if not args.no_quantize:
        _quantize_dir(out_dir)
    else:
        log("Skipping quantization (--no-quantize).")

    # --- Optional NeMo reference transcript -------------------------------------
    if args.validate_audio:
        try:
            log(f"NeMo reference transcription of {args.validate_audio}:")
            hyp = model.transcribe([args.validate_audio])
            log(f"  -> {hyp}")
            log("Compare this against the transcribe-rs Nemotron engine output to "
                "confirm the exported graph + preprocessor match.")
        except Exception as e:  # noqa: BLE001
            log(f"WARN: reference transcription failed: {e!r}")

    log(f"DONE. Bundle written to {out_dir}")
    log("Next: scripts/nemotron/package_model.sh to tar.gz + sha256 the bundle (Phase 3).")
    return 0


def _normalize_rnnt_filenames(out_dir: Path) -> None:
    """NeMo emits split graphs with model-name suffixes; rename to fixed names."""
    onnx_files = list(out_dir.glob("*.onnx"))
    wanted = {"encoder": "encoder.onnx", "decoder": "decoder.onnx", "joint": "joiner.onnx"}
    for f in onnx_files:
        name = f.name.lower()
        for key, target in wanted.items():
            if key in name and f.name != target:
                dest = out_dir / target
                log(f"  rename {f.name} -> {target}")
                f.replace(dest)
                break


def _dump_tokenizer(model, out_dir: Path) -> None:
    log("Dumping tokenizer ...")
    try:
        tok = model.tokenizer
        # SentencePiece-backed tokenizers expose the underlying .model file.
        model_file = getattr(tok, "model_path", None) or getattr(getattr(tok, "tokenizer", None), "model_path", None)
        if model_file and Path(model_file).is_file():
            (out_dir / "tokenizer.model").write_bytes(Path(model_file).read_bytes())
        vocab = getattr(tok, "vocab", None)
        if vocab:
            (out_dir / "vocab.txt").write_text("\n".join(map(str, vocab)), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        log(f"WARN: tokenizer dump incomplete: {e!r} (Rust engine must be told the vocab another way)")


def _dump_preprocessor(model, out_dir: Path) -> None:
    """Persist mel-feature params so the Rust side reproduces NeMo's frontend exactly.
    A mismatch here is the most common cause of garbage transcripts."""
    log("Dumping preprocessor config ...")
    cfg = {}
    try:
        pre = model.cfg.preprocessor
        for k in ("sample_rate", "n_mels", "n_fft", "window_size", "window_stride",
                  "features", "normalize", "window", "dither", "pad_to", "log"):
            if k in pre:
                cfg[k] = pre[k]
    except Exception as e:  # noqa: BLE001
        log(f"WARN: could not read preprocessor cfg: {e!r}")
    # Sensible FastConformer defaults if the cfg was unreadable.
    cfg.setdefault("sample_rate", 16000)
    cfg.setdefault("n_mels", 80)
    cfg.setdefault("window", "hann")
    cfg.setdefault("window_size", 0.025)
    cfg.setdefault("window_stride", 0.01)
    (out_dir / "preprocessor.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _dump_streaming_config(out_dir: Path, chunk_ms: int) -> None:
    cfg = {
        "chunk_ms": chunk_ms,
        "frame_ms": 80,  # FastConformer subsampling: 80ms per encoder frame @ 16kHz
        "cache_aware": True,
        "note": "Rust engine maintains encoder cache tensors across chunks; see Phase 1 spec.",
    }
    (out_dir / "streaming.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _quantize_dir(out_dir: Path) -> None:
    log("int8 dynamic quantization ...")
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        log("ERROR: onnxruntime quantization tools missing. pip install onnxruntime onnxruntime-tools")
        return
    for onnx_file in ("encoder.onnx", "decoder.onnx", "joiner.onnx"):
        path = out_dir / onnx_file
        if not path.is_file():
            log(f"WARN: {onnx_file} not present, skipping quantization for it.")
            continue
        tmp = out_dir / (onnx_file + ".int8")
        quantize_dynamic(str(path), str(tmp), weight_type=QuantType.QInt8)
        tmp.replace(path)
        log(f"  quantized {onnx_file}")


if __name__ == "__main__":
    sys.exit(main())
