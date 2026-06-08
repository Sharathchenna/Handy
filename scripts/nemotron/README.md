# Adding NVIDIA Nemotron 3.5 Streaming ASR to Handy

Adds [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
(multilingual, 40 locales) to Handy as a replacement-grade default for Parakeet V3.

Handy decodes models through ONNX. For Nemotron it uses the
[**`parakeet-rs`**](https://github.com/altunenes/parakeet-rs) crate (MIT), which
implements the cache-aware FastConformer-RNNT decode loop on top of `ort` — the
**same `ort 2.0.0-rc.12`** transcribe-rs already resolves to, so they coexist with no
conflict (verified: `cargo check --features nemotron` builds clean).

This means the hard parts are **already done by existing projects**:

```
Phase 1: ASR engine        → parakeet-rs crate           ✅ exists (MIT, uses ort)
Phase 2: ONNX model files  → pre-exported on HF          ✅ exists (no GPU needed)
Phase 3: package + host    → tar.gz + sha256             ← you do this (any machine)
Phase 4: Handy wiring      → this repo, `--features nemotron`  ✅ DONE + compiles
```

Everything runs on Apple Silicon. The only original GPU-only step (the `.nemo` →
ONNX export) is moot because the ONNX is already published.

## Status of each phase

### Phase 1 — ASR engine ✅ (parakeet-rs)
`parakeet-rs` v0.3.6 ships a multilingual Nemotron 3.5 engine:
`Nemotron::from_pretrained(dir)`, `set_target_lang("es-ES")` / `"auto"`,
`transcribe_audio(&[f32]) -> String` (whole-buffer, resets streaming state per call).
Wired into `src-tauri` behind the `nemotron` cargo feature — nothing to build yourself.

### Phase 2 — ONNX model ✅ (pre-exported)
Pre-built in parakeet-rs's expected layout at
[`altunenes/parakeet-rs/nemotron-3.5-asr-streaming-0.6b-onnx`](https://huggingface.co/altunenes/parakeet-rs/tree/main/nemotron-3.5-asr-streaming-0.6b-onnx):
`encoder.onnx`, `encoder.onnx.data`, `decoder_joint.onnx`, `tokenizer.model`, `config.json`.

**One command (recommended), all on your Mac:**
```bash
./build_int4_bundle.sh           # download → int4-quantize → tar.gz + sha256
```
This sets up an isolated Python venv, downloads the bundle, int4-quantizes the encoder,
and packages it — no NVIDIA GPU, no NeMo. Add `--skip-quantize` to ship fp32 instead.

Or just the download step:
```bash
pip install -U "huggingface_hub[cli]"
./fetch_community_onnx.sh        # downloads the bundle (~2.6 GB) into ./nemotron-3.5-asr-streaming-0.6b-onnx
```

> ⚠️ **Size:** this bundle is **fp32, ~2.6 GB** (`encoder.onnx.data` is 2.45 GB) — much
> larger than Handy's other models. **int4-quantize it to ~700 MB** before shipping; see
> "Quantize to int4" below.
>
> ⚠️ **Why not the `onnx-community/...-onnx-int4` repo?** It *is* int4 and ~756 MB, but it
> uses a different topology — **separate** `decoder.onnx` + `joint.onnx`, `tokenizer.json`,
> and `genai_config.json` (exported for Microsoft's onnxruntime-genai). parakeet-rs
> hardcodes loading a single **fused** `decoder_joint.onnx` + `tokenizer.model`, so it
> cannot open that repo. There is no pre-built int4 *multilingual* bundle in parakeet-rs's
> layout yet — you produce it by quantizing the `altunenes` fp32 bundle (below). That
> parakeet-rs loads int4 at all is proven by its English-only int4 model
> ([`lokkju/...-en-0.6b-int4`](https://huggingface.co/lokkju/nemotron-speech-streaming-en-0.6b-int4), 662 MB).

### Phase 3 — Package + host ← your step
```bash
./package_model.sh ./nemotron-3.5-asr-streaming-0.6b-onnx
```
Writes `nemotron-3.5-asr-streaming-0.6b-onnx.tar.gz` (incl. the `encoder.onnx.data`
sidecar) and prints its `sha256` + size. Upload it, then fill in `url` / `sha256` /
`size_mb` in the Phase-4 `ModelInfo` entry (`model.rs`). `blob.handy.computer` is
upstream-controlled, so use your own bucket unless upstream adopts the model.

License: OpenMDW-1.1 (commercial OK) — hosting a converted copy is fine.

### Phase 4 — Handy wiring ✅ (done in this repo)
Behind the `nemotron` cargo feature (`src-tauri/Cargo.toml`: `nemotron = ["dep:parakeet-rs"]`),
so the default build is untouched. Changes:

- `Cargo.toml`: optional `parakeet-rs = "0.3.6"` dependency.
- `managers/model.rs`: `EngineType::Nemotron`; a `ModelInfo` entry (40 locales,
  `supports_language_selection: true`); Parakeet V3's `is_recommended` flips to `false`
  when the feature is on (it stays available — no stranded downloads).
- `managers/transcription.rs`: `LoadedEngine::Nemotron(parakeet_rs::Nemotron)`;
  `load_model` arm (`from_pretrained`); `transcribe` arm that maps Handy's language to a
  parakeet locale via `nemotron_lang_code()`, calls `set_target_lang` on the multilingual
  variant, and runs `transcribe_audio`, wrapping the `String` in a `TranscriptionResult`.

No frontend changes — the model-selector is data-driven; `bun run tauri dev`
regenerates `src/bindings.ts`.

Once you've hosted the bundle (Phase 3) and filled in `url`/`sha256`/`size_mb`:

```bash
cd src-tauri
cargo tauri dev --features nemotron
```

---

## Quantize to int4 (how it works)

`build_int4_bundle.sh` does this for you; this section explains the step. int4
weight-only quantization of the encoder (where the 2.45 GB of weights live;
`decoder_joint.onnx` is already ~100 MB) brings the bundle to ~700 MB–1 GB, in line with
`lokkju`'s English int4 model. It keeps parakeet-rs's layout — the output is still a
single `encoder.onnx` (+ `encoder.onnx.data`).

The quantization lives in [`quantize_int4.py`](./quantize_int4.py), using onnxruntime's
`MatMulNBitsQuantizer(bits=4)`. **Verified on Apple Silicon** (macOS arm64, Python 3.13,
onnxruntime 1.26): the script produced a valid int4 graph that onnxruntime loaded and ran
(MatMul → `MatMulNBits`).

Dependencies (the build script installs these into a venv automatically):
```
onnx  onnxruntime  sympy  onnx_ir   # sympy + onnx_ir are required by MatMulNBitsQuantizer
```

Run standalone:
```bash
python quantize_int4.py --in <bundle>/encoder.onnx --out-dir ./_int4_out
# then move _int4_out/encoder.onnx(+.data) over the originals, keep decoder_joint.onnx + tokenizer.model
./package_model.sh <bundle>
```

> **Validate before shipping:** confirm `parakeet-rs` loads the int4 graph and WER is
> acceptable. If int4 ever regresses, fall back to int8 dynamic quantization
> (`from onnxruntime.quantization import quantize_dynamic, QuantType`) — larger (~1 GB) but
> still far smaller than fp32.

> The `export_onnx.py` route (re-exporting from the raw `.nemo` on a CUDA box) is only for a
> custom export and is **not** required — the `altunenes` ONNX above is the starting point.

---

> **Process note:** Handy is under a feature freeze (`AGENTS.md`). A new model needs
> community support gathered in
> [Discussions](https://github.com/cjpais/Handy/discussions) before a PR is opened.
