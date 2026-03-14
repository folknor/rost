# Røst v2 — Voice Home Assistant (Rust)

Always-on wake word → Norwegian dialect STT → Claude Code → TTS → speaker.
Single Rust binary. CPU-only (5900X, 32GB RAM). No Python. No CUDA.

## Architecture

```
cpal mic → [crossbeam bounded(64)] → Wake Word (ONNX/ort)
                                          │ wake word detected
                                          ▼
                                     VAD + Capture
                                          │ silence / submit word / cancel word
                                          ▼
                                     nb-whisper STT (whisper-rs + openblas)
                                          │
                                          ▼
                                     Command matching
                                          │
                                     ┌────┴────┐
                                     ▼         ▼
rodio playback ← TTS (espeak-ng + ONNX) ← claude -p
```

See `SPEC.md` for full architecture, component details, and build plan.

## Project Layout

- **src/** — Rust source (the v2 project)
- **research/** — Analysis of 15 Rust voice/STT projects, `SUMMARY.md` has consolidated findings
- **v1/** — Old Python prototype (WebSocket server, phone UI, faster-whisper). Archived, not actively developed.
- **SPEC.md** — Full specification with components, state machine, config, dependencies, milestones

## Building

```bash
cargo build                              # debug build
cargo run                                # run the voice assistant
cargo run -- enroll --name submit        # enroll a custom word
cargo run -- detect --name submit        # test detection of enrolled word
```

Requires system packages: `libasound2-dev`, `libopenblas-dev`
BLAS include path is set in `.cargo/config.toml`.

## Key Dependencies

| Crate | Purpose |
|-------|---------|
| `cpal` 0.17 | Audio capture |
| `rodio` 0.22 | Audio playback |
| `rubato` 1.0 | Sinc resampling to 16kHz |
| `whisper-rs` 0.16 | whisper.cpp bindings (+ openblas) |
| `ort` 2.0.0-rc.12 | ONNX Runtime (wake word, VAD, TTS) |
| `espeak-rs` 0.1.9 | espeak-ng phonemization for TTS (compiled from source) |
| `crossbeam-channel` 0.5 | Bounded channels between pipeline stages |
| `clap` 4 | CLI subcommands (enroll, detect) |

## Key Concepts

- **Sessions are per-folder**: `claude -p --resume <id>` only works from the same cwd
- **Pipeline stages** connected by bounded crossbeam channels — never block the audio thread
- **`AtomicU64` interrupt counter** for cancellation — all stages check expected value
- **nb-whisper** normalizes Norwegian dialects to written standard (Bokmål)
- **Models**: nb-whisper GGML on HuggingFace, openWakeWord ONNX, Silero VAD ONNX
- **Submit/cancel words** (optional): openWakeWord detectors that end listening early or discard speech
- **Custom word enrollment**: record samples → extract embeddings → DTW matching (no ML training)
- **`EmbeddingExtractor`** in `embedding.rs`: reusable mel+embedding pipeline (stages 1-2 of openWakeWord), shared by `WakeWordDetector` and enrollment/detection CLI
- **User-defined commands** support `{text}` substitution for dictation via `wtype`

## Style

- Rust 2024 edition
- `anyhow` for errors, `tracing` for logging
- Keep modules small and focused — no monolithic files
- Prefer `try_send` / lock-free over `Arc<Mutex<>>` in audio paths
