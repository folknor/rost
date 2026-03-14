# Røst v2 — Voice Home Assistant (Rust)

Always-on wake word → Norwegian dialect STT → Claude Code → TTS → speaker.
Single Rust binary. CPU-only (5900X, 32GB RAM). No Python. No CUDA.

## Architecture

```
cpal mic → [crossbeam bounded(64)] → Wake Word (ONNX/ort)
                                          │ wake word detected
                                          ▼
                                     VAD + Capture
                                          │ silence detected
                                          ▼
                                     nb-whisper STT (whisper-rs + openblas)
                                          │
                                          ▼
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
cargo build             # debug build
cargo run               # run (lists audio devices for now)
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

## Key Concepts

- **Sessions are per-folder**: `claude -p --resume <id>` only works from the same cwd
- **Pipeline stages** connected by bounded crossbeam channels — never block the audio thread
- **`AtomicU64` interrupt counter** for cancellation — all stages check expected value
- **nb-whisper** normalizes Norwegian dialects to written standard (Bokmål)
- **Models**: nb-whisper GGML on HuggingFace, openWakeWord ONNX, Silero VAD ONNX

## Style

- Rust 2024 edition
- `anyhow` for errors, `tracing` for logging
- Keep modules small and focused — no monolithic files
- Prefer `try_send` / lock-free over `Arc<Mutex<>>` in audio paths
