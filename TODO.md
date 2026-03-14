# Røst v2 — TODO

## Blockers (resolve before building)

### nb-whisper GGML Models
Status: **URLs found, need to download**

Available on HuggingFace (NbAiLab, Apache 2.0):

| Model | File | Size | URL |
|-------|------|------|-----|
| nb-whisper-small (dev) | `ggml-model-q5_0.bin` | ~200MB | `https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model-q5_0.bin` |
| nb-whisper-small | `ggml-model.bin` | ~500MB | `https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model.bin` |
| nb-whisper-medium | `ggml-model-q5_0.bin` | ~500MB | `https://huggingface.co/NbAiLab/nb-whisper-medium/resolve/main/ggml-model-q5_0.bin` |
| nb-whisper-large | `ggml-model-q5_0.bin` | ~1.1GB | `https://huggingface.co/NbAiLab/nb-whisper-large/resolve/main/ggml-model-q5_0.bin` |
| nb-whisper-large | `ggml-model.bin` | ~3.1GB | `https://huggingface.co/NbAiLab/nb-whisper-large/resolve/main/ggml-model.bin` |

**distil-turbo-beta**: No GGML conversion exists. Only safetensors. Would need manual conversion via whisper.cpp's `convert-hf-to-ggml.py` (one-time Python step).

**Plan**: Start with `nb-whisper-small` q5_0 for fast dev iteration. Benchmark `medium` q5_0 later.

### openWakeWord ONNX Models
Status: **URLs found, need to download**

All from openWakeWord v0.5.1 release + community collection:

**Base models (required for ALL wake words):**

| Model | Size | URL |
|-------|------|-----|
| `melspectrogram.onnx` | 1.1MB | `https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx` |
| `embedding_model.onnx` | 1.3MB | `https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx` |

**Wake word classifiers (pick one or more):**

| Model | Size | URL |
|-------|------|-----|
| `hey_jarvis_v0.1.onnx` | 1.3MB | `https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx` |
| `alexa_v0.1.onnx` | 854KB | `https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/alexa_v0.1.onnx` |
| `hey_mycroft_v0.1.onnx` | 858KB | `https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_mycroft_v0.1.onnx` |

**Community collection** (100+ wake words, both .onnx and .tflite):
`https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en/`
Example: `en/jarvis/jarvis_v2.onnx` (208KB)

**Also available:** `silero_vad.onnx` (1.8MB) from the same release — could use for VAD instead of whisper-rs built-in.

**Pipeline:** audio → `melspectrogram.onnx` → mel features → `embedding_model.onnx` → 96-dim vectors → `<wake_word>.onnx` → confidence 0.0-1.0

### Rust Project Scaffold
Status: **Done**

- [x] `cargo init` with all deps
- [x] `cpal` 0.17, `rodio` 0.22, `rubato` 1.0, `whisper-rs` 0.15 + openblas, `ort` 2.0.0-rc.12
- [x] Compiles clean
- [x] `.cargo/config.toml` with BLAS include path
- [x] System deps: `libasound2-dev`, `libopenblas-dev`

## Milestone 1: Audio Pipeline + Wake Word
- [x] Download nb-whisper-small q5_0 model
- [x] Download openWakeWord ONNX models (melspectrogram + embedding + hey_jarvis)
- [x] cpal mic capture → bounded crossbeam channel → 16kHz mono PCM
- [x] Resample via rubato if device ≠ 16kHz
- [x] Load openWakeWord ONNX models via ort
- [x] Run wake word inference on 80ms audio frames (3-stage pipeline)
- [x] Wire into main loop and test with real mic
- [x] Print "Wake word detected!" on trigger

## Milestone 2: Speech Capture + STT
- [x] After wake word: energy-based VAD for speech boundary detection (Silero upgrade later)
- [x] Pre-roll buffer (500ms) to capture soft onsets
- [x] Capture audio until silence detected
- [x] whisper-rs integration with warmup, audio_ctx optimization, hallucination filtering
- [x] Feed captured audio to whisper-rs with nb-whisper model
- [x] Print transcribed Norwegian text

## Milestone 3: Claude Integration
- [x] Shell out to `claude -p` with transcribed text
- [x] Parse stream-json response
- [x] Session management (resume, project switching)
- [x] Lobby vs project mode
- [x] Wire into main loop

## Milestone 4: TTS + Audio Out
- [x] TTS engine (Piper CLI with Norwegian voice no_NO-talesyntese-medium)
- [x] Text cleaning (strip markdown, code blocks, links, bullets, punctuation)
- [x] Sentence batching for natural speech
- [x] rodio 0.22 playback via MixerDeviceSink + Player
- [x] Mute wake word during playback (hangover 300ms)

## Known Shortcuts / Technical Debt

These are shortcuts taken during initial wiring that need to be addressed:

- [x] **Replace energy-based VAD with Silero VAD** — ~~current RMS threshold is an anti-pattern~~ Replaced with Silero VAD v5 ONNX via `ort`. 512-sample frames, LSTM hidden state, speech probability 0.0–1.0.
- [x] **Replace Piper CLI subprocess with native ONNX TTS** — ~~shells out to piper binary (~200ms overhead per call)~~ Now uses `espeak-rs` (compiled espeak-ng, no external binaries) for phonemization + ONNX VITS model inference via `ort`. Model and phoneme map stay loaded in memory. Cross-platform (Linux + Windows).
- [x] **Drain audio channel before resuming wake word** — ~~stale audio including TTS output would false-trigger~~ `AudioStream::drain()` clears the channel before returning to Idle. (No longer needed with multi-threaded pipeline — main thread consumes audio continuously.)
- [x] **Strip wake word from pre-roll buffer** — ~~pre-roll captured "hey jarvis"~~ Removed pre-roll seeding entirely. Speech buffer starts fresh after wake word detection.
- [x] **Multi-threaded pipeline** — ~~blocks the entire main loop on STT → Claude → TTS → playback sequentially~~ Dedicated worker thread handles STT → Claude → TTS → playback via bounded(1) crossbeam channel. Main thread runs wake word + VAD continuously. AtomicU64 interrupt counter cancels in-progress work when new wake word detected. Wake word detection active during playback enables interruption.
- [x] **Sentence batching + streaming TTS** — ~~entire Claude response synthesized at once~~ `SentenceBatcher` splits text at sentence boundaries (`. `, `! `, `? `). Claude's `send_streaming()` reads stdout line by line, batches at sentence boundaries, and calls TTS per sentence. Speaking starts while Claude is still generating.
- [x] **Graceful Ctrl+C handling** — ~~process just dies on signal~~ `ctrlc` crate sets shutdown flag, main loop checks it and saves state before exiting.

## Milestone 5: Polish
- [ ] Permission hooks (voice approval) — Claude Code invokes hooks on permission prompts. Options: (a) voice-based approve/deny (needs separate mic/STT in hook process, conflicts with main audio capture), (b) phone approval (already scaffolded in `dd2da2c`), (c) notification sound + auto-allow for allowlisted tools. Decision deferred.
- [x] Project management voice commands (switch, lobby, list, current, shutdown)
- [x] config.toml support
- [x] Configurable microphone input device in config.toml (substring match on device description)
- [x] Configurable audio output device in config.toml (substring match via `DeviceSinkBuilder::from_device`)
- [x] Configurable wake sound (non-blocking playback on wake word detection, separate main-thread AudioPlayer)
- [x] Configurable failure sound (blocking playback on STT/command errors in worker thread)
- [x] Configurable volume for speech output and sound effects (separate `speech_volume` and `sound_volume` levels)
- [x] Interruption (wake word during TTS cancels playback via interrupt counter — per-sentence granularity)
- [x] Streaming TTS (start speaking before Claude finishes — sentence batching via SentenceBatcher)
- [ ] Error recovery (mic disconnect, Claude timeout)
