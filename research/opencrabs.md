# OpenCrabs Research Notes

**Repo:** github.com/adolfousier/opencrabs
**What:** Autonomous AI agent as a single Rust binary with TUI, multi-channel messaging (Telegram, Discord, Slack, WhatsApp, Trello), tool system, and voice support.

## What's Cool / Unique

- **Single binary, zero runtime** -- compiles to 17-22 MB with `lto = "fat"`, `codegen-units = 1`, `strip = true`, `panic = "abort"`. No Node.js, no Python, no Docker required.
- **Multi-channel shared sessions** -- Telegram, Discord, Slack, WhatsApp all share the same agent session backed by SQLite. Voice notes from any channel go through the same STT/TTS pipeline.
- **Dual-mode STT/TTS** -- each can be API-based or fully local. Local STT = whisper.cpp via `whisper-rs`. Local TTS = Piper via Python venv subprocess. User picks mode in an onboarding wizard TUI.
- **Self-modifying agent** -- can edit its own source, build, test, and hot-restart via Unix `exec()`.
- **A2A protocol** -- implements Agent-to-Agent Protocol RC v1.0 (JSON-RPC 2.0 over HTTP) for multi-agent communication.
- **WhisperCrabs** -- companion desktop app (separate binary, downloaded on-demand) that provides a floating mic button. Transcriptions are auto-copied to clipboard. Not part of this codebase.

## How It Uses whisper-rs

File: `src/channels/voice/local_whisper.rs`

No live audio capture -- operates on pre-recorded audio bytes (voice notes from messaging channels or file uploads). The flow:

1. **Decode** incoming audio (WAV via `hound`, OGG/Vorbis+Opus via `symphonia` + `symphonia-adapter-libopus`)
2. **Resample** to 16kHz mono using `rubato` (sinc interpolation, 256-tap)
3. **Transcribe** using `whisper-rs` with greedy decoding (`best_of: 1`)
4. Runs on `tokio::task::spawn_blocking` with 60s timeout

Key whisper-rs usage:
```rust
let ctx = whisper_rs::WhisperContext::new_with_params(
    path_str,
    whisper_rs::WhisperContextParameters::default(),
)?;

let mut state = ctx.create_state()?;
let mut params = whisper_rs::FullParams::new(
    whisper_rs::SamplingStrategy::Greedy { best_of: 1 }
);
params.set_print_special(false);
params.set_print_progress(false);
params.set_print_realtime(false);
params.set_print_timestamps(false);

state.full(params, &audio_16k)?;

for segment in state.as_iter() {
    if let Ok(s) = segment.to_str() {
        text.push_str(s);
    }
}
```

**Log suppression trick** -- whisper.cpp spams stderr, which bleeds into the TUI. They suppress it by setting a no-op C log callback via `whisper_rs::set_log_callback` using `std::mem::transmute` to handle the cross-platform type mismatch on the log level parameter (`c_uint` on Unix, `c_int` on Windows).

## No cpal, No Wake Word, No VAD

- **No `cpal`** -- OpenCrabs does not capture audio from the microphone. All audio arrives as pre-recorded bytes from messaging channels (Telegram voice notes, Discord voice, etc.) or from the companion WhisperCrabs desktop app.
- **No wake word detection** -- relies on push-to-talk (messaging channels) or the WhisperCrabs floating button.
- **No VAD** -- no voice activity detection. Audio boundaries are defined by the messaging platform (voice note start/end).

## TTS Architecture

File: `src/channels/voice/local_tts.rs`

Local TTS uses **Piper** (rhasspy/piper) via subprocess, not a Rust crate:

1. Spawns `piper --model {voice}.onnx --output_raw` with text on stdin
2. Reads raw 16-bit PCM from stdout
3. Resamples from voice's native rate (typically 22050 Hz) to 48000 Hz using `rubato`
4. Encodes to OGG/Opus using raw `opusic-sys` FFI bindings (libopus)
5. Includes a hand-written **OGG page writer** implementing RFC 3533/7845 (OpusHead, OpusTags, CRC-32)

The Python venv for Piper is created on-demand during onboarding. Voice models (ONNX) are downloaded from HuggingFace.

API TTS mode uses OpenAI's `gpt-4o-mini-tts` endpoint, requesting `opus` format directly.

**Text cleaning for TTS** (`clean_for_tts`): strips markdown (code fences, bold/italic markers, headers, bullets, links), collapses punctuation (`!!!` -> `!`), collapses ellipsis, joins lines with periods.

## Audio Format Pipeline

```
Input (OGG/Opus or WAV from channel)
  -> decode (symphonia or hound)
  -> resample to 16kHz mono (rubato)
  -> whisper-rs inference
  -> text

Text response
  -> clean markdown for TTS
  -> Piper subprocess (stdin text -> stdout raw PCM)
  -> resample to 48kHz (rubato)
  -> Opus encode (opusic-sys FFI)
  -> OGG container (hand-written)
  -> send as voice note
```

## Key Dependencies (Voice-Related)

| Crate | Version | Purpose |
|-------|---------|---------|
| `whisper-rs` | 0.15 | whisper.cpp bindings for local STT |
| `hound` | 3.5 | WAV decoding |
| `rubato` | 0.14 | High-quality sinc resampling |
| `symphonia` | 0.5 | OGG/Vorbis/WAV decoding |
| `symphonia-adapter-libopus` | 0.2 | Opus decoding via libopus |
| `opusic-sys` | 0.5 | Raw libopus FFI for Opus encoding |

All voice deps are behind feature flags: `local-stt` and `local-tts`.

## Architecture Decisions Worth Noting

1. **Feature flags for voice** -- `local-stt` and `local-tts` are optional features, keeping the binary small when voice isn't needed.

2. **No audio capture in the main binary** -- the TUI agent deliberately avoids microphone access. Desktop mic input is delegated to a separate `WhisperCrabs` companion app (downloaded binary). This keeps the TUI clean and avoids ALSA/PulseAudio/CoreAudio complexity.

3. **Subprocess for TTS** -- rather than binding Piper's ONNX runtime in Rust, they shell out to a Python `piper-tts` package in a managed venv. Pragmatic but adds ~200ms latency and a Python dependency.

4. **Hand-rolled OGG writer** -- instead of pulling in an OGG crate, they implement RFC 3533 page writing (~100 lines) with CRC-32 computation. Keeps dependency count down.

5. **Model downloads with progress** -- downloads go to `.part` files then atomic-rename on success. Progress is reported via `tokio::sync::mpsc::UnboundedSender` channels back to the TUI for rendering progress bars.

6. **`spawn_blocking` for inference** -- whisper-rs inference is CPU-bound and would block the tokio runtime. Both STT and TTS operations use `tokio::task::spawn_blocking` with timeouts (60s STT, 120s TTS).

7. **Resampling strategy** -- uses `rubato::SincFixedIn` with `sinc_len: 256`, `oversampling_factor: 256`, `BlackmanHarris2` window. High quality but CPU-intensive. Processes in 1024-sample chunks with `process_partial` for the tail.

## Relevance to Rost

**Directly useful patterns:**
- whisper-rs setup and parameter configuration (greedy sampling, suppressing logs)
- Audio decoding pipeline (WAV/OGG -> mono f32 -> 16kHz)
- Rubato resampling configuration
- OGG/Opus encoding for output
- Feature-flag gating for optional audio deps

**Gaps / things they don't solve:**
- No live mic capture (no cpal usage)
- No VAD or wake word detection
- No streaming/real-time transcription (batch only)
- TTS is a Python subprocess, not native Rust
- No audio playback in the TUI itself
