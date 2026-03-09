# Rustant - Research Notes

**Repo**: https://github.com/DevJadhav/Rustant
**What it is**: An LLM-powered autonomous personal agent built in Rust. Think Claude Code meets a kitchen-sink personal assistant -- voice, browser automation, 13 messaging channels, multi-agent orchestration, WASM plugins, Tauri dashboard, and more.

## What's Cool / Unique

- **Scope is enormous** for a solo/small-team Rust project: agent loop (ReAct), memory system, safety guardian with 4 approval modes, Merkle-chain audit trail, 39+ tools, 13 messaging channels, browser automation, voice, canvas, workflow engine, MCP protocol, multi-agent spawning, cron scheduler.
- **Privacy-first**: zero-cloud mode with Ollama/vLLM, WASM-sandboxed plugins (wasmi), filesystem sandboxing (cap-std), Merkle audit trails.
- **Progressive control model**: Safe/Cautious/Paranoid/Yolo approval modes. Every tool call produces a `DecisionExplanation` with reasoning, confidence, alternatives.
- **Clean Rust workspace layout**: 6 crates (core, tools, cli, mcp, ui, plugins) with feature-gated optional deps.

## Voice Architecture

The voice module lives in `rustant-core/src/voice/` with these sub-modules:

| File | Purpose |
|------|---------|
| `types.rs` | `AudioChunk` (f32 samples), `TranscriptionResult`, `SynthesisRequest/Result` |
| `vad.rs` | RMS energy-based VAD with smoothing history |
| `wake.rs` | Wake word detection via STT fallback or Porcupine |
| `stt.rs` | `SttProvider` trait + OpenAI Whisper API + local whisper-rs stub |
| `tts.rs` | `TtsProvider` trait + OpenAI TTS API |
| `audio_io.rs` | WAV encode/decode (hound), resample, stereo-to-mono, record/play via system commands |
| `session.rs` | Background listen-transcribe-respond loop |
| `toggle.rs` | Shared `ToggleState` for voice/meeting sessions across REPL/TUI/Gateway |
| `pipeline.rs` | Full voice pipeline (feature-gated behind `voice`) |

### Feature Gating

Voice-heavy native deps are behind a `voice` Cargo feature:

```toml
# rustant-core/Cargo.toml
cpal = { workspace = true, optional = true }
whisper-rs = { workspace = true, optional = true }

[features]
voice = ["dep:cpal", "dep:whisper-rs"]
```

Core types, traits, mocks, HTTP-based providers (OpenAI API), and the VAD are always available. `cpal`-based audio I/O, local Whisper STT, and Porcupine wake word require the feature flag. This is a good pattern -- it means the project compiles without needing CUDA/whisper/ALSA headers by default.

### VAD (Voice Activity Detection)

Simple but functional RMS energy thresholding with smoothing:

```rust
pub struct VoiceActivityDetector {
    threshold: f32,           // energy threshold (default 0.01)
    energy_history: Vec<f32>, // rolling window for smoothing
    history_size: usize,      // default 5
    is_speaking: bool,
    speech_frames: usize,     // consecutive speech frames
    silence_frames: usize,    // consecutive silence frames
    min_speech_frames: usize, // default 2, must see N loud frames before SpeechStart
    min_silence_frames: usize,// default 3, must see N quiet frames before SpeechEnd
}
```

Returns `VadEvent::SpeechStart`, `SpeechEnd`, or `NoChange`. The min-frames hysteresis prevents flickering. Energy is computed as RMS of the f32 sample buffer.

**Limitation**: No spectral analysis, no neural VAD (like Silero). Pure energy threshold will trigger on non-speech noise.

### Wake Word Detection

Two strategies via `WakeWordDetector` trait:

1. **`SttWakeDetector`** -- Transcribes each audio chunk with any `SttProvider`, then does case-insensitive substring match against configured wake words. Respects a `sensitivity` threshold against transcription confidence. Clever but expensive (runs full STT on every chunk).

2. **`PorcupineWakeDetector`** -- Stub for Picovoice Porcupine integration (feature-gated, not actually implemented -- returns error "SDK not initialized").

### STT (Speech-to-Text)

Three providers behind `SttProvider` trait:

- **`OpenAiSttProvider`** -- Posts multipart WAV to OpenAI Whisper API, parses `verbose_json` response. Configurable model/language/base_url.
- **`WhisperLocalProvider`** -- Feature-gated stub. Declares `whisper-rs` as optional dep but the actual `transcribe()` just returns `ModelNotFound`. Not implemented.
- **`MockSttProvider`** -- Queue-based mock for testing.

### TTS (Text-to-Speech)

Two providers behind `TtsProvider` trait:

- **`OpenAiTtsProvider`** -- Posts JSON to OpenAI speech API, requests WAV response, decodes with hound. Supports 6 voices (alloy, echo, fable, onyx, nova, shimmer).
- **`MockTtsProvider`** -- Generates a 440Hz sine wave proportional to text length.
- **`MacosSayTool`** (in rustant-tools) -- Shells out to macOS `say` command.

### Audio I/O

Recording and playback shell out to system commands:
- **macOS**: `afrecord` / `afplay`
- **Linux**: `arecord` / `aplay`

`cpal` is declared as an optional dep but only used for `AudioInput`/`AudioOutput` config structs -- not for actual capture. The real I/O is via subprocess. This is pragmatic but means no streaming capture -- it records a fixed-duration WAV chunk to a temp file, then reads it back.

WAV handling uses `hound` with a notable `fix_wav_data()` function that repairs malformed WAV headers (data chunk size not aligned to sample frame boundary), which is common with API-generated WAVs.

Audio conversion utilities (always available, no feature gate):
- `f32_to_i16` / `i16_to_f32`
- Linear interpolation resampler
- Stereo-to-mono averaging

### Voice Session Loop

`VoiceCommandSession` runs as a tokio task with `watch` channel for cancellation:

```
loop {
    record_audio_chunk(3.0 secs) → AudioChunk
    vad.process_chunk() → VadEvent

    SpeechStart → start collecting samples into buffer
    NoChange (while collecting) → append to buffer, enforce max_listen_secs
    SpeechEnd → transcribe buffer via OpenAI, fire on_transcription callback
}
```

The `ToggleState` wraps voice and meeting sessions behind `Arc<Mutex<Option<Session>>>` so REPL/TUI/Gateway can all toggle them.

### VoiceConfig

```rust
pub struct VoiceConfig {
    pub enabled: bool,
    pub stt_provider: String,    // "openai", "whisper-local", "mock"
    pub stt_model: String,       // "tiny", "base", "small", "medium", "large"
    pub stt_language: String,    // "en"
    pub tts_provider: String,    // "openai", "mock"
    pub tts_voice: String,       // "alloy"
    pub tts_speed: f32,          // 1.0
    pub vad_enabled: bool,
    pub vad_threshold: f32,      // 0.01
    pub wake_words: Vec<String>, // ["hey rustant"]
    pub wake_sensitivity: f32,   // 0.5
    pub auto_speak: bool,
    pub max_listen_secs: u64,    // 30
    pub input_device: Option<String>,
    pub output_device: Option<String>,
}
```

## Key Dependencies

| Crate | Version | Usage |
|-------|---------|-------|
| `whisper-rs` | 0.14 | Local Whisper STT (optional, stubbed) |
| `cpal` | 0.15 | Audio I/O structs (optional, not really used for capture) |
| `hound` | 3.5 | WAV encode/decode |
| `reqwest` | 0.12 | HTTP client for OpenAI API |
| `tokio` | 1.47 | Async runtime |
| `async-trait` | 0.1 | Trait async methods |
| `chromiumoxide` | 0.8 | Browser automation via CDP |
| `wasmi` | 1.0 | WASM plugin sandboxing |
| `tantivy` | 0.22 | Full-text search for memory |
| `rusqlite` | 0.32 | Vector storage |
| `ratatui` | 0.29 | TUI |
| `axum` | 0.8 | WebSocket gateway |
| `git2` | 0.19 | Git operations |
| `cap-std` | 3.4 | Filesystem sandboxing |

## What's Relevant for Rost

### Patterns Worth Borrowing

1. **Feature-gated voice deps** -- Keep whisper-rs/cpal behind a feature flag so the core compiles without heavy native deps. Good for CI and optional voice.

2. **`SttProvider` / `TtsProvider` / `WakeWordDetector` traits** -- Clean trait-based provider abstraction. Makes it easy to swap OpenAI for local Whisper or mock for testing.

3. **VAD with hysteresis** -- The min_speech_frames / min_silence_frames pattern prevents flickering between speech/silence states. Simple and effective.

4. **WAV repair** -- The `fix_wav_data()` function is worth keeping in mind. API-generated WAVs often have misaligned data chunks.

5. **Cancellation via watch channel** -- `watch::channel(false)` for graceful shutdown of the voice loop, checked between recording chunks.

6. **ToggleState pattern** -- Shared `Arc<ToggleState>` across REPL/TUI/Gateway for voice session control. Clean separation.

### Patterns to Avoid / Improve On

1. **Shell-based audio capture** -- Recording via `arecord`/`afrecord` to temp files is clunky. No streaming, no real-time processing. For rost, use cpal directly for streaming capture or WebSocket audio from the phone (which we already do).

2. **STT-based wake word detection** -- Running full Whisper transcription on every audio chunk just to check for a wake word is extremely wasteful. A dedicated lightweight wake word engine (Porcupine, or a small custom model) would be much better. They have the Porcupine stub but never implemented it.

3. **whisper-rs is stubbed out** -- Despite declaring the dependency, `WhisperLocalProvider::transcribe()` just returns an error. The actual local STT path is not implemented.

4. **No streaming STT** -- Records a full utterance, then transcribes in one shot. For a voice assistant, streaming/incremental transcription would feel much more responsive.

5. **Linear resampling** -- Their resampler uses linear interpolation, which introduces aliasing. For production, use a proper resampler (rubato crate, or libsamplerate bindings).

### Architecture Takeaways

- The workspace-per-concern layout (core, tools, cli, mcp, ui, plugins) is clean and worth emulating.
- Voice is a sub-module of core rather than its own crate -- reasonable when voice is tightly coupled to the agent loop.
- Everything goes through async traits + tokio, which is the right call for a voice assistant with concurrent audio/network/UI.
- The `AudioChunk` type as the universal audio currency (always f32, with sample_rate/channels metadata) is clean and avoids format confusion.
