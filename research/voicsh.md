# voicsh Research Notes

Source: https://github.com/burka/voicsh (MIT)
Reviewed: 2026-03-09

## What It Is

Offline voice typing for Wayland Linux. Speak into mic, text appears in focused app. Also supports pipe mode (`cat file.wav | voicsh`). Single binary, no runtime interpreters, privacy-first (no network for core functionality).

**What makes it cool:** A well-engineered, production-quality Rust voice pipeline with clean trait abstractions, a station-based concurrent architecture, and thoughtful details like adaptive chunking, hallucination filtering, per-token confidence scoring, and fan-out multi-model transcription.

## Architecture

Thread-per-station pipeline connected by `crossbeam::channel::bounded`:

```
AudioSource -> VadStation -> ChunkerStation -> TranscriberStation -> PostProcessorStation -> SinkStation
```

Each station implements a generic `Station<Input, Output>` trait and runs in its own thread via `StationRunner`. Clean separation -- stations only know about their input/output types.

```rust
pub trait Station: Send + 'static {
    type Input: Send + 'static;
    type Output: Send + 'static;
    fn process(&mut self, input: Self::Input) -> Result<Option<Self::Output>, StationError>;
    fn name(&self) -> &'static str;
    fn shutdown(&mut self) {}
}
```

`Ok(None)` means "filtered, no output" -- used by VAD to drop silence frames, hallucination filter to drop garbage, etc. Error handling distinguishes `Recoverable` (log and continue) vs `Fatal` (stop station).

## Audio Capture (cpal)

`src/audio/capture.rs` -- `CpalAudioSource` implements `AudioSource` trait.

Key patterns:
- **Format negotiation cascade:** Tries i16/16kHz/mono first (zero-copy), then f32/16kHz/mono, then device native config with software conversion (channel mixing + resampling). This handles PipeWire/ALSA edge cases where accepted configs never fire callbacks.
- **Callback validation:** After starting the stream, sleeps 200ms and checks if the callback counter > 0. If no callbacks fired, drops the stream and falls back to native format. Pragmatic solution to a real PipeWire problem.
- **Device selection:** Prefers PipeWire/PulseAudio devices, filters out surround/HDMI/SPDIF devices.
- **SendableStream:** Wraps `cpal::Stream` (not Send) with an unsafe Send impl + Mutex for thread safety.
- **Buffer model:** Arc<Mutex<Vec<i16>>> shared between callback and reader. `read_samples()` clones and clears.

```rust
pub trait AudioSource: Send + Sync {
    fn start(&mut self) -> Result<()>;
    fn stop(&mut self) -> Result<()>;
    fn read_samples(&mut self) -> Result<Vec<i16>>;
    fn is_finite(&self) -> bool { false }  // mic=false, wav file=true
}
```

Software resampling is linear interpolation (in `wav.rs`). No dependency on rubato or similar -- keeps it simple.

## VAD (Voice Activity Detection)

`src/audio/vad.rs` -- RMS-based, no neural VAD (no silero/webrtc-vad).

State machine: `Idle -> Speaking -> MaybeSilence -> Stopped -> Idle`

- **Threshold:** Default RMS threshold 0.02 (normalized 0-1). Configurable.
- **Silence duration:** Default 1500ms before speech is considered ended.
- **Min speech duration:** 300ms to avoid false triggers.
- **Clock trait:** Injectable `Clock` trait with `MockClock` for deterministic testing. Avoids `sleep()` in tests entirely.

```rust
pub fn calculate_rms(samples: &[i16]) -> f32 {
    // Normalize to 0.0-1.0, then sqrt(mean(squared))
}
```

No spectral analysis, no frequency-domain features. Just energy-based. Simple but works for voice typing where you control the mic environment.

## Adaptive Chunking

`src/pipeline/adaptive_chunker.rs` -- This is the most interesting audio algorithm in the project.

**Gap-shrinking algorithm:** As speech duration increases, the required silence gap to trigger a chunk emit decreases. Based on speech research about natural break points:

| Duration | Required gap | Rationale |
|----------|-------------|-----------|
| < 2500ms | 400ms | Wait for sentence boundaries |
| 3000ms | 250ms | Clause boundaries |
| 3500ms | 150ms | Inter-word gaps |
| 4000ms | 100ms | Safe minimum |
| 4500ms+ | 80ms | Floor (avoid mid-word cuts) |

Linear interpolation between these points. Force-emits at 6000ms regardless.

**Pre-speech buffer:** Ring buffer of recent silence samples (default 500ms), prepended when speech starts. Captures soft onsets (plosives, fricatives) that occur before energy crosses the VAD threshold.

**Post-speech padding:** Minimum 150ms trailing silence included in emitted chunk. Ensures word endings aren't clipped.

## Whisper Integration (whisper-rs)

`src/stt/whisper.rs` -- Uses `whisper-rs` (bindings to whisper.cpp).

Key details:
- **Greedy decoding:** `SamplingStrategy::Greedy { best_of: 1 }` -- simplest, fastest.
- **Flash attention enabled:** `context_params.flash_attn(true)` to avoid CUDA kernel crashes on newer GPUs (Blackwell sm_120).
- **Context reuse:** `WhisperContext` loaded once, wrapped in `Mutex`. New `WhisperState` created per transcription (allows concurrent context sharing).
- **Per-token probabilities:** Extracts `token.token_probability()` for each token. Used downstream for confidence coloring and error correction guidance. Special tokens (`<|...|>`, `[_...]`) are filtered out.
- **Audio conversion:** Simple i16-to-f32 division by 32768.0, not 32767.0 (intentional -- -32768 maps to exactly -1.0).
- **Logging suppression:** `install_logging_hooks()` called via `Once` to suppress whisper.cpp stdout noise.

```rust
pub trait Transcriber: Send + Sync {
    fn transcribe(&self, audio: &[i16]) -> Result<TranscriptionResult>;
    fn model_name(&self) -> &str;
    fn is_ready(&self) -> bool;
}
```

Blanket impl for `Arc<T>` enables sharing across sessions.

## Fan-Out Multi-Model

`src/stt/fan_out.rs` -- Runs multiple models in parallel, picks highest confidence.

Uses `thread::scope` for scoped threads (no Arc needed for audio data). Practical use case: run English-only + multilingual model side-by-side, best result wins.

## Hallucination Filtering

`src/hallucination_filters.toml` -- 76+ phrases per language that Whisper commonly hallucinates on silence/noise:
- Hard filter: "Thank you for watching", "Subtitles by...", "Satsang with Mooji", etc.
- Soft filter (suspect phrases): "okay", "oh", "yeah" -- only dropped if confidence is below threshold.
- Multi-language: en, de, es, fr, pt, it, nl, pl, ru, ja, zh, ko

## Text Injection

Not relevant to our use case (Wayland-specific), but the fallback chain pattern is worth noting:
1. xdg-desktop-portal RemoteDesktop (GNOME 45+)
2. wtype (wlroots)
3. ydotool (uinput fallback)

## Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| whisper-rs | 0.15 | Whisper.cpp Rust bindings (feature-gated) |
| cpal | 0.17 | Cross-platform audio capture (feature-gated) |
| hound | 3.5 | WAV file parsing |
| crossbeam-channel | 0.5 | Bounded MPSC channels between pipeline stations |
| tokio | 1 (full) | Async runtime (for portal/IPC, not audio path) |
| clap | 4 | CLI parsing |
| ashpd | 0.12 | xdg-desktop-portal (text injection) |
| candle-core/nn/transformers | 0.9 | T5 error correction (optional) |
| symspell | 0.4 | Spell checking (optional) |
| serde/toml | - | Config serialization |
| reqwest | 0.13 | Model downloads |

**Feature gates are well-designed:** `default = ["full"]` pulls everything. Can build `--no-default-features` for lib-only (skips whisper-rs/cmake, skips cpal/ALSA). GPU backends: `cuda`, `vulkan`, `hipblas`, `openblas` as features.

## Patterns Worth Stealing

1. **Station pipeline with crossbeam channels** -- Clean, testable, each stage isolated in its own thread. Much better than a single async loop.

2. **Adaptive gap-shrinking chunker** -- Research-based thresholds for natural speech segmentation. Pre-speech ring buffer for capturing onsets.

3. **Trait-based abstractions with mocks** -- `AudioSource`, `Transcriber`, `Clock` all have mock implementations. Tests are fast and deterministic (no audio hardware needed).

4. **Hallucination filter as data file** -- TOML file with known Whisper hallucination phrases per language. Simple but effective.

5. **Per-token probability extraction** -- Getting confidence scores per token from whisper-rs, not just per-segment. Enables downstream error correction targeting.

6. **Format negotiation cascade for cpal** -- Try preferred format, validate callbacks actually fire, fall back to native with software conversion.

7. **Feature gates for build flexibility** -- Can compile without whisper-rs (no cmake needed) or without cpal (no ALSA headers needed) for CI/testing.

## Differences from Our Use Case

voicsh is a voice **typing** tool (continuous dictation into focused app). We're building a voice **assistant** (wake word -> capture utterance -> send to Claude). Key differences:

- We don't need text injection (portal/wtype/ydotool)
- We need wake word detection (voicsh has none)
- We want TTS for responses (voicsh has none)
- We need WebSocket/network transport (voicsh is local-only)
- Our pipeline is simpler: capture -> VAD -> chunk -> STT -> send to Claude

But the audio capture, VAD, chunking, and whisper integration patterns are directly applicable. The station pipeline architecture could work well for us too, or we could go simpler with a single-threaded state machine since our pipeline is shorter.
