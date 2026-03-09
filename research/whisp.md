# Whisp - Research Notes

**Repo**: https://github.com/cgbur/whisp (crates.io: `whisp` v0.5.0)
**Status**: Superseded by [cjpais/Handy](https://github.com/cjpais/Handy), but the codebase is clean and instructive.

## What It Does

Desktop system-tray speech-to-text tool. Press a global hotkey to start recording, press again to stop. Audio gets transcribed (locally via whisper.cpp or via OpenAI API), then the text is automatically pasted into whatever input field is focused. No wake word, no VAD -- purely manual push-to-talk.

## Architecture

Single-binary desktop app. The main thread runs a `tao` event loop (cross-platform windowing, used only for the system tray + event dispatch). Audio recording and transcription happen on separate threads/tasks.

```
Hotkey press → cpal starts recording → Hotkey press again
    → RecordingHandle.finish() returns WAV bytes
    → AudioPipeline.submit() checks duration, spawns tokio task
    → Transcriber.transcribe() (local whisper-rs or OpenAI HTTP)
    → Result sent back to tao event loop as WhispEvent::TranscriptReady
    → enigo simulates Cmd/Ctrl+V paste into focused app
```

### Key Design Decisions

1. **tao event loop as the central bus**: All state changes flow through `EventLoopProxy<WhispEvent>`. Audio events from cpal's callback thread get bridged via `std::sync::mpsc` → a bridging thread → `event_sender.send_event()`. This avoids any async in the UI thread.

2. **Tokio runtime is secondary**: A `tokio::runtime::Runtime` with 1 worker thread handles transcription. It's created by `AudioPipeline` and lives alongside the tao event loop, not replacing it. The tao loop is the "real" event loop; tokio just handles async I/O.

3. **`Bytes` for zero-copy retries**: Audio data is converted to `bytes::Bytes` (reference-counted) before entering the retry loop, so retries don't clone the audio buffer.

4. **Lazy model loading**: The whisper context is initialized on first transcription, not at startup. Stored in `Mutex<Option<WhisperInstance>>`.

## Audio Capture (cpal + hound)

`src/audio.rs` -- straightforward cpal usage, records to an in-memory WAV via `hound::WavWriter`.

Notable pattern: **MemoryWriter** -- a `Clone`able write target backed by `Arc<Mutex<Cursor<Vec<u8>>>>`. Implements both `Write` and `Seek` (required by hound's WavWriter). This lets the cpal callback thread write samples while the main thread can later take ownership of the buffer.

```rust
// The cpal callback writes f32 samples directly to the WavWriter
fn write_data(state: &mut RecordingState, data: &[f32],
              writer: &WavWriterHandle, event_sender: &Option<Sender<AudioEvent>>) {
    // Simple silence detection: skip leading silence
    if !state.mic_active {
        if data.iter().any(|&sample| sample != 0.0) {
            state.mic_active = true;
            // Notify UI that mic is now active
        } else {
            return; // Still silent, don't write
        }
    }
    // try_lock to avoid blocking the audio thread
    if let Ok(mut guard) = writer.try_lock() {
        // ...write samples
    }
}
```

Key details:
- Only supports `f32` sample format (returns error for others)
- Silence detection is trivial: any non-zero sample = active. No energy threshold, no VAD.
- Uses `try_lock` on the writer mutex to avoid blocking the audio callback -- drops samples rather than blocking.
- `RecordingHandle` has a `Drop` impl that finalizes the recording if you forget to call `finish()`.
- WAV format: ~467 KiB per 5 seconds, hits OpenAI's 25 MiB limit at ~4m30s.

## Local Whisper (whisper-rs)

`src/transcribe/local.rs` -- wraps `whisper-rs` (bindings to whisper.cpp).

### Audio Conversion Pipeline

The local transcriber must convert from the device's native format to whisper's expected 16kHz mono f32:

1. Read WAV via `hound::WavReader`
2. Convert int samples to f32 (normalize by `1 << (bits-1)`)
3. Downmix to mono (average channels)
4. Resample to 16kHz via **linear interpolation** (not sinc -- noted as "good enough for speech")

```rust
fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    let ratio = from_rate as f64 / to_rate as f64;
    let new_len = (samples.len() as f64 / ratio) as usize;
    // Linear interpolation between adjacent samples
    // ...
}
```

The comment acknowledges this can alias when downsampling but says it sounds identical for speech. Suggests `rubato` crate for sinc interpolation if needed.

### whisper-rs Usage

```rust
// Lazy init: WhisperContext lives for the app lifetime, WhisperState is reused
let ctx = WhisperContext::new_with_params(path, WhisperContextParameters::default())?;
let state = context.create_state()?;

// Per-transcription:
let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
params.set_language(Some("en")); // or None for auto-detect
params.set_print_special(false);
params.set_print_progress(false);
params.set_print_realtime(false);
params.set_print_timestamps(false);

state.full(params, &samples)?; // blocking call

// Collect segments
for i in 0..state.full_n_segments() {
    if let Some(segment) = state.get_segment(i) {
        result.push_str(&segment.to_str_lossy()?);
    }
}
```

Key: `WhisperState` is reused across transcriptions (created once from context). The `_context` field keeps the context alive since the state borrows from it.

### Model Management

`src/transcribe/model.rs` -- comprehensive model catalog via a `define_models!` macro that generates an enum with 30+ variants, each with name, filename, size, and SHA1 hash.

- Models download from HuggingFace (`ggerganov/whisper.cpp`)
- Download to `.tmp` file first, verify SHA1, then rename (atomic-ish)
- Default model: `large-v3-turbo-q8_0` (834 MiB) -- aggressive default, prioritizes quality
- On macOS: also downloads CoreML encoder zips for Neural Engine acceleration
- `whisper-rs` features: `metal` + `coreml` on macOS, plain on other platforms

## What It Does NOT Have

- **No VAD**: No voice activity detection beyond the trivial "any non-zero sample" check. Recording is purely manual (hotkey toggle).
- **No wake word**: Push-to-talk only.
- **No TTS**: Output is text only, pasted via simulated keystrokes.
- **No streaming**: Records entire utterance, then transcribes as a batch.
- **No audio preprocessing**: No noise reduction, gain normalization, or filtering.

## Dependencies Worth Noting

| Crate | Version | Purpose |
|-------|---------|---------|
| `cpal` | 0.15 | Cross-platform audio capture |
| `hound` | 3.5 | WAV encoding/decoding |
| `whisper-rs` | 0.15.1 | whisper.cpp bindings (optional, `local-whisper` feature) |
| `tao` | 0.30 | Cross-platform event loop (from Tauri project) |
| `tray-icon` | 0.19 | System tray integration |
| `global-hotkey` | 0.6 | Global hotkey registration |
| `enigo` | 0.2 | Simulating keyboard input (for paste) |
| `arboard` | 3.4 | Clipboard access |
| `reqwest` | 0.13 | HTTP client (OpenAI API + model downloads) |
| `bytes` | 1 | Reference-counted byte buffers |
| `notify-rust` | 4.11 | Desktop notifications |

## Patterns to Steal

1. **MemoryWriter for in-memory WAV**: The `Arc<Mutex<Cursor<Vec<u8>>>>` wrapper that implements Write+Seek is a clean way to capture cpal output as WAV without touching the filesystem.

2. **try_lock in audio callback**: Never block the audio thread. Drop samples rather than risking a glitch.

3. **Bridging cpal→tao via mpsc+thread**: cpal callbacks can't directly send to a tao event loop. The pattern is: cpal callback → mpsc::Sender → bridging thread → EventLoopProxy.send_event().

4. **Transcriber trait with async_trait**: Clean abstraction over local vs. cloud backends. `Bytes` parameter enables zero-copy retries.

5. **Model catalog as a macro-generated enum**: Every model variant carries its metadata (filename, SHA1, size) at compile time. No runtime parsing of model lists.

6. **NotificationLayer for tracing**: A custom `tracing_subscriber::Layer` that sends desktop notifications for WARN and ERROR level events. Elegant way to surface problems to the user without explicit notification calls throughout the code.

7. **Hotkey-held paste timing**: Waits for the hotkey to be released before pasting, so modifier keys from the hotkey don't interfere with the Ctrl+V/Cmd+V paste.

## Relevance to Rost

For a Rust voice assistant, whisp demonstrates:
- How to wire cpal recording into an async pipeline
- How to use whisper-rs for local transcription (context/state lifecycle, params, segment collection)
- That linear interpolation resampling is "good enough" for speech
- A clean architecture for bridging sync audio callbacks with async processing

What we'd need to add:
- VAD (e.g., silero-vad or webrtc-vad) for automatic endpoint detection
- Wake word detection (probably a separate small model)
- Streaming/chunked transcription for lower latency
- TTS output
- WebSocket/network transport instead of local clipboard paste
