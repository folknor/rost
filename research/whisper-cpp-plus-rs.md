# whisper-cpp-plus-rs Research Notes

**Repo**: `operator-kit/whisper-cpp-plus-rs` (MIT)
**What it is**: Safe Rust bindings for whisper.cpp with real-time PCM streaming and Silero VAD. Pinned to whisper.cpp v1.8.3 via a fork (`rmorse/whisper.cpp`, branch `stream-pcm`).

## What's Cool / Unique

1. **Not whisper-rs** -- this is a different crate that wraps whisper.cpp directly via FFI + cmake build, rather than using the `whisper-rs` crate. It adds streaming and VAD that whisper-rs doesn't have.

2. **Two streaming modes ported from C++**:
   - `WhisperStream` -- port of `stream.cpp` (sliding window with overlap)
   - `WhisperStreamPcm` -- port of `stream-pcm.cpp` (threaded PCM reader with ring buffer + VAD state machine)

3. **Enhanced features inspired by faster-whisper**:
   - Segment aggregation (merge adjacent VAD segments into optimal chunks)
   - Temperature fallback (retry transcription at higher temps if quality thresholds fail)

4. **Zero-copy audio path**: `&[f32]` slices passed directly to C++ via `.as_ptr()`.

## Architecture

### Crate Structure
```
whisper-cpp-plus-sys   -- FFI bindings (cmake + bindgen, whisper.cpp as git submodule)
whisper-cpp-plus       -- Safe Rust API
xtask                  -- Build tooling (prebuild cache, model downloads)
```

### Thread Safety Model
- `WhisperContext` wraps `whisper_context*` via `Arc<ContextPtr>` -- `Send + Sync`, share freely
- `WhisperState` wraps `whisper_state*` + keeps `Arc<ContextPtr>` alive -- `Send` only, one per thread
- `FullParams` -- owns `CString` for language/prompt, not `Send`/`Sync` in theory but marked as such

Key pattern -- context is immutable/shared, state is mutable/per-thread:
```rust
let ctx = Arc::new(WhisperContext::new("model.bin")?);
// Each thread creates its own state internally via ctx.transcribe()
```

### Streaming Architecture

**WhisperStream** (simpler, push-based):
```rust
// Feed audio chunks, process when enough accumulates
stream.feed_audio(&chunk);       // pushes to VecDeque<f32>
stream.process_step()?;          // pops step_ms worth, runs inference
stream.flush()?;                 // processes remaining audio
```

Two modes selected by `step_ms`:
- **Fixed-step** (`step_ms > 0`): sliding window with `keep_ms` overlap between steps. Carries prompt tokens across boundaries for context continuity.
- **VAD** (`step_ms <= 0`): grabs 2s chunks, runs energy-based VAD, transcribes only on speech.

**WhisperStreamPcm** (threaded reader, more complex):
- Background thread reads from any `impl Read + Send` source into a ring buffer
- Main thread pops audio from ring buffer, processes with fixed-step or VAD
- VAD state machine: `in_speech` flag, `speech_buf` accumulator, `pre_roll` buffer, `silence_samples` counter
- Supports both simple energy VAD and Silero VAD model

Ring buffer implementation is a direct C++ port:
```rust
struct RingBuffer {
    audio: Vec<f32>,
    audio_pos: usize,   // write cursor
    audio_len: usize,   // unread count
    audio_read: usize,  // read cursor
    eof: bool,
}
```

### VAD

**Three levels of VAD**:

1. **Simple energy VAD** (`vad_simple`) -- ported from `common.cpp`. High-pass filter + energy ratio between recent vs all audio. Returns true for silence.

2. **Silero VAD** (`WhisperVadProcessor`) -- wraps whisper.cpp's built-in Silero VAD integration (`whisper_vad_*` FFI). Loads `ggml-silero-vad.bin` model. Returns speech segments with timestamps.

3. **Enhanced VAD** (`EnhancedWhisperVadProcessor`) -- wraps Silero VAD + aggregates small segments into optimal transcription chunks. Configurable max duration, min gap for merging. This is the faster-whisper-inspired optimization -- instead of transcribing hundreds of tiny segments, merge adjacent speech into bigger windows.

### Temperature Fallback

Quality metrics checked after each transcription attempt:
- **Compression ratio** (via zlib) -- detects repetitive/garbage output
- **Average log probability** -- detects low-confidence output
- **No-speech probability** -- detects silence misclassified as speech

If thresholds fail, retries with increasing temperature: `[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]`. Resets prompt at temperature > 0.5. Falls back to best attempt if all fail (prefers attempts below compression ratio threshold).

## Dependencies

**Runtime**: `whisper-cpp-plus-sys` (FFI), `thiserror`, `num_cpus`, `flate2` (for compression ratio calc)
**Optional**: `tokio` (async feature)
**Build**: `cmake`, `cc`, `bindgen`, `ureq` + `tar` + `flate2` (for downloading whisper.cpp source)
**Dev**: `hound` (WAV loading), `criterion` (benchmarks), `rand`

Notable: does NOT use `cpal` or any audio capture crate. Audio input is entirely push-based (`feed_audio`) or reader-based (`PcmReader` from any `impl Read`). Audio capture is the caller's responsibility.

## Feature Flags

- `quantization` (default) -- model compression
- `cuda` -- NVIDIA GPU acceleration
- `metal` -- macOS GPU
- `openblas` -- CPU math acceleration
- `async` -- tokio spawn_blocking wrappers

## Relevance for Rost

### Directly Useful
- **VAD patterns**: The 3-tier VAD approach (simple energy -> Silero model -> segment aggregation) is a good blueprint
- **Streaming state machine**: The `WhisperStreamPcm` VAD mode with `in_speech` / `speech_buf` / `pre_roll` / `silence_samples` is exactly the pattern we need for voice assistant endpoint detection
- **Ring buffer for audio**: Solid pattern for decoupling audio capture from processing
- **Temperature fallback**: Worth considering for handling noisy phone audio

### Gaps / Things We'd Do Differently
- **No audio capture** -- we need `cpal` integration for mic input
- **No wake word** -- no wake word detection at all
- **No TTS** -- purely STT focused
- **Synchronous streaming** -- the `WhisperStreamPcm.run()` blocks on `thread::sleep(5ms)`. For a voice assistant we'd want async/channel-based
- **Whisper.cpp fork dependency** -- pinned to a fork for the stream-pcm features, which could be a maintenance burden. The main whisper.cpp might have caught up by now.
- **No WebSocket/network** -- local-only processing

### Key Dimensions to Consider
- Using whisper.cpp (via this crate or whisper-rs) vs faster-whisper (Python) vs whisper.cpp directly from Rust
- The `WhisperStream` push API (`feed_audio` + `process_step`) is clean and composable -- could pipe cpal output directly into it
- Silero VAD via whisper.cpp's built-in support means one less dependency to manage separately

### VAD State Machine Worth Stealing

The `process_step_vad` in `stream_pcm.rs` is the most interesting pattern:

```rust
// Simplified VAD state machine
if !self.in_speech {
    if !silence {
        self.in_speech = true;
        self.speech_buf = self.pre_roll.clone();  // include pre-roll audio
        self.speech_buf.extend(&new_audio);
    }
} else {
    self.speech_buf.extend(&new_audio);
    if silence { self.silence_samples += new_audio.len(); }
    else { self.silence_samples = 0; }

    // End segment on silence timeout or max length
    if self.speech_buf.len() >= max_samples || self.silence_samples >= silence_threshold {
        transcribe(&self.speech_buf);
        self.speech_buf.clear();
        self.in_speech = false;
    }
}
// Always maintain pre-roll buffer (sliding window of recent audio)
self.pre_roll.extend(&new_audio);
if self.pre_roll.len() > pre_roll_max { self.pre_roll.drain(..excess); }
```

This handles: speech onset detection with pre-roll (so you don't clip the start), silence-based endpoint detection, and max-length segmentation for very long utterances.
