# Scribble - Research Notes

**Repo**: https://github.com/itsmontoya/scribble
**Version**: 0.5.4 (Rust 2024 edition, MSRV 1.85)
**License**: MIT

## What It Does

Scribble is a streaming-first transcription engine in Rust. It takes any audio or video container (MP4, MP3, WAV, FLAC, OGG, WebM, MKV), demuxes/decodes it, normalizes to mono 16kHz, runs Whisper inference, and outputs segments (VTT or JSON). Ships as:

- **Library** with a clean `Scribble::transcribe(&mut input, &mut output, &opts)` API
- **CLI** (`scribble-cli`) for file/stdin transcription
- **HTTP server** (`scribble-server`) with Prometheus metrics
- **Model downloader** for Whisper + VAD models

The cool/unique thing: it's genuinely streaming-capable. You can pipe a live Twitch stream through ffmpeg into it and get incremental transcription output. The architecture is designed around this from the ground up, not bolted on.

## Architecture

The pipeline is linear and explicit:

```
Read/stdin -> Demux (symphonia) -> Decode -> AudioPipeline (downmix+resample) -> [VAD] -> Whisper -> Encoder -> Write
```

### Threading Model

Decoding runs on a dedicated thread, connected to the main thread via a bounded `sync_channel(512)`. This overlaps I/O with inference. Backpressure is explicit -- if Whisper is slow, the decoder blocks.

```
[Decode Thread] --sync_channel(512)--> [Main Thread: VAD -> Whisper -> Encoder]
```

### Key Types

- **`Scribble<B: Backend>`** - top-level orchestrator, generic over backend
- **`Backend` trait** - pluggable ASR; has both `transcribe_full` and `create_stream` (for incremental)
- **`BackendStream` trait** - streaming interface: `on_samples(&[f32]) -> Result<bool>`, `finish()`
- **`SamplesRx` enum** - `Plain(Receiver)` or `Vad(VadStreamReceiver)` -- keeps the transcription loop identical regardless of VAD
- **`AudioPipeline`** - stateful normalization (interleave -> downmix -> resample)
- **`SegmentEncoder` trait** - output format abstraction (JSON array, VTT)

## Audio Pipeline (no cpal -- file/stream only)

Scribble does NOT do live mic capture. No cpal dependency. Audio comes from `Read` sources (files, stdin, sockets, HTTP bodies).

### Demuxing: Symphonia

Uses `symphonia` with all codecs enabled for container probing and packet iteration. Notable choices:

- 256KB probe buffer for reliable format detection on unseekable streams
- Treats IO errors as EOF (streaming-friendly)
- Selects first track with non-null codec and known sample rate
- Wraps non-`Sync` readers in `Mutex` to satisfy symphonia's `MediaSource: Read + Send + Sync` requirement (clever workaround since the reader is only accessed from one thread)

### Resampling: Rubato

Uses `rubato::Async` (sinc interpolation) for high-quality resampling to 16kHz:

```rust
Async::<f32>::new_sinc(
    ratio,
    2.0,  // max relative ratio change
    &SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    },
    2048,  // input chunk size (latency/throughput tradeoff)
    1,     // mono
    FixedAsync::Input,
)
```

Fast path: if source is already 16kHz, skip resampling entirely.

The pipeline is allocation-conscious -- reuses buffers for resampler I/O, drains in fixed blocks, flushes remainder with zero-padding at end of stream.

### Downmixing

Simple equal-weight channel averaging. No fancy matrix -- just `sum / num_channels`.

## VAD (whisper-rs built-in Silero VAD)

Uses whisper.cpp's built-in VAD via `WhisperVadContext` (Silero models). Key design:

### VadPolicy

```rust
pub const DEFAULT_VAD_POLICY: VadPolicy = VadPolicy {
    threshold: 0.5,
    pre_pad_ms: 250,
    post_pad_ms: 250,
    min_speech_ms: 250,
    gap_merge_ms: 300,
    non_speech_gain: 0.0,  // mute non-speech
};
```

### In-place gain approach (interesting pattern)

Rather than extracting speech segments (which would break timeline alignment), VAD **attenuates non-speech regions in-place**. With `non_speech_gain: 0.0`, it zeros out silence while preserving buffer length and timestamps. This is a smart design -- downstream Whisper still sees the right timing.

```rust
fn apply_non_speech_gain_in_place(samples: &mut [f32], ranges: &[(usize, usize)], gain: f32) {
    // scale everything outside speech ranges by gain (0.0 = mute)
}
```

### Streaming VAD (VadStream)

The streaming adapter windows audio in 2-second chunks with a holdback tail (sized to max of pre_pad, post_pad, gap_merge). The holdback ensures VAD padding decisions at chunk boundaries don't lose context.

Flow: `push(chunk)` -> buffer -> process 2s windows with holdback overlap -> `peek_chunk/consume_chunk` on output side.

The `VadStreamReceiver` wraps a `Receiver<Vec<f32>>` and the `VadStream`, presenting the same `recv()` interface. The transcription loop doesn't know or care whether VAD is enabled.

### Per-request VAD initialization

VAD context is created fresh per transcription because `whisper-rs` VAD types aren't `Send`/`Sync`. The code explicitly notes this as a pragmatic choice with a comment about pooling later.

## Whisper Backend

### Incremental Transcription (BufferedSegmentTranscriber)

This is the most interesting piece for a voice assistant. It accumulates audio and runs Whisper periodically:

1. Buffer decoded samples
2. Wait until buffer reaches `min_window_samples` (default 1s)
3. Run `whisper_full` on the window
4. If Whisper returns >= 2 segments, emit all but the last (the last might still be in progress)
5. Advance buffer past the last emitted segment's end timestamp
6. At end-of-stream, flush everything

**Exponential backoff** on no-progress: if Whisper keeps returning <= 1 segment, the next inference threshold doubles (up to 16x `min_window_samples`). Prevents thrashing. Max buffer cap at 30 seconds forces a flush to bound memory.

**Buffer compaction**: uses `head` index instead of `drain` for cheap advancement, compacts when head passes 1s or half the buffer.

### Whisper Configuration

```rust
FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: 1.0 });
params.set_n_threads(num_cpus::get() as i32);
params.set_no_context(true);      // no cross-segment context
params.set_single_segment(false);  // allow multiple segments per run
params.set_token_timestamps(true); // needed for incremental advancement
```

### Multi-model support

Backend can load multiple Whisper models (keyed by filename), select per-request via `Opts::model_key`. Useful for a server serving different quality tiers.

## Dependencies

| Crate | Purpose |
|-------|---------|
| `whisper-rs` 0.15 | Whisper inference + VAD (whisper.cpp bindings) |
| `symphonia` 0.5 (all features) | Media demuxing + audio decoding |
| `rubato` 1.0 | High-quality async resampling |
| `audioadapter` + `audioadapter-buffers` 2 | Buffer types for rubato |
| `hound` 3 | WAV reading (tests only) |
| `axum` 0.8 | HTTP server (optional) |
| `tokio` 1 | Async runtime for server (optional) |
| `prometheus` 0.14 | Metrics (optional) |
| `tracing` + `tracing-subscriber` | Structured JSON logging |
| `anyhow` + `thiserror` | Error handling (anyhow internally, thiserror for public `Error`) |

GPU features are passthrough to whisper-rs: `cuda`, `metal`, `hipblas`, `vulkan`, `coreml`.

Release profile: `codegen-units = 1`, `lto = true` (max optimization).

## Patterns Worth Stealing

1. **In-place VAD gain attenuation** instead of segment extraction -- preserves timeline alignment.

2. **`SamplesRx` enum** for transparent VAD interposition -- the consumer loop is identical with or without VAD.

3. **Bounded sync_channel for backpressure** between decode and inference threads. Simple, effective.

4. **Incremental Whisper with exponential backoff** -- prevents thrashing when Whisper can't make progress, while still flushing at a max buffer cap.

5. **`Backend` trait with GAT `Stream<'a>`** -- clean separation of one-shot vs streaming transcription. The lifetime ties backend, opts, and encoder together without trait objects.

6. **LockedRead wrapper** -- wraps `Read + Send` (not `Sync`) in a Mutex to satisfy symphonia's `MediaSource: Sync` requirement, since it's only accessed from one thread anyway.

7. **Emit N-1 segments** during streaming -- only emit segments when Whisper has moved past them (produced the next one). Last segment might still be in progress.

## What It Doesn't Do (relevant gaps for a voice assistant)

- No live mic capture (no cpal) -- audio must come from a `Read` source
- No wake word detection
- No TTS
- No WebSocket streaming
- VAD is Silero-based (via whisper.cpp), not a custom energy-based detector
- No real-time latency optimization (beam search with size 5 is accuracy-focused)

## Relevance to Rost

The incremental transcription pattern (`BufferedSegmentTranscriber`) is directly applicable -- it solves the "when do I run Whisper on a growing audio buffer" problem elegantly. The VAD streaming adapter (`VadStreamReceiver`) shows how to transparently interpose VAD without changing the consumer loop. The audio pipeline (symphonia + rubato) is overkill for our use case (we'll have raw PCM from cpal), but the resampling setup with rubato is worth referencing if we need to resample mic input.

The `Backend` trait design is clean and worth adopting if we want to swap between local Whisper and a remote STT service.
