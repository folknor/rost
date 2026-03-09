# Hoover - Research Notes

**Repo**: https://github.com/erikh/hoover
**License**: AGPL-3.0
**Author**: Erik Hollensbe

## What It Does

Continuous, always-on audio transcription tool. Records from your microphone, transcribes via STT, writes timestamped daily markdown logs (`YYYY-MM-DD.md`). Designed for "spy on yourself for good" -- personal audio journaling with privacy controls.

### What's Cool/Unique

1. **Speaker identification with privacy filtering** -- enroll voice profiles via ECAPA-TDNN embeddings (ONNX), then `filter_unknown: true` drops any segment that doesn't match an enrolled speaker. Only YOUR voice gets transcribed.
2. **Continuous speaker profile training** -- profiles are refined with EMA (alpha=0.01) during normal operation. Only updates when confidence > 0.85 (higher than the match threshold of 0.7) to prevent drift. Saves to disk every 10 identifications.
3. **VAD-based chunking** -- uses Silero VAD v5 ONNX model to split audio at natural silence boundaries instead of fixed intervals. Falls back to force-split with overlap at max duration.
4. **Overlap deduplication** -- since audio chunks overlap (for continuity), the markdown writer strips duplicate words by comparing trailing words of the last segment with leading words of the new one.
5. **Encrypted UDP audio streaming** -- AES-256-GCM encrypted UDP with serial-number ordering, backlog buffering, and automatic firewall blocking of IPs that fail decryption.
6. **MCP server** -- exposes transcription history as MCP tools for AI assistants.

## Architecture

```
Mic -> cpal (AudioCapture)
    -> crossbeam channel (bounded, lock-free try_send in audio callback)
    -> dedicated thread: Resampler (rubato FFT) -> Chunker (VAD or fixed)
    -> tokio mpsc channel
    -> dedicated thread: STT engine + Speaker ID (parallel on same chunk)
    -> tokio mpsc channel
    -> MarkdownWriter (append to daily files)
    -> optional: git commit + push
```

Key design: **three-thread pipeline** with channels between each stage:
1. **Audio callback thread** (cpal) -- lock-free `try_send` into bounded crossbeam channel
2. **Audio pipeline thread** (std::thread) -- resamples to 16kHz mono, runs VAD, accumulates chunks, sends via `blocking_send` on tokio mpsc
3. **STT thread** (std::thread) -- runs whisper + speaker ID, sends results via tokio mpsc
4. **Main tokio task** -- receives results, writes markdown, handles shutdown

The STT engine and speaker ID model are both initialized once and reused (GPU buffers allocated upfront). The cpal -> crossbeam -> std::thread -> tokio::mpsc bridging pattern is worth noting: crossbeam for the realtime audio callback, tokio mpsc for the async main loop.

## Audio Capture (`src/audio/capture.rs`)

Uses `cpal 0.17` with a clean pattern:

```rust
// Bounded channel -- try_send in audio callback to avoid blocking
let (tx, rx) = bounded::<Vec<f32>>(64);

let stream = device.build_input_stream(
    &stream_config,
    move |data: &[f32], _info: &cpal::InputCallbackInfo| {
        let _ = tx.try_send(data.to_vec());
    },
    err_fn,
    None,
)?;
```

- Uses `try_send` (not `send`) in the audio callback -- critical for realtime audio, never blocks
- Bounded channel size of 64 provides backpressure without OOM risk
- ALSA stderr suppression via `dup2`/`dup` to `/dev/null` during device enumeration -- clever hack to silence noisy ALSA warnings

## Resampling (`src/audio/resample.rs`)

Uses `rubato 1.0` (FFT-based resampler) with `audioadapter-buffers` for the buffer interface:

```rust
Fft::new(
    source_rate as usize,
    TARGET_SAMPLE_RATE as usize, // 16000
    chunk_size,                   // 1024
    2,                            // sub_chunks
    1,                            // output channels (mono)
    FixedSync::Input,
)
```

Multi-channel to mono is done manually (average all channels) before resampling. The resampler maintains an internal buffer and processes in chunks of `frames_needed`.

## VAD (`src/audio/vad.rs`)

Wraps Silero VAD v5 ONNX model via `ort`:

- Processes 512-sample frames at 16kHz (32ms per frame)
- Maintains RNN hidden state (`[2, 1, 128]`) between frames for temporal continuity
- Prepends 64 samples of context from the previous frame
- Returns speech probability 0.0-1.0; threshold at 0.5 for speech detection
- Model auto-downloaded from HuggingFace on first use

## Chunk Accumulation (`src/audio/buffer.rs`)

Two strategies behind a `Chunker` enum:

**Fixed**: simple accumulator, splits at N seconds with configurable overlap.

**VAD-based** (`VadChunkAccumulator`): processes each 512-sample frame through VAD, splits when:
- Consecutive silence frames >= threshold (default 500ms / 32ms-per-frame ~ 16 frames) AND buffer >= min_samples (default 10s)
- OR buffer >= max_samples (default 90s) -- force-split with overlap

On silence split, VAD state is reset. On force-split, the `vad_cursor` is adjusted for the overlap region.

## STT - Whisper (`src/stt/whisper.rs`)

Uses `whisper-rs 0.15` (C++ whisper.cpp bindings):

```rust
let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5, patience: 1.0 });
params.set_temperature(0.0);          // deterministic
params.set_temperature_inc(0.2);      // fallback if quality poor
params.set_suppress_blank(true);
params.set_suppress_nst(true);        // suppress non-speech tokens
params.set_entropy_thold(2.4);
params.set_logprob_thold(-1.0);
```

Notable:
- **Hallucination filtering**: `is_hallucinated_noise()` catches brackets `[MUSIC]`, parens `(keyboard clicking)`, phantom "thank you"/"subscribe" from background noise
- **No-speech probability**: segments with `no_speech_prob > 0.6` are skipped
- **Initial prompt**: configurable domain-specific vocabulary anchoring (e.g. "Discussing Rust, Cargo, LLVM")
- **Context continuity**: `set_no_context(false)` feeds prior segment as context for the next
- Creates `WhisperState` once and reuses it across all chunks (GPU buffer reuse)

STT backends are trait-based:
```rust
pub trait SttEngine: Send {
    fn transcribe(&mut self, chunk: &AudioChunk) -> Result<Vec<TranscriptionSegment>>;
    fn name(&self) -> &str;
}
```

Three backends: Whisper (local), Vosk (local), OpenAI (remote). All always compiled in.

## Speaker Identification (`src/speaker/`)

Uses ECAPA-TDNN via ONNX Runtime (`ort 2.0.0-rc.11`):

**Feature extraction**: `mel_spec 0.3` computes 80-dim log Mel filterbank features (Kaldi-compatible: 16kHz, 25ms window, 10ms hop).

**Embedding extraction** (`src/speaker/mod.rs`):
```rust
let fbank = Fbank::new(FbankConfig::default());
let features = fbank.compute(samples);
// Auto-detect tensor rank (2 or 3) from model metadata
let input_tensor = match input_rank {
    2 => Tensor::from_array(([num_frames, num_bins], flat)),
    3 => Tensor::from_array(([1usize, num_frames, num_bins], flat)),  // WeSpeaker convention
    ...
};
```

**Identification** (`src/speaker/identify.rs`):
- Splits audio into 3-second segments (ECAPA-TDNN works best on short utterances)
- Compares each segment against all enrolled profiles via cosine similarity
- Best score across all segments determines the speaker
- Continuous training: EMA update (alpha=0.01) only when confidence > 0.85, with L2 re-normalization to keep embeddings on the unit sphere

**Enrollment** (`src/speaker/enroll.rs`):
- Records until Ctrl+C, splits into 3-second segments
- Averages all embeddings, L2-normalizes
- Custom binary serialization format (not actual bincode despite the function names)

**Model**: WeSpeaker ECAPA-TDNN 512-dim from HuggingFace, auto-downloaded.

## GPU Strategy

Feature flags control GPU at compile time:
- `cuda` (default): `whisper-rs/cuda` + `ort/cuda` + `ort/load-dynamic`
- `rocm`: `whisper-rs/hipblas` + `ort/rocm` + `ort/load-dynamic`
- `nogpu`: `ort/download-binaries` (static link)

The `load-dynamic` strategy for GPU builds is deliberate: avoids version mismatches between statically-bundled ORT and system GPU provider libraries (which cause segfaults). Runtime `dlopen` of `libonnxruntime.so` instead.

Compile-time exclusivity enforced via `compile_error!` in `lib.rs`. Runtime `gpu: bool` toggle in config for forcing CPU even with GPU-capable builds.

## Model Downloads (`src/models.rs`)

Simple but robust pattern: download to `.part` file, then atomic rename. Prevents corrupt models from interrupted downloads.

```rust
pub fn ensure_model(path: &Path, url: &str, description: &str) -> Result<()> {
    if path.exists() { return Ok(()); }
    // download to path.with_extension("onnx.part")
    // rename to path
}
```

Uses `ureq` for HTTP downloads (blocking, no tokio needed).

## Output Deduplication (`src/output/markdown.rs`)

Since chunks overlap, consecutive transcriptions may repeat text. The writer stores the last 20 trailing words and strips matching prefixes from new segments:

```rust
fn deduplicate_overlap(&self, text: &str) -> String {
    // Find longest prefix of new_words matching suffix of last_trailing_words
    for overlap_len in 1..=max_overlap {
        let trailing_suffix = &trailing[trailing.len() - overlap_len..];
        let new_prefix: Vec<String> = new_words[..overlap_len]
            .iter().map(|w| w.to_lowercase()).collect();
        if trailing_suffix == new_prefix.as_slice() {
            best_overlap = overlap_len;
        }
    }
}
```

Case-insensitive comparison. Simple but effective.

## Graceful Shutdown

The shutdown sequence in `recording.rs` is thorough:
1. Ctrl+C received via `tokio::signal::ctrl_c()`
2. Drop `AudioCapture` -- closes crossbeam channel, audio pipeline thread flushes accumulator
3. Drain remaining chunks from channel, forward to STT
4. Drop STT sender -- STT thread finishes current work and exits
5. Drain all remaining transcription results
6. Final git commit + push

No audio is lost on shutdown.

## Dependencies Summary

| Crate | Purpose |
|-------|---------|
| `cpal 0.17` | Cross-platform audio capture |
| `whisper-rs 0.15` | Local Whisper STT (whisper.cpp bindings) |
| `vosk 0.3` | Local Vosk STT |
| `ort 2.0.0-rc.11` | ONNX Runtime (VAD + speaker embeddings) |
| `mel_spec 0.3` | Mel filterbank feature extraction |
| `rubato 1.0` | FFT-based audio resampling |
| `audioadapter-buffers 2.0` | Buffer adapter for rubato |
| `crossbeam-channel 0.5` | Lock-free channels for audio callback |
| `hound 3.5` | WAV file reading (for `send` command) |
| `aes-gcm 0.10` | AES-256-GCM encryption for UDP |
| `git2 0.20` | Git operations (libgit2 bindings) |
| `rmcp 0.17` | MCP server implementation |
| `ureq 3` | HTTP downloads (blocking) |
| `tokio` | Async runtime for main loop + UDP |
| `clap 4.5` | CLI with derive macros |

## Takeaways for Rost Voice Assistant

1. **cpal + crossbeam pattern** is solid for audio capture. The `try_send` in the callback is essential. Bounded channel (64) is a good default.
2. **Silero VAD via ONNX** is lightweight and works well for speech boundary detection. Auto-download from HuggingFace is user-friendly.
3. **whisper-rs** works but needs hallucination filtering on top. The `no_speech_prob`, bracket/paren detection, and "thank you" suppression are practical.
4. **rubato** for resampling to 16kHz is the right choice for Rust.
5. **Three-thread pipeline** (audio callback -> processing -> STT) with channel bridges between sync and async worlds is a proven pattern.
6. **Speaker ID via ECAPA-TDNN ONNX** with mel_spec is a complete, working approach. The continuous EMA training with a higher threshold than matching is a nice touch.
7. **Model auto-download with .part file rename** is a simple pattern worth copying.
8. No wake word detection -- hoover is always-on. For rost, we'd need to add a wake word stage between VAD and STT.
9. No TTS -- hoover is transcription-only, output is written markdown files.
