# Research Summary - 15 Rust Voice/STT Projects

Consolidated findings for building Røst v2. Projects ranked by relevance.

## Tier 1: Directly Applicable Architecture

### ai-mate - Full voice assistant pipeline
The closest thing to what we're building. cpal → VAD → whisper-rs → LLM streaming → Kokoro TTS → cpal playback.

**Steal:**
- `AtomicU64` interrupt counter as cancellation token - every pipeline stage captures expected value, aborts if global counter changes. Simpler than cancellation tokens or broadcast channels.
- Bounded(1) crossbeam channels between stages - natural backpressure. TTS can't get ahead of playback.
- 300ms hangover period after playback stops before mic resumes - simple echo suppression without AEC.
- Phrase batching at sentence boundaries before sending to TTS - reduces TTS calls, more natural speech.
- Whisper warmup on 1s of silence at startup - first real transcription is fast.
- `OnceLock<WhisperContext>` for model singleton, new `WhisperState` per transcription.

**Avoid:**
- Peak-amplitude VAD (use Silero instead).
- `Arc<Mutex<VecDeque>>` for playback queue - use lock-free ring buffer.
- Linear interpolation resampling (use rubato).
- Code duplication for F32/I16/U16 sample formats.

### voicsh - Best-engineered pipeline
Production-quality voice typing with clean abstractions.

**Steal:**
- `Station<Input, Output>` trait for pipeline stages - each station in its own thread, connected by crossbeam bounded channels. Clean, testable, composable.
- Adaptive gap-shrinking chunker - required silence gap decreases as speech gets longer (400ms at 2.5s → 80ms floor at 4.5s+). Based on speech research.
- Pre-speech ring buffer (500ms) - captures soft onsets before VAD threshold is crossed.
- Post-speech padding (150ms) - prevents word-ending clipping.
- Hallucination filter as TOML data file - 76+ known Whisper hallucination phrases per language.
- Per-token probability extraction from whisper-rs for confidence scoring.
- Format negotiation cascade for cpal - try preferred format, validate callbacks fire (200ms check), fall back to native with software conversion.
- `MockClock` trait for deterministic VAD testing.

### hoover - Best audio capture + Silero VAD
Continuous transcription with the most robust audio pipeline.

**Steal:**
- `try_send` (not `send`) in cpal audio callback - never blocks the real-time audio thread. Bounded crossbeam channel(64).
- Silero VAD v5 via ONNX Runtime (`ort` crate) - 512-sample frames at 16kHz, maintains RNN hidden state between frames. Auto-downloaded from HuggingFace.
- Hallucination suppression: bracket detection `[MUSIC]`, "thank you"/"subscribe" filtering, `no_speech_prob > 0.6` segment skipping.
- `rubato` FFT-based resampling (high quality, correct approach).
- Model auto-download with `.part` file → atomic rename.
- ALSA stderr suppression via `dup2`/`dup` to `/dev/null` during device enumeration.
- Three-thread pipeline with crossbeam→tokio mpsc channel bridging.

### whisper-cpp-plus-rs - Best VAD state machine
Alternative whisper.cpp bindings with streaming and VAD built in.

**Steal:**
- VAD state machine with pre-roll buffer: `in_speech` flag, `speech_buf` accumulator, `pre_roll` sliding window, `silence_samples` counter. Handles onset detection, silence-based endpoint, max-length segmentation.
- 3-tier VAD: simple energy → Silero model → segment aggregation (merge adjacent speech into optimal chunks).
- Temperature fallback: retry transcription at increasing temps if compression ratio / log probability / no-speech probability thresholds fail.
- Push-based API: `feed_audio(&chunk)` + `process_step()` - composable with cpal output.

### scribble - Best streaming transcription
Streaming-first engine with incremental Whisper.

**Steal:**
- `BufferedSegmentTranscriber`: accumulate audio, run Whisper when buffer hits minimum window, emit all-but-last segments (last might still be in progress).
- Exponential backoff on no-progress - if Whisper keeps returning ≤1 segment, double the inference threshold (up to 16x). Prevents thrashing.
- whisper.cpp built-in Silero VAD via `WhisperVadContext` - attenuates non-speech in-place (zeros out silence, preserves timeline alignment).
- `SamplesRx` enum for transparent VAD interposition - consumer loop identical with or without VAD.
- Bounded `sync_channel(512)` between decode and inference threads.

## Tier 2: Useful Patterns

### vtx-engine - No cpal, no whisper-rs
Uses PipeWire directly and loads whisper.cpp via `libloading`.

**Steal:**
- `audio_ctx` optimization: set whisper's `audio_ctx` from the audio length, for a speedup on short audio (vtx-engine claims ~30%). vtx-engine uses `n_samples/160`, about twice what covers the audio: the unit is 20 ms encoder positions (320 samples, at most 1500), not 10 ms mel frames. Too short a context makes whisper repeat itself, so add a margin.
- `no_context = true` to prevent cross-segment hallucination contamination.
- `max_tokens = 16` cap for short dictation to prevent repetition loops.
- Repetition loop detector: find 3+ consecutive identical N-gram sequences, keep only first.
- Word-break segmentation: detect inter-word gaps (amplitude drops to 25% of rolling avg for 40-250ms) for natural pause splitting.
- Dual-mode VAD: voiced speech (-42dB, 80ms onset) vs whisper/soft speech (-52dB, 120ms onset).
- Lookback ring buffer scanning backward at -55dB threshold to find true speech start.
- Echo cancellation via `aec3` crate.

### hyprwhspr-rs - Adaptive VAD
Voice dictation for Hyprland/Wayland.

**Steal:**
- Adaptive VAD aggressiveness: tracks speech/silence volatility (transition_count / window_size), auto-adjusts between Quality → LowBitrate → Aggressive → VeryAggressive profiles.
- `earshot` crate for lightweight WebRTC-style VAD (not neural, but fast).
- **Opus causes hallucinations in Whisper/Gemini** - use FLAC or WAV, not Opus.
- Config hot-reload: poll file mtime every 500ms, apply via `tokio::sync::watch`.

### transcribe-rs - Multi-engine STT
7 backends behind one trait, pure Rust feature extraction.

**Steal:**
- `SpeechModel` trait: `&mut self` + `&[f32]` + options → `TranscriptionResult`. Clean API.
- Parakeet TDT: 20-30x realtime on int8 CPU. Potentially better than Whisper for English.
- Pure Rust mel spectrogram via `rustfft` - no C dependencies.
- Feature-gated engines - only compile what you need.

### dictr - Simplest working example
~700 lines, push-to-talk dictation.

**Steal:**
- `PIPEWIRE_NODE` env var trick for cpal device selection on PipeWire.
- `TranscribeBackend` trait for local vs API backends.
- `Debouncer` struct to suppress X11 key repeat events.

## Tier 3: Reference Only

### whispercrabs - Desktop push-to-talk GUI
- Confirms `rubato::SincFixedIn` as the standard resampling approach.
- Piper TTS via Python subprocess - fragile, avoid.
- D-Bus for external control - Linux-only, our WebSocket approach is better.

### opencrabs - Multi-channel AI agent
- Hand-written OGG page writer + raw opusic-sys FFI - interesting but we don't need OGG encoding.
- `spawn_blocking` for whisper inference - correct pattern for tokio.
- Piper TTS via Python subprocess - same fragility as whispercrabs.

### Rustant - Ambitious agent framework
- VAD hysteresis: `min_speech_frames` / `min_silence_frames` prevents flickering.
- `AudioChunk` as universal audio currency (f32, with sample_rate/channels metadata).
- Feature-gated voice deps pattern.
- Actual voice implementation is mostly stubbed.

### whisper-mcp-server - Batch STT over MCP
- `Arc<WhisperContext>` shared, `create_state()` per-request - thread-safe pattern.
- ffmpeg-free audio decoding: hound (WAV) + symphonia (MP3/FLAC/AAC) + opus/ogg crates.
- Linear interpolation resampler sufficient for speech.

### quiet-crab - Pure Rust Whisper via burn
- Cool concept: zero C/C++ deps, GPU via wgpu/Vulkan.
- Missing KV cache → O(n²) decoding, no streaming. Not usable for real-time.
- The audio pipeline (symphonia + rubato + hand-rolled mel) is solid reference code.

### whisp - Clean desktop push-to-talk
- In-memory WAV capture via `Arc<Mutex<Cursor<Vec<u8>>>>` - avoids filesystem I/O.
- Confirms linear interpolation resampling works fine for speech.

---

## Consensus Patterns (Used by 3+ Projects)

| Pattern | Used by |
|---------|---------|
| `cpal` for capture | whisp, dictr, ai-mate, voicsh, hyprwhspr-rs, whispercrabs |
| `Arc<Mutex<Vec<f32>>>` capture buffer | whisp, hyprwhspr-rs, whispercrabs, voicsh |
| `crossbeam` bounded channels | ai-mate, voicsh, hoover, scribble |
| `WhisperContext` once + `WhisperState` per-transcription | all whisper-rs users |
| `Greedy { best_of: 1 }` sampling | dictr, whisp, whispercrabs, opencrabs, whisper-mcp-server |
| `rubato` for resampling | dictr, hoover, scribble, whispercrabs, opencrabs, quiet-crab |
| `hound` for WAV I/O | most projects |
| `rodio` for playback | hyprwhspr-rs, whispercrabs, ai-mate |
| Suppress whisper.cpp log noise | voicsh, dictr, opencrabs, whispercrabs |
| `tokio::task::spawn_blocking` for inference | opencrabs, whisper-mcp-server |

## Anti-Patterns (Confirmed Across Projects)

| Anti-Pattern | Why Bad | Better |
|---|---|---|
| `Mutex` on audio callback buffer | Blocks real-time audio thread | Lock-free ring buffer (`ringbuf` crate) or `try_send` into bounded channel |
| Peak-amplitude VAD | Triggers on any loud noise | Silero VAD (neural, ONNX) or at minimum WebRTC-style (earshot) |
| Linear interpolation resampling | Aliasing, low quality | `rubato` sinc interpolation (FFT or polyphase) |
| Piper TTS via Python subprocess | Fragile venv, ~200ms overhead, Python dependency | Native ONNX inference or direct C API binding |
| Shell out to `arecord`/`afrecord` | No streaming, temp file overhead | `cpal` direct capture |
| STT-based wake word detection | Runs full Whisper on every chunk | Dedicated lightweight model (openWakeWord ONNX) |

## Recommended Stack for Røst v2

Based on the research, the optimal combination:

| Component | Source | Rationale |
|-----------|--------|-----------|
| Audio capture | `cpal` + `try_send` into bounded crossbeam channel (hoover pattern) | Lock-free, real-time safe |
| Resampling | `rubato` FFT/sinc (hoover/scribble pattern) | High quality, proven |
| Wake word | openWakeWord ONNX models via `ort` | Lightweight, custom trainable |
| VAD | Silero VAD v5 via `ort` (hoover) OR whisper-rs built-in (scribble) | Neural, accurate |
| STT | `whisper-rs` with nb-whisper GGML + `openblas` | Norwegian dialect, CPU-optimized |
| STT optimization | `audio_ctx` for short audio (vtx-engine), hallucination filtering (voicsh/hoover) | 30% speedup, clean output |
| Pipeline | Bounded crossbeam channels between stages (ai-mate/voicsh) | Backpressure, testable |
| Cancellation | `AtomicU64` interrupt counter (ai-mate) | Simple, zero-cost propagation |
| Claude | `claude -p` subprocess (Røst v1 pattern) | Pro/Max subscription compatible |
| TTS | Piper via native ONNX (NOT Python subprocess) or Kokoro via `kokoro-micro` | No Python dependency |
| Playback | `rodio` | Simple, cross-platform |
| Echo suppression | Hangover period (ai-mate) + mute wake word during playback | Simple, effective |
