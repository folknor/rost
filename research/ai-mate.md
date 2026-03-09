# ai-mate Research Notes

**Repo**: https://github.com/DavidValin/ai-mate
**What**: Self-contained terminal voice assistant in Rust. Record -> STT -> LLM -> TTS -> Playback, all local. Cross-platform (macOS/Linux/Windows). Ships models embedded in the binary (espeak-ng-data, whisper tiny/small, kokoro TTS model+voices ~1GB total extracted on first run).

## What's Cool / Unique

- **Fully self-contained binary** -- embeds whisper models, kokoro TTS model, and espeak-ng phoneme data. Extracts to `~/.whisper-models/` and `~/.cache/k/` on first run. No Python, no external services required (ollama still needed for LLM).
- **Voice interrupt** -- if user speaks while TTS is playing, it immediately mutes playback (volume=0, clears queue), increments an interrupt counter, and starts capturing the new utterance. The interrupt counter propagates through all threads to cancel in-flight LLM streaming and TTS synthesis.
- **Push-to-talk mode** alongside continuous VAD mode.
- **Runtime voice/speed switching** via arrow keys. Voices cycle through per-language lists.
- **Kokoro TTS** (`kokoro-micro` crate) integrated natively -- 24kHz mono output, ONNX-based, supports 8 languages with multiple voices each.

## Architecture

6 threads communicating via `crossbeam-channel` bounded/unbounded channels:

```
Record --> Conversation --> TTS --> Playback
                              |
Keyboard (control)        UI (display)
```

All threads share an `AppState` via `Arc` with atomic flags for coordination:
- `interrupt_counter: AtomicU64` -- the central cancellation mechanism. Every component checks if the counter matches its "expected" value; if not, it aborts.
- `playback_active: AtomicBool` -- record thread uses this to detect if it should trigger an interrupt when user speaks.
- `recording_paused: AtomicBool` -- toggled by spacebar (or held in PTT mode).
- `processing_response: AtomicBool` -- gates playback to avoid playing stale audio.

Channels (all crossbeam):
- `tx_utt` (bounded 1): Record -> Conversation. Sends `AudioChunk` (f32 interleaved + metadata).
- `tx_tts` (bounded 1): Conversation -> TTS. Sends `(phrase: String, expected_interrupt: u64)`.
- `tx_play` (bounded 1): TTS -> Playback. Sends `AudioChunk`.
- `stop_all_tx/rx` (unbounded): Global shutdown broadcast.
- `stop_play_tx/rx` (unbounded): Stop current playback (ESC key or voice interrupt).

Bounded(1) channels create natural backpressure -- TTS won't synthesize faster than playback can consume.

## Audio Capture (cpal)

Uses `cpal 0.15`. Key patterns:

**Device selection**: `cpal::default_host()` -> `default_input_device()` / `default_output_device()`. Also does a probe stream on startup to verify mic permissions work.

**Input config selection** (`config.rs:pick_input_config`): Enumerates all supported configs, sorts by (F32 > I16 > U16, mono > stereo, closest to output sample rate), picks first. Tries to match input SR to output SR to minimize resampling.

**Recording** (`record.rs`): Three near-identical `build_input_stream` closures for F32/I16/U16 formats. The callback runs the VAD inline:

```rust
// Inside cpal input callback:
let local_peak = peak_abs(data);  // max absolute sample value
if local_peak >= vad_thresh {
    // Start/continue utterance, buffer samples
    if playback_active && !stop_sent {
        // Voice interrupt: mute playback, increment interrupt counter
        *volume = 0.0;
        interrupt_counter.fetch_add(1, Ordering::SeqCst);
    }
} else if user_speaking {
    // Still buffering, check silence duration
    if now_ms - last_voice_ms >= end_silence_ms {
        // Silence detected, emit utterance if long enough
        tx_utt.send(AudioChunk { data: audio, channels, sample_rate });
    }
}
```

**VAD approach**: Simple peak amplitude threshold (default 0.10). No spectral analysis, no webrtc-vad, no silero. Just `max(|sample|) >= threshold`. Silence timeout default 1200ms. Minimum utterance length 300ms (drops shorter). Hangover period of 300ms after playback stops before mic resumes listening (prevents echo pickup).

## whisper-rs Usage

`whisper-rs 0.15.1` with feature flags for acceleration backends (cuda, vulkan, metal, openblas, hipblas).

**Context management**: Single `WhisperContext` stored in a `OnceLock<WhisperContext>`, created once and reused. A new `WhisperState` is created per transcription call (not per-app -- this is how whisper.cpp works).

**Warmup**: On startup, runs inference on 1 second of silence to force model loading into memory:
```rust
let warmup = vec![0.0f32; 16000]; // 1s @ 16kHz
state.full(FullParams::new(SamplingStrategy::Greedy { best_of: 1 }), &warmup)?;
```

**Transcription** (`stt.rs`):
- Clamps samples to [-1, 1]
- Resamples to 16kHz if needed (linear interpolation, no libsamplerate)
- Guards against too-short audio (<1920 samples = 120ms at 16kHz)
- Uses `BeamSearch { beam_size: 5 }` (not Greedy) for production transcription
- Sets language explicitly (no auto-detect)
- Iterates segments and concatenates text

**Mono conversion** happens in the conversation thread before passing to whisper: averages all channels per frame.

## Resampling

All resampling is linear interpolation, implemented from scratch in `audio.rs`. No external resampling crate. For interleaved multi-channel audio, it de-interleaves, resamples each channel independently, then re-interleaves. Simple but not high quality.

## TTS

Two backends:

### Kokoro TTS (default, integrated)
- `kokoro-micro` crate (ONNX runtime). Model at `~/.cache/k/0.onnx`, voice data at `~/.cache/k/0.bin`.
- `espeak-rs` crate provides phonemization (needs espeak-ng-data, extracted from embedded tarball).
- Engine stored in `OnceLock<Arc<Mutex<TtsEngine>>>`. Initialized on first use or explicitly via `start_kokoro_engine()`.
- Output: mono 24kHz f32 samples. Playback thread handles resampling to device rate.
- `StreamingTts` splits text into chunks of up to 200 words, synthesizes each chunk sequentially on a spawned thread, sends `AudioChunk` to playback channel.
- Interrupt monitoring: spawns a polling thread that checks `stop_all_rx` and `interrupt_counter` every 10ms, sets an `interrupt_flag: AtomicBool` that the synthesis loop checks between chunks.
- Sanitizes output: clamps to [-1,1], replaces NaN/Inf with 0.

### OpenTTS (external Docker service)
- HTTP GET to `http://localhost:5500/api/tts?...` returns WAV (PCM16LE).
- Manually parses RIFF/WAVE header (no wav crate), reads `fmt ` and `data` chunks.
- Decodes PCM16LE to f32, resamples to output device rate.
- Normalizes peak to 0.95 to prevent clipping.
- Streams in chunks of 1024 frames to playback channel.

## Playback (cpal)

`playback.rs` uses a `VecDeque<f32>` as a ring buffer shared between the channel-receiving loop and the cpal output callback via `Arc<Mutex<...>>`. The output callback pops samples from the deque; the receiving loop pushes. Back-pressure is applied with a sleep loop when the queue exceeds 15 seconds of audio.

Channel conversion happens at enqueue time (mono->stereo duplication, multi->mono averaging).

Three output stream variants (F32/I16/U16) matching the device's preferred format.

The outer loop structure allows "resetting" the stream on interruption -- pausing, clearing queue, then resuming.

## Conversation Thread

Orchestrates the full pipeline per utterance:
1. Receives `AudioChunk` from record thread
2. Converts to mono, sends to whisper for transcription
3. Builds prompt from conversation history + new text
4. Streams LLM response token-by-token
5. `PhraseSpeaker` buffers tokens until a sentence boundary (newline or period), then sends complete phrases to TTS thread
6. Strips special characters (punctuation, code fences) before sending to TTS -- code blocks are tracked with thread-local state and skipped entirely

LLM integration (`llm.rs`): Tries multiple API endpoints with fallback (OAI chat, Ollama generate, Ollama chat, legacy completion). Streams via `reqwest` + `futures_util::StreamExt`. Parses SSE `data:` lines, handles `[DONE]` sentinel. Checks interrupt counter on every chunk.

## Key Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `cpal` | 0.15 | Cross-platform audio I/O |
| `whisper-rs` | 0.15.1 | STT via whisper.cpp bindings |
| `kokoro-micro` | 1.0.0 | Local TTS (ONNX) |
| `espeak-rs` | 0.1.9 | Phonemization for Kokoro |
| `crossbeam-channel` | 0.5 | Inter-thread communication |
| `crossterm` | 0.27 | Terminal raw mode + keyboard events |
| `reqwest` | 0.12 | HTTP client (LLM + OpenTTS) |
| `tokio` | 1 | Async runtime (LLM streaming, Kokoro init) |
| `clap` | 4 | CLI arg parsing |
| `hound` | 3 | WAV file I/O (listed but mostly manual parsing used) |
| `flate2` + `tar` | | Extracting embedded assets |

## Patterns Worth Stealing

1. **Interrupt counter as cancellation token**: Single `AtomicU64` propagates through all stages. Each stage captures the "expected" value when it starts; if the global counter changes, it aborts. Simpler than cancellation tokens or broadcast channels.

2. **Bounded(1) channels for backpressure**: Natural flow control between pipeline stages. TTS can't get ahead of playback.

3. **Hangover period**: After playback stops, gate mic input for 300ms to avoid picking up speaker echo as new input. Simple but effective echo suppression without AEC.

4. **Phrase batching**: Don't send every token to TTS. Buffer until sentence boundary (period/newline), then send complete phrases. Reduces TTS calls and produces more natural speech.

5. **Warmup inference**: Run whisper on silence at startup. First real transcription is fast.

## Weaknesses / Things to Do Differently

- **VAD is naive**: Peak amplitude threshold will trigger on any loud noise. No spectral analysis, no neural VAD (silero/webrtc). For a voice assistant, silero-vad would be much better.
- **No wake word**: Always listening (or PTT). No "hey computer" activation.
- **Massive code duplication**: `build_input_f32`, `build_input_i16`, `build_input_u16` are ~95% identical. Could use a trait or convert-then-process pattern.
- **Linear interpolation resampling**: Low quality. `rubato` crate would be better for production.
- **Mutex on audio queue**: The playback `VecDeque<f32>` behind a `Mutex` is locked by both the cpal callback (audio thread, real-time) and the channel receiver. Lock contention could cause audio glitches. A lock-free ring buffer (`ringbuf` crate) would be safer.
- **No echo cancellation**: Relies on hangover period only. If using speakers (not headphones), will pick up its own output as input.
- **Thread naming/panic handling**: Most threads are unnamed `thread::spawn`. Panics in audio callbacks would be silent.
- **Conversation history**: Appended as raw string, not structured messages. Will eventually exceed context window with no truncation.
