# WhisperCrabs Research Notes

Repo: https://github.com/adolfousier/whispercrabs

Floating desktop voice-to-text and TTS app. GTK4 GUI (a draggable mic button), local-first via whisper.cpp, optional cloud STT via any OpenAI-compatible API. Piper TTS for text-to-speech. Cross-platform (Linux/macOS/Windows). D-Bus controllable for AI agent integration.

## What's interesting / unique

- **Single floating button UI** -- the entire app is a 72px round button. State is communicated purely through color (red=idle, green=recording, orange=processing, yellow=synthesizing). No window chrome. Very minimal.
- **D-Bus as API surface** -- fully controllable from CLI/scripts via GLib SimpleActions exposed over D-Bus. An AI agent can start/stop recording, switch providers, set API keys, trigger TTS. This is a clever way to make a desktop app agent-ready without an HTTP server.
- **Provider-agnostic STT** -- clean abstraction: local whisper.cpp vs any OpenAI-compatible `/v1/audio/transcriptions` endpoint. Preset system for Groq, Ollama, OpenRouter, LM Studio, plus custom. Provider choice persisted in SQLite.
- **No audio on disk** -- audio captured in-memory as `Vec<f32>`, encoded to WAV in-memory, never touches filesystem.

## Architecture

```
main.rs        -- GTK4 app setup, CLI arg parsing
ui.rs          -- All UI logic, state machine, click handlers, D-Bus actions (~2000 lines, monolithic)
audio.rs       -- Audio capture via cpal (Recorder struct)
local_stt.rs   -- whisper-rs wrapper (LocalWhisper struct)
api.rs         -- OpenAI-compatible API client (reqwest multipart)
tts.rs         -- Piper TTS wrapper (shells out to Python piper-tts)
config.rs      -- Env/.env config, preset definitions, model URLs
db.rs          -- SQLite for history + settings persistence
input.rs       -- Clipboard (arboard)
log.rs         -- Optional debug file logger
```

State machine is simple:
```
Idle -> Recording -> Processing -> Idle
Idle -> Synthesizing -> Speaking -> Idle
```

All state transitions happen on the GTK main thread. Heavy work (transcription, API calls, TTS synthesis) runs in `std::thread::spawn`, results sent back via `std::sync::mpsc::channel` polled by `glib::timeout_add_local`.

## Audio Capture (cpal)

`audio.rs` -- straightforward pattern worth reusing:

```rust
pub struct Recorder {
    samples: Arc<Mutex<Vec<f32>>>,
    stream: Option<cpal::Stream>,
    sample_rate: u32,
    channels: u16,
}
```

- Probes default input device for sample rate and channel count at construction
- `start()`: builds a cpal input stream, captures samples into `Arc<Mutex<Vec<f32>>>`
- `stop()`: drops the stream, converts multi-channel to mono by averaging, encodes as 16-bit WAV via `hound` into a `Cursor<Vec<u8>>` (in-memory)
- Handles F32, I16, and U16 sample formats from cpal

Key detail: the stream callback just does `extend_from_slice` into the mutex-guarded vec. Simple and works.

## Local STT (whisper-rs + rubato)

`local_stt.rs` -- clean whisper-rs usage:

```rust
pub struct LocalWhisper {
    ctx: WhisperContext,  // loaded once, reused
}
```

- Model loaded via `WhisperContext::new_with_params(path, WhisperContextParameters::default())`
- Each transcription creates a fresh `WhisperState` from the context
- Uses `SamplingStrategy::Greedy { best_of: 1 }` -- fastest, no beam search
- Disables all printing (progress, realtime, timestamps, special tokens)
- Results collected via `state.as_iter()` over segments

Resampling to 16kHz (whisper's expected rate) via `rubato::SincFixedIn`:
```rust
let params = SincInterpolationParameters {
    sinc_len: 256,
    f_cutoff: 0.95,
    interpolation: SincInterpolationType::Linear,
    oversampling_factor: 256,
    window: WindowFunction::BlackmanHarris2,
};
let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)?;
```

Processes in 1024-sample chunks with `process()`, handles remainder with `process_partial()`.

## TTS (Piper via Python subprocess)

Not a native Rust TTS -- shells out to Python `piper-tts` package. The Rust side:
1. Manages a Python venv at `~/.local/share/whispercrabs/models/piper/`
2. Spawns `venv/bin/piper --model {voice}.onnx --output_raw`, pipes text to stdin
3. Reads raw 16-bit PCM from stdout, converts to `Vec<i16>`
4. Playback via `rodio` (Sink + custom Source wrapping the PCM buffer)

Text cleaning before TTS (`clean_for_speech`): strips markdown bullets, decorative Unicode chars, collapse whitespace. Useful pattern for speaking LLM output.

Voice models downloaded from HuggingFace (rhasspy/piper-voices), ~63MB each.

## Audio Playback (rodio)

Notification sound embedded via `include_bytes!` and played through rodio in a spawned thread:
```rust
std::thread::spawn(|| {
    let (_stream, handle) = OutputStream::try_default()?;
    let sink = Sink::try_new(&handle)?;
    sink.append(Decoder::new(Cursor::new(NOTIFICATION_SOUND))?);
    sink.sleep_until_end();
});
```

TTS playback also uses rodio with an `AtomicBool` stop flag for cancellation.

## What's NOT here

- **No VAD** -- recording is entirely manual (click to start, click to stop). No voice activity detection.
- **No wake word** -- no always-listening mode.
- **No streaming** -- records full audio, then transcribes as a batch. No real-time streaming transcription.
- **No native TTS** -- relies on Python subprocess for Piper. Could be replaced with a native Rust TTS crate or direct ONNX inference.
- **No async audio** -- uses blocking `Arc<Mutex<Vec<f32>>>` for sample collection.

## Dependencies (Cargo.toml)

| Crate | Version | Purpose |
|-------|---------|---------|
| gtk4 | 0.9 | GUI framework |
| cpal | 0.15 | Cross-platform audio capture |
| hound | 3.5 | WAV encoding/decoding |
| whisper-rs | 0.15 | whisper.cpp Rust bindings (local STT) |
| rubato | 0.14 | Audio resampling (to 16kHz for whisper) |
| rodio | 0.19 | Audio playback (notifications, TTS) |
| reqwest | 0.12 | HTTP client for API STT |
| tokio | 1 | Async runtime (for reqwest) |
| rusqlite | 0.32 | SQLite (history + settings, bundled) |
| arboard | 3 | Clipboard access |
| dotenvy | 0.15 | .env file loading |
| serde/serde_json | 1 | JSON serialization |
| chrono | 0.4 | Timestamps |
| dirs | 6 | XDG/platform data directories |

## Takeaways for Rost

1. **cpal audio capture pattern is solid** -- `Arc<Mutex<Vec<f32>>>` with extend_from_slice in the callback is simple and works. Worth copying directly.

2. **whisper-rs API is straightforward** -- load context once, create state per transcription, greedy sampling, iterate segments. The rubato resampling boilerplate is necessary since mic sample rates vary (44.1kHz, 48kHz, etc.) but whisper needs 16kHz.

3. **We need what they don't have** -- VAD and wake word detection are the key gaps. For a voice assistant, we need always-on listening with VAD to detect speech, not manual push-to-talk.

4. **Piper TTS via subprocess is fragile** -- Python venv management from Rust is messy. Better to use a native solution (piper-rs bindings, or a different TTS engine entirely).

5. **rodio for playback is fine** -- simple API, cross-platform.

6. **D-Bus for agent control is Linux-only** -- our WebSocket approach is more portable and already works from the phone.

7. **The monolithic ui.rs (~2000 lines)** is a cautionary tale -- state management, recording logic, transcription dispatch, TTS, model downloading, D-Bus actions all in one file. Separating concerns earlier would help.
