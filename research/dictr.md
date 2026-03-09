# dictr - Research Notes

**Repo**: github.com/mwmdev/dictr
**What**: Push-to-talk voice dictation for Linux. Hold hotkey, speak, release, text gets typed into focused window.
**License**: MIT/Apache-2.0

## What's cool about it

- Single binary, fully local, no daemon/service architecture needed
- Privacy-first: audio never leaves machine (local whisper by default)
- Simple architecture: ~700 lines total across 6 modules
- Practical UX: text replacements ("slash " -> "/"), initial prompt for domain terms, min duration filter to skip accidental presses
- Dual backend: local whisper-rs or OpenAI API as fallback

## Architecture

Sync single-threaded event loop with two background threads:

```
rdev thread --[HotkeyEvent]--> main thread --> AudioRecorder.start/stop()
                                           --> TranscribeBackend.transcribe()
                                           --> output::type_text() (xdotool)

cpal callback thread --> Arc<Mutex<Vec<f32>>> shared buffer
```

No async runtime in the hot path. Tokio only exists for the API backend (`block_on()` bridge). The main loop blocks on `mpsc::recv()` waiting for hotkey events.

## Audio Capture (cpal + rubato)

**Device selection** is the most interesting part. Uses `pactl list sources` to get PipeWire/PulseAudio device names, then sets `PIPEWIRE_NODE` env var before calling `cpal::default_input_device()`. This is a clever workaround for cpal's limited device selection on PipeWire:

```rust
// audio.rs - device selection via pactl + PIPEWIRE_NODE
if let Some((pactl_name, desc, _)) = pactl_match {
    std::env::set_var("PIPEWIRE_NODE", &pactl_name);
    let dev = host.default_input_device()
        .with_context(|| format!("failed to open device '{desc}'"))?;
    (dev, desc)
}
```

**Recording flow**:
1. `start()`: clears buffer, builds cpal input stream, starts recording
2. cpal callback downmixes to mono inline: `chunk.iter().sum::<f32>() / channels as f32`
3. `stop()`: drops stream, resamples to 16kHz via `rubato::FftFixedIn`
4. Remainder samples zero-padded with proportional output truncation

**Resampling** creates a new `FftFixedIn` per recording (stateless). Processes 1024-sample chunks, zero-pads the last partial chunk.

**No VAD** - relies entirely on push-to-talk with a minimum duration threshold (default 300ms).

## Whisper Integration (whisper-rs)

Two backends behind a `TranscribeBackend` trait:

```rust
pub trait TranscribeBackend {
    fn transcribe(
        &mut self,
        audio_f32_16khz: &[f32],
        language: Option<&str>,
        initial_prompt: Option<&str>,
    ) -> Result<String>;
}
```

**LocalWhisper**: Creates `WhisperContext` once at startup, creates a new `WhisperState` per transcription. Uses `SamplingStrategy::Greedy { best_of: 1 }`. Iterates segments and concatenates text.

**ApiWhisper**: Encodes f32 audio to WAV (hound), sends as multipart POST. Creates `reqwest::Client` once (Arc internally), clones per request. Bridges async with `tokio::runtime::Runtime::block_on()`.

**Log suppression**: `whisper_rs::install_logging_hooks()` silences whisper.cpp/ggml output unless `--verbose`.

**Blank detection**: Filters out common whisper hallucinations: `(BLANK AUDIO)`, `BLANK_AUDIO`, etc.

## Hotkey System (rdev)

`rdev::listen` runs in a dedicated thread, captures all keyboard events globally (requires X11).

Key pattern: **Debouncer** struct suppresses X11 key repeat. X11 generates repeated KeyPress events when a key is held -- without debouncing, each repeat would start a new recording:

```rust
struct Debouncer {
    target_key: Key,
    is_pressed: bool,
}

impl Debouncer {
    fn handle(&mut self, event_type: EventType) -> Option<HotkeyEvent> {
        match event_type {
            EventType::KeyPress(key) if key == self.target_key => {
                if !self.is_pressed {
                    self.is_pressed = true;
                    return Some(HotkeyEvent::Pressed);
                }
            }
            // ...
        }
        None
    }
}
```

Sends `Pressed`/`Released` over `mpsc::channel` to main thread.

## Output (xdotool/xclip)

Two modes:
- **Type mode** (default): `xdotool type --clearmodifiers --delay 2 -- <text>` - simulates keystrokes
- **Paste mode** (`--paste`): writes to both clipboard and primary selection via `xclip`, then `xdotool key shift+Insert`

Paste mode is better for Unicode/accents. Dependency check at startup (`xdotool --version`, `xclip -version`).

## Status / IPC (status.rs)

Writes state string to `/tmp/dictr-status`, sends `SIGRTMIN+11` to i3blocks for status bar updates. Registers SIGINT/SIGTERM cleanup handler via raw `libc::signal` to remove the status file on exit.

## Dependencies

| Crate | Version | Role |
|-------|---------|------|
| whisper-rs | 0.14 | Local STT (wraps whisper.cpp) |
| cpal | 0.15 | Cross-platform audio input |
| rubato | 0.16 | FFT-based resampling to 16kHz |
| rdev | 0.5 | Global hotkey listener (X11) |
| hound | 3.5 | WAV encoding for API uploads |
| reqwest | 0.12 | HTTP client for API backend |
| tokio | 1 | Async runtime (API backend only) |
| clap | 4 | CLI argument parsing |
| serde + toml | 1 / 0.8 | Config file parsing |
| anyhow | 1 | Error handling |
| libc | 0.2 | Signal handling for cleanup |

CUDA support is a cargo feature flag: `cuda = ["whisper-rs/cuda"]`

## Takeaways for rost

1. **cpal + rubato is the standard Rust audio capture stack**. Works well. The `PIPEWIRE_NODE` trick for device selection is worth remembering.
2. **whisper-rs API is simple**: create context once, create state per transcription, set params, call `full()`, iterate segments. Greedy sampling with best_of=1 is fastest.
3. **No VAD needed if you have push-to-talk**. The min-duration filter (300ms) handles accidental presses cheaply.
4. **Sync main loop is fine for dictation**. Transcription blocks, but that's acceptable when user is waiting. No need for async complexity.
5. **rdev for global hotkeys works but requires X11**. Wayland would need a different approach.
6. **The TranscribeBackend trait** is a clean abstraction -- easy to add new backends (e.g., local Whisper vs API vs future models).
7. **Text replacements** are a practical feature for voice-to-code. "slash" -> "/", "new line" -> "\n" etc.
8. **Missing from dictr that rost needs**: VAD (for hands-free), wake word detection, TTS, WebSocket streaming, continuous listening mode.
