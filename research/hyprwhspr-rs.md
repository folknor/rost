# hyprwhspr-rs Research Notes

Source: https://github.com/better-slop/hyprwhspr-rs (v0.3.23)
Rust edition 2021, MIT license. Published on crates.io with Nix packaging.

## What It Does

Voice dictation tool for Hyprland (Wayland compositor). Press/hold a keyboard shortcut, speak, release -- transcribed text gets pasted into whatever app has focus. Runs as a systemd user service with Waybar status integration.

**What's cool:**
- Full desktop integration: reads `/dev/input/event*` directly via evdev for global shortcuts, talks to Hyprland via its Unix IPC socket for pasting, uses udev for hotplug device detection
- Four transcription backends (local whisper.cpp CLI, Groq API, Gemini API, NVIDIA Parakeet ONNX) swappable via config with hot reload
- Adaptive VAD that adjusts aggressiveness based on speech/silence volatility
- Extremely thorough text injection pipeline with word overrides, smart clipboard paste routing per-application, Hyprland IPC + wl-clipboard + wrtype + enigo fallback chain

## Architecture Overview

```
evdev shortcuts --> mpsc channel --> app.rs state machine
                                         |
                               cpal capture (16kHz mono)
                                         |
                              [optional] earshot VAD trim
                                         |
                              TranscriptionBackend::transcribe()
                                  /    |    \       \
                          whisper  groq  gemini  parakeet
                            (CLI)  (API)  (API)   (ONNX)
                                         |
                              TextInjector (clipboard + paste)
                                  /    |    \       \
                          hyprland  wl-clipboard  wrtype  enigo
                           (IPC)    (wayland)     (vkbd)  (xdg)
```

Key modules: `audio/`, `input/`, `transcription/`, `whisper/`, `app.rs`, `config.rs`

## Audio Capture (cpal)

File: `src/audio/capture.rs`

Uses `cpal 0.15` with a straightforward approach:
- Requests 16kHz mono f32 (what whisper wants)
- `AudioCapture` creates a `RecordingSession` that owns the cpal `Stream`
- Samples accumulate in `Arc<Mutex<Vec<f32>>>` from the input callback
- Has a `SampleRateTracker` that measures actual sample rate from cpal timestamps (doesn't trust the requested rate)
- Device fallback chain: preferred index -> system default -> first available
- Hotplug: udev monitor watches `/dev/input/event*` for add/remove/change events

```rust
// The capture callback is dead simple
move |data: &[f32], info: &InputCallbackInfo| {
    if let Ok(mut tracker) = tracker_clone.lock() {
        tracker.update(data.len(), info);
    }
    if let Ok(mut buffer) = audio_data_clone.lock() {
        buffer.extend_from_slice(data);
    }
}
```

**Resampling** is done in `app.rs` with linear interpolation when needed (e.g., device delivers 48kHz but VAD/whisper want 16kHz). No fancy resampler crate -- just `left + (right - left) * frac`.

## VAD (earshot crate)

File: `src/audio/vad.rs`

Uses `earshot 0.1` -- a lightweight WebRTC-style VAD (not neural network based). Operates on 30ms frames of i16 PCM.

**Adaptive aggressiveness** is the interesting pattern here:
1. Tracks a sliding window of speech/silence decisions
2. Computes "volatility" = transition_count / window_size
3. If volatility > threshold, bumps to more aggressive profile (Quality -> LowBitrate -> Aggressive -> VeryAggressive)
4. If volatility < lower threshold, relaxes back (but never below configured base)
5. Profile switch resets the detector and clears history

```rust
fn adjust_profile(&mut self, volatility: f32) {
    if volatility > self.settings.volatility_increase_threshold {
        if let Some(next) = self.current_profile.more_aggressive() {
            self.set_profile(next);
        }
    } else if volatility < self.settings.volatility_decrease_threshold {
        if let Some(prev) = self.current_profile.less_aggressive() {
            if prev.rank() >= self.settings.base_profile.rank() {
                self.set_profile(prev);
            }
        }
    }
}
```

The VAD trimmer maintains:
- `pre_roll` buffer (VecDeque of frames kept before speech onset)
- `post_roll` padding after speech ends
- `pending_silence` queue to handle gaps within speech
- Minimum speech duration filter (drops very short bursts)

**Two VAD layers available:**
1. `fast_vad` (earshot) -- runs client-side before any backend, trims silence from the audio buffer
2. `whisper_cpp.vad` (Silero via whisper-cli `--vad` flag) -- runs inside whisper.cpp itself
3. They're mutually exclusive when both configured for whisper_cpp backend

## Audio Feedback (rodio)

File: `src/audio/feedback.rs`

Uses `rodio 0.17` for start/stop audio cues. Plays OGG files in a spawned thread to avoid blocking the async runtime. Very simple -- `OutputStream::try_default()` + `Sink` + `Decoder`.

## Transcription Backends

### whisper.cpp (CLI shelling out)

File: `src/whisper/manager.rs`

Does NOT use whisper-rs (the Rust bindings). Instead shells out to `whisper-cli` binary:
- Saves f32 PCM to WAV (hand-written WAV header, no crate)
- Runs `whisper-cli -m <model> -f <audio.wav> --output-txt --no-timestamps ...`
- Reads the `.txt` output file, falls back to stdout
- Tries multiple binary paths in order (managed local build, PATH, fallbacks)
- GPU detection via `nvidia-smi` / `rocm-smi` existence check

### Groq (API)

File: `src/transcription/groq.rs`

- Encodes audio to FLAC via ffmpeg subprocess (pipes, not temp files)
- Sends multipart form to Groq's OpenAI-compatible endpoint
- Exponential backoff retry (500ms * 2^attempt)

### Audio encoding

File: `src/transcription/audio.rs`

FLAC encoding via ffmpeg subprocess with pipe I/O:
```
ffmpeg -f f32le -ar 16000 -ac 1 -i pipe:0 -compression_level 12 -f flac pipe:1
```
Comment notes that Opus causes hallucinations in both Groq Whisper and Gemini -- FLAC is lossless and ~40-60% smaller than WAV.

### Parakeet (NVIDIA ONNX, optional feature)

Uses `parakeet-rs 0.2.7` behind a cargo feature flag. Local ONNX inference.

## Global Shortcuts (evdev + udev)

File: `src/input/shortcuts.rs`

- Reads raw input events from `/dev/input/event*` via `evdev 0.12`
- Monitors for hotplug via `udev 0.9.3` with fallback to periodic rescan
- Parses shortcut strings like "SUPER+ALT+D" into `HashSet<Key>`
- Runs in a dedicated OS thread (not tokio) with 10ms poll sleep
- Two modes: Press (toggle) and Hold (start on press, stop on release)
- Sends events over `tokio::sync::mpsc` channel to the async app loop

**Keyboard detection heuristic:** device must support KEY_A + KEY_S + KEY_D.

## Text Injection

File: `src/input/injector.rs`

Multi-strategy paste into the active window:

1. Copy text to clipboard via `wl-clipboard-rs` (Wayland native) with `arboard` fallback
2. Detect active window class via Hyprland IPC (`activewindow` query on Unix socket)
3. Choose paste method per-app:
   - Most apps: Ctrl+V via Hyprland `dispatch sendshortcut`
   - Terminals (Alacritty, kitty, ghostty, etc.): Ctrl+Shift+V
   - Some apps: Shift+Insert
   - Fallback: `wrtype` (Wayland virtual keyboard) or `enigo` (simulated keypress)
4. Extensive word override system with ~200 built-in mappings (spoken words to symbols/code)

## Config System

File: `src/config.rs`

- JSONC format (comments allowed) via `jsonc-parser`
- Hot reload: polls file mtime+size every 500ms, applies changes via `tokio::sync::watch`
- Skips config refresh while recording or processing
- Legacy config migration (flat fields -> nested `transcription` block)
- XDG directory conventions via `directories` crate

## Dependencies Worth Noting

| Crate | Purpose | Notes |
|-------|---------|-------|
| `cpal 0.15` | Audio capture | Cross-platform, used for input only |
| `rodio 0.17` | Audio playback | Only for feedback sounds |
| `earshot 0.1` | WebRTC VAD | Lightweight, frame-based, not ML |
| `evdev 0.12` | Raw keyboard input | Linux-only, needs `input` group |
| `udev 0.9.3` | Device hotplug | Linux-only, needs `libudev-dev` |
| `arboard 3` | Clipboard (fallback) | With `wayland-data-control` feature |
| `wl-clipboard-rs 0.9` | Clipboard (primary) | Native Wayland |
| `wrtype 0.1` | Virtual keyboard | Wayland protocol |
| `enigo 0.2` | Key simulation | Fallback for paste |
| `parakeet-rs 0.2.7` | NVIDIA ASR | Optional, behind feature flag |
| `reqwest 0.12` | HTTP client | For Groq/Gemini APIs |

## Takeaways for Rost

**Reuse directly:**
- The `earshot` VAD pattern with adaptive aggressiveness is clever and lightweight
- FLAC encoding via ffmpeg pipes is a good pattern for API backends (Opus hallucination note is valuable)
- `cpal` capture with `Arc<Mutex<Vec<f32>>>` accumulation is the standard approach

**Consider differently:**
- They shell out to `whisper-cli` rather than using `whisper-rs` bindings. For a daemon like rost that processes continuously, in-process inference would avoid startup overhead. But CLI approach is simpler and lets GPU memory be freed between invocations.
- The evdev shortcut system is Linux/Hyprland-specific. Rost uses phone-based triggering instead.
- No wake word detection -- entirely shortcut-triggered. Rost could benefit from a lightweight wake word detector.
- No streaming/real-time transcription -- records entire utterance then processes. For a conversational assistant, streaming would reduce perceived latency.
- Their WAV file writing is hand-rolled (44-byte header + i16 samples). Works but a crate like `hound` would be cleaner.
- Linear interpolation resampling is adequate for speech but a proper resampler (e.g., `rubato`) would be better for edge cases.

**Architecture patterns:**
- State machine in `app.rs` with `recording_session: Option<RecordingSession>` to track state
- Clean separation: audio capture knows nothing about transcription, transcription knows nothing about injection
- Config hot-reload via watch channel is a nice pattern
- Benchmark/metrics recording throughout the pipeline for performance visibility
