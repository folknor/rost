# vtx-engine Research Notes

**Repo**: https://github.com/keathmilligan/vtx-engine
**Version**: 0.2.0 (Rust workspace, edition 2021)
**License**: MIT

## What It Is

A reusable Rust library for voice processing and transcription. It bundles platform-native audio capture, real-time VAD, audio visualization (waveform/spectrogram/speech metrics), and whisper.cpp transcription into one composable package. Ships as a crate on crates.io. Comes with a Tauri demo app and a TypeScript visualization library.

## What's Cool / Unique

1. **No `whisper-rs` or `cpal`** -- uses raw `libloading` FFI to whisper.cpp and platform-native audio APIs directly (WASAPI, CoreAudio, PipeWire). Zero abstraction layers for audio capture.

2. **Dynamic whisper.cpp loading** -- the build script downloads prebuilt whisper.cpp binaries (or builds from source on Linux) and the library dynamically loads them at runtime via `libloading`. This lets it try CUDA DLLs first, then fall back to CPU, at runtime without recompilation.

3. **Dual-mode VAD** -- detects both voiced speech (-42dB threshold, 80ms onset) and whisper/soft speech (-52dB threshold, 120ms onset) with separate spectral feature configs. Not a neural VAD -- uses amplitude (RMS in dB), zero-crossing rate, and spectral centroid.

4. **Lookback ring buffer** -- when speech is confirmed after onset delay, it retroactively captures the audio from before onset was triggered, scanning backward through a ring buffer at a more sensitive threshold (-55dB).

5. **Hallucination mitigation** -- two-layer approach: whisper parameter tuning (`no_context=true`, entropy/logprob thresholds, `suppress_nst`) plus post-processing that detects and removes repetition loops (3+ consecutive repeated phrases).

6. **Echo cancellation** built-in via the `aec3` crate (AEC3 algorithm) -- when capturing mic + system audio, it feeds system audio to the AEC reference path, then processes mic through AEC before mixing or passing through.

7. **Word-break segmentation** -- during active speech, detects inter-word gaps (amplitude drops to 25% of rolling average for 40-250ms) and uses them to split long utterances at natural boundaries rather than arbitrary time cuts.

## Architecture

```
EngineBuilder -> AudioEngine + broadcast::Receiver<EngineEvent>
                      |
          +-----------+-----------+
          |           |           |
   PlatformBackend  SpeechDetector  TranscriptionQueue
   (PipeWire/       (processor.rs)  (worker thread)
    WASAPI/                |              |
    CoreAudio)       TranscribeState   Transcriber
                     (ring buffer,     (whisper_ffi)
                      segmentation)
```

- **Event-driven**: All output goes through `tokio::sync::broadcast` channel as `EngineEvent` variants (TranscriptionComplete, SpeechStarted/Ended, VisualizationData, etc.)
- **Thread model**: PipeWire runs in its own thread, transcription has a dedicated worker thread that polls a `VecDeque` queue, the audio processing loop polls the backend via `try_recv()`.
- **Two profiles**: `Dictation` (short bursts, 4s max segment, word-break splitting, BaseEn model) and `Transcription` (long-form, 15s max segment, no word-break splitting, MediumEn model).

## Audio Capture (No cpal!)

Uses platform-native APIs directly:

- **Linux**: `pipewire` crate (0.8) -- creates capture streams, handles device enumeration via registry listener, processes in PipeWire's main loop thread
- **Windows**: `windows` crate (0.58) with WASAPI features
- **macOS**: `coreaudio-rs` (0.11) + `screencapturekit-sys` (0.2) for system audio

The `AudioBackend` trait is minimal:
```rust
pub trait AudioBackend: Send + Sync {
    fn sample_rate(&self) -> u32;
    fn list_input_devices(&self) -> Vec<AudioDevice>;
    fn list_system_devices(&self) -> Vec<AudioDevice>;
    fn start_capture_sources(&self, source1_id: Option<String>, source2_id: Option<String>) -> Result<(), String>;
    fn stop_capture(&self) -> Result<(), String>;
    fn try_recv(&self) -> Option<AudioData>;
    fn set_aec_enabled(&self, enabled: bool);
    fn set_recording_mode(&self, mode: RecordingMode);
}
```

PipeWire backend uses `mpsc` channels to send audio from the PW thread to the engine, and commands from the engine to the PW thread. Audio format is f32 native, resampled to 16kHz mono for Whisper.

## Whisper Integration (Dynamic FFI, not whisper-rs)

The `whisper_ffi` module is a hand-rolled dynamic FFI layer:

- Uses `libloading::Library` to load `libwhisper.so` / `whisper.dll` / `libwhisper.dylib` at runtime
- Separately loads `libggml.so` / `ggml.dll` to register GPU backends before loading whisper
- Stores library handle + function pointers in `OnceLock<Option<WhisperLibrary>>`
- Mirrors the full `whisper_full_params` C struct in Rust (`#[repr(C)]`)
- On Windows, manages DLL search paths via `AddDllDirectory` for CUDA dependency chain

The `build.rs` handles getting the native libraries:
- **Windows**: Downloads prebuilt CUDA + CPU DLLs from whisper.cpp GitHub releases, puts them in `cuda/` and `cpu/` subdirs for runtime fallback
- **macOS**: Downloads Metal-enabled xcframework from releases
- **Linux**: Clones whisper.cpp and builds from source with CMake (optionally with `-DGGML_CUDA=ON`)

Key whisper parameter configs worth noting:

```rust
// For short audio (real-time dictation):
params.no_context = true;        // Don't carry context between segments
params.single_segment = true;    // One segment output for speed
params.duration_ms = duration_ms + 100;  // Limit to actual speech length
params.entropy_thold = 0.0;      // Disable entropy filter for short audio
params.max_tokens = 16;          // Cap tokens to prevent loops
// Optimize mel context: audio_ctx = n_samples/160, capped at 1500
let mel_frames = (n_samples / 160 + 1).min(1500) as c_int;
params.audio_ctx = mel_frames;   // ~30% speedup for short audio

// For long-form transcription:
params.no_context = true;        // Still disable cross-segment context
params.entropy_thold = 2.4;      // Filter uncertain outputs
params.logprob_thold = -0.8;     // Filter low-probability sequences
params.no_speech_thold = 0.6;    // Better silence detection
params.suppress_nst = true;      // Suppress non-speech tokens
```

## VAD Implementation (processor.rs)

Not neural -- uses classical signal processing features computed per frame:

- **RMS amplitude in dB**: Primary detection signal
- **Zero-crossing rate (ZCR)**: Normalized crossings per sample (0.0-0.5)
- **Spectral centroid**: Estimated via first-difference approximation (no FFT needed for this)
- **Transient rejection**: High ZCR (>0.45) + high centroid (>6500Hz) = transient, not speech

State machine:
1. Frame exceeds threshold -> enter "pending" state
2. Stay above threshold for onset duration (80ms voiced / 120ms whisper) -> confirm speech, scan lookback buffer
3. Fall below threshold -> start hold timer (200ms)
4. Hold timer expires -> emit speech-ended

The lookback ring buffer (200ms at sample rate) captures the true start of speech:
```rust
// Scan backward through ring buffer at -55dB threshold
// Find first chunk above threshold, add 20ms margin
let margin_samples = (self.sample_rate as usize * 20) / 1000;
let threshold_linear = 10.0f32.powf(self.lookback_threshold_db / 20.0);
```

Word break detection runs in parallel: tracks rolling average amplitude during speech, detects when it drops to 25% of average for 40-250ms.

## Transcription Pipeline

```
Audio capture -> mono conversion -> 16kHz resample -> ring buffer
                                                          |
Speech detected (VAD) -> extract segment from ring buffer -> save WAV
                                                          |
                                              TranscriptionQueue (VecDeque, max 10)
                                                          |
                                              Worker thread: process_recorded_audio()
                                                          |
                                              Transcriber::transcribe()
                                                          |
                                              Post-process: remove_repetition_loops()
                                                          |
                                              Broadcast: EngineEvent::TranscriptionComplete
```

The `TranscribeState` manages a `SegmentRingBuffer` (30s at 48kHz stereo = 2.88M samples) for continuous capture, and handles segment extraction on speech-end or word-break boundaries.

Also supports:
- `transcribe_audio_stream()` -- feed raw f32 PCM via `mpsc` channel, get timestamped segments back
- `transcribe_audio_file()` -- playback a file through the engine pipeline
- Manual recording mode (up to 30 min)

## Key Dependencies

| Crate | Purpose |
|---|---|
| `libloading` 0.8 | Dynamic whisper.cpp FFI |
| `pipewire` 0.8 | Linux audio capture |
| `coreaudio-rs` 0.11 | macOS audio capture |
| `windows` 0.58 | Windows WASAPI |
| `aec3` 0.1 | Echo cancellation (all platforms) |
| `rustfft` 6.2 | Spectrogram FFT |
| `hound` 3.5 | WAV file I/O |
| `reqwest` 0.12 | Model download |
| `tokio` 1 | Async runtime |
| `directories` 5 | Platform-appropriate cache/data paths |
| `toml` 0.8 | Config persistence |

No `cpal`, no `whisper-rs`, no `rodio`.

## Takeaways for Rost

1. **Dynamic whisper.cpp loading is clever** but complex. For our use case (Linux-only server), we could just link statically or use `whisper-rs` which wraps the same C API.

2. **The VAD approach is simple and effective** -- amplitude + onset delay + hold time + lookback buffer. No neural model needed for basic speech detection. The dual-mode (voiced vs whisper) is nice but may be overkill.

3. **Word-break segmentation** is a genuinely useful idea for real-time dictation -- splitting at natural pauses rather than fixed time windows gives much better transcription quality.

4. **Hallucination mitigation matters** -- the repetition loop detector (find consecutive identical N-gram sequences, keep only first occurrence) is a practical solution to a real whisper.cpp problem. The parameter tuning (especially `no_context=true` to prevent cross-segment contamination) is important.

5. **PipeWire direct integration** is worth studying. The `pipewire` crate API is usable: registry listener for device enumeration, stream with param_changed/process callbacks, f32 audio format negotiation.

6. **Architecture pattern**: broadcast channel for events, separate threads for audio capture and transcription, shared state via Arc<Mutex<>> / atomics. Builder pattern for configuration with profile presets.

7. **No TTS or wake word** -- this is purely a capture + STT library. We'd need to add those ourselves.

8. **The `audio_ctx` optimization** for short audio (`n_samples/160`, capped at 1500 mel frames) gives ~30% speedup -- worth stealing for our real-time use case.
