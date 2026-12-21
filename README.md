# Røst v2

Voice-to-keystrokes dictation: wake word → Norwegian STT → `ydotool` types into the focused window.

Single Rust binary. CPU-only (no CUDA). Runs on a desktop (5900X, 32GB RAM).

Built with LLMs. See [LLM.md](LLM.md).


## How it works

```
mic → wake word (ONNX) → VAD (Silero) → STT (nb-whisper) → ydotool type → focused window
```

1. Listens for "Hey Jarvis" wake word via openWakeWord ONNX models
2. Captures speech until Silero VAD detects silence, or a **submit word** is spoken. If nobody speaks, it goes back to waiting
3. Transcribes Norwegian speech with nb-whisper (normalizes dialects to Bokmål)
4. Types the transcription into whatever window currently has focus, via `ydotool`

A **cancel word** can discard captured speech mid-sentence and return to idle.

A dictation can last up to 5 minutes. Whisper hears at most 30 seconds at a time, so a longer one is cut, at a pause if there is one, and transcribed while you speak. Nothing is typed before the dictation is over. If part of it could not be transcribed, `[...]` is typed in its place.

If the microphone disappears, røst types what it heard until then and keeps trying to open the microphone again.

## Requirements

- Linux with PulseAudio, or PipeWire with `pipewire-pulse`. røst talks to the sound server over its socket and links no sound library
- `/dev/uinput` available
- `ydotool` and a running `ydotoold` daemon
- User must have permission to write to `/dev/uinput` (typically by being in the `input` group)

Note: `ydotool` does not respect your keyboard layout; it sends raw keycodes as if from a US layout. Norwegian characters work because `ydotool type` falls back to Unicode keysym injection, but layout-sensitive shortcuts will not be sent correctly.

## Building

```bash
# System dependencies (Ubuntu/Debian)
sudo apt install ydotool

# Build
cargo build --release -p rost
```

Without `-p rost`, cargo also builds the benchmarks. They compare røst's speech-to-text engine with whisper.cpp, so they need a C++ compiler, cmake, libclang and `libopenblas-dev`.

## Models

Download these before running:

```bash
mkdir -p models/{stt,wake_word,vad}

# STT - nb-whisper-small q5_0 (~200MB)
wget -O models/stt/nb-whisper-small-q5_0.bin \
  https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model-q5_0.bin

# Wake word - openWakeWord base models (required for all wake words)
wget -P models/wake_word/ \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx

# Wake word - classifier (pick one or more)
wget -P models/wake_word/ \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx

# VAD - Silero VAD v6.2.1 (5.0 to 6.3 work; openWakeWord's copy is v4 and does not)
wget -O models/vad/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx
```

openWakeWord's pretrained wake words, `hey_jarvis_v0.1.onnx` among them, are under the
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license: not for commercial
use. Its two base models are its own versions of a mel transform and of Google's `speech_embedding`;
their license is not settled here.

Other nb-whisper models (larger = more accurate, slower):

| Model | Size | URL |
|-------|------|-----|
| nb-whisper-small q5_0 | ~200MB | `NbAiLab/nb-whisper-small/ggml-model-q5_0.bin` |
| nb-whisper-medium q5_0 | ~500MB | `NbAiLab/nb-whisper-medium/ggml-model-q5_0.bin` |
| nb-whisper-large q5_0 | ~1.1GB | `NbAiLab/nb-whisper-large/ggml-model-q5_0.bin` |

The file must be in whisper.cpp's GGML format, as q5_0 or without quantization. Other quantizations do not load.

røst reads the ONNX files at startup and runs the networks in Rust. Use the two base files above.
For another word, put its `.onnx` file in `models/wake_word` and set `model` to its name without the extension.
The loader supports the two hidden layers with layer normalization used by the
[community collection](https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en/)
and the extra verifier in Hey Jarvis. Check each model's license separately.

## Configuration

All configuration is in `config.toml`. Run with `cargo run` from the project directory.
Subcommands read the sections they use. For example, `transcribe` only needs
`[stt]`, and `enroll` needs `[audio]` and uses model path defaults when
`[wake_word]` or `[vad]` is absent. Enrollment uses its own fixed VAD timings.

### Audio devices

```toml
[audio]
input_device = "default"   # microphone
output_device = "default"  # speaker (used only for the optional wake sound)
```

Set to `"default"` to use the sound server's default, or the internal name of a device, or a **substring** of its name or description. Run `brokkr run -- devices` to list microphones and speakers. If several match, the first is used and a warning names them all. A microphone that records what the speakers play (a "Monitor of") is never used, also not as the default.

The sound server converts the audio to what røst needs (16 kHz mono). When the microphone is lost, or the audio is interrupted for another reason, røst types what it heard, opens the microphone again as soon as it can, and logs why.

### Wake sound (optional)

```toml
[audio]
wake_sound = "/path/to/wake.wav"   # played when wake word is detected
sound_volume = 1.0
```

Supported formats: WAV, MP3, OGG (Vorbis), FLAC, MP4/AAC. Files are decoded at startup and held in memory. A clip can contain up to 10 seconds of audio and 1,920,000 sample frames.

The wake sound plays **non-blocking** so it doesn't delay speech capture.
A named `output_device` is selected at startup. If it disappears, playback
can resume when that sink returns. With `output_device = "default"`, each
sound uses the server's current default.

Configuration tables reject unknown keys. Sound volume and explicit word
thresholds must be between 0 and 1 inclusive.

### Wake word

```toml
[wake_word]
model = "hey_jarvis_v0.1"
threshold = 0.5
models_dir = "./models/wake_word"
```

For each wake, submit or cancel classifier, a JSON file beside the ONNX file can
set its confidence cutoff. For example, place `hey_jarvis.json` beside
`hey_jarvis.onnx` with `{"probability_cutoff": 0.65}`. The cutoff must be between
0 and 1 inclusive. Røst warns when this cutoff differs from an explicitly
configured threshold. If the file or cutoff is absent, røst uses the configured
threshold, defaulting to 0.5.
Lower confidence cutoffs trigger more readily. The ONNX classifier defines its
input window.

### End of speech

```toml
[vad]
model_path = "./models/vad/silero_vad.onnx"
speech_threshold = 0.5
silence_duration_ms = 2000     # a dictation ends after this much silence
min_speech_duration_ms = 250   # anything shorter does not count as speech
no_speech_timeout_ms = 5000    # stop listening if nobody has spoken by then
```

VAD durations must be positive. Omitting `silence_duration_ms` uses 2000 ms.

### Submit word (optional)

Detected during listening to immediately submit speech to STT, skipping the silence timeout:

```toml
[submit_word]
model = "thank_you"
threshold = 0.5
models_dir = "./models/wake_word"
```

Pause briefly (about 0.3 s) before the submit word, so that it is not typed along with the text. Whatever you say after the last such pause is taken to be the submit word, if it began less than 2 s before the word was recognized. Without a pause røst cannot tell where the word begins, and types it too.

### Cancel word (optional)

Detected during listening to discard captured speech and return to idle:

```toml
[cancel_word]
model = "never_mind"
threshold = 0.5
models_dir = "./models/wake_word"
```

### Custom word enrollment

Enrollment files before format version 5 must be recorded again. Detection
requires the same mel and embedding ONNX files used for enrollment. Copies
of the original files work from any directory.

Instead of training an openWakeWord classifier (requires Python + PyTorch), you can enroll custom words by recording a few samples. This uses DTW on the same neural embeddings the wake word detector already extracts - no training needed.

**Enroll a word** (records 5 samples by default):

```bash
brokkr run -- enroll --name submit --samples 5
```

Press Enter, then say the word. VAD detects when you stop speaking. At least two
usable takes are required. Røst measures each take's distance to its closest
other take, adds 0.05 to the highest distance and caps the cutoff at 2. The
embeddings, cutoff and model fingerprints are saved in a private directory at
`$XDG_DATA_HOME/rost/enrollments/submit.json`, defaulting to
`~/.local/share/rost/enrollments/submit.json`. If the new file is absent,
`detect` can still read an existing `enrollments/submit.json` in the current
directory. Enrollment prompts and progress go to stderr. The final saved
enrollment report goes to stdout.

**Test detection** in real time:

```bash
brokkr run -- detect --name submit --verbose
```

Detection uses the saved cutoff. Use `--verbose` to compare DTW distances for
fresh takes and unrelated speech on stderr. Detections go to stdout. Use
`--threshold` to override the cutoff for that run with a finite value from 0
to 2. Higher DTW cutoffs accept more matches. Enrolled templates are used
by `detect`. Live dictation uses ONNX classifiers.

**Tips:**
- Record in the same environment you'll use (same mic, same room)
- Speak naturally - vary your pace slightly across samples
- Start with `--verbose` to observe distance values
- 5 samples is usually enough; add more if detection is unreliable

### STT
Optional `vocabulary` entries must contain text and have no leading or trailing
comma.

```toml
[stt]
model_path = "./models/stt/nb-whisper-small-q5_0.bin"
language = "no"   # Whisper's code: "no" is Bokmål, "nn" Nynorsk
beam_size = 5     # texts the search keeps at a time (1-255); 1 is fastest
```

## Architecture

Two threads connected by a bounded crossbeam channel:

- **Main thread**: audio capture → wake word detection → VAD → speech capture, cut into pieces
- **Worker thread**: STT of each piece as it arrives → `ydotool type` of the whole text into the focused window

`brokkr run -- probe-dictation recording.wav` runs a 16 kHz mono WAV through the listener and worker and prints what would be typed. It processes each event before reading more audio, so it does not simulate a live backlog.

The cancel word discards only the dictation being recorded. If a piece cannot fit in the queue, røst drops that recording too. Once the last piece is queued, saying the wake word again no longer takes the text back. The worker types finished dictations in order.

Keep the intended window focused until typing finishes. If you switch windows while a dictation is pending, its text can land in the new window. Ctrl+C cancels pending work at the worker's next check. After the final check, `ydotool` may keep typing even after røst exits.

## Model-backed tests

The ignored wake-word and embedding tests use `models/wake_word` by default.
Set `ROST_TEST_WAKE_MODEL_DIR` to use another directory. The ignored Silero
tests use `models/vad/silero_vad.onnx` by default. Set
`ROST_TEST_VAD_MODEL_DIR` to the directory containing that filename. Run the
ignored tests with `brokkr test` to see skip messages for missing fixtures.
The Silero ONNX Runtime comparison checks for the 6.2.1 export fingerprint
before comparing against its golden data.

## v1

The old Python prototype (WebSocket server, phone UI, faster-whisper) is archived in `v1/`.

## Acknowledgements

- [The National Library of Norway](https://www.nb.no/) (Nasjonalbiblioteket): the
  [nb-whisper](https://huggingface.co/NbAiLab) models røst transcribes with, and the Norwegian
  Parliamentary Speech Corpus ([NPSC](https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-58/),
  CC0), from which the Norwegian benchmark clips in `brokkr.d/speech/` are cut.
- [OpenAI Whisper](https://github.com/openai/whisper) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp):
  the model, its decoding rules and the GGML file format.
- [Silero VAD](https://github.com/snakers4/silero-vad): the speech detection model.
- [openWakeWord](https://github.com/dscripka/openWakeWord): the wake word models and their front end.
- [CMU Flite](http://www.festvox.org/flite/): the synthetic English benchmark speech.
- oxinfer, kjarni, svod, wavo and pulseaudio-rs, whose code parts of røst are adapted from. What came from
  each, and under which terms, is in the notices files listed below.

## License

Copyright (c) 2026 folknor. All rights reserved.

Parts of røst are adapted from other projects or use their constants. Their notices are in
`THIRD-PARTY-NOTICES.md` at [the root](THIRD-PARTY-NOTICES.md), for `src/`, and in
[`crates/rost-whisper`](crates/rost-whisper/THIRD-PARTY-NOTICES.md),
[`crates/rost-vad`](crates/rost-vad/THIRD-PARTY-NOTICES.md),
[`crates/rost-onnx`](crates/rost-onnx/THIRD-PARTY-NOTICES.md) and
[`crates/rost-wake`](crates/rost-wake/THIRD-PARTY-NOTICES.md). Each must go along with every copy of
what it covers, also one compiled into a program.
