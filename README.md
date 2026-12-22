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

A dictation can last up to 5 minutes. Whisper hears at most 30 seconds at a time, so a longer one is cut, at a pause if there is one, and transcribed while you speak. Nothing is typed before the dictation is over. If part of it could not be transcribed, røst logs the cause and types `[...]` in its place. If no piece has text, it types nothing.

If the microphone disappears, røst types what it heard until then and keeps trying to open the microphone again.

## Requirements

- Linux with PulseAudio, or PipeWire with `pipewire-pulse`. røst talks to the sound server over its socket and links no sound library
- `/dev/uinput` available
- `ydotool` and a running `ydotoold` daemon
- User must have permission to write to `/dev/uinput` (typically by being in the `input` group)

Note: `ydotool` does not respect your keyboard layout; it sends raw keycodes as if from a US layout, so some punctuation comes out wrong on a Norwegian one. The source of `ydotool` 1.0.4 has keys for ASCII only and no fallback for other characters, so do not count on "æ", "ø" and "å" being typed. Try them with your version first.

## Building

```bash
# System dependencies (Ubuntu/Debian)
sudo apt install ydotool

# Build
cargo build --release -p roest-dictation
```

The program is `target/release/rost`. Without `-p roest-dictation`, cargo also builds the benchmarks. They compare røst's speech-to-text engine with whisper.cpp, so they need a C++ compiler, cmake, libclang and `libopenblas-dev`.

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

nb-whisper-small is under the Apache 2.0 license.

The file must be in whisper.cpp's GGML format, as q5_0 or without quantization. Other quantizations do not load.

røst reads the ONNX files at startup and runs the networks in Rust. Use the two base files above.
For another word, put its `.onnx` file in `models/wake_word` and set `model` to its name without the extension.
The loader supports the two hidden layers with layer normalization used by the
[community collection](https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en/)
and the extra verifier in Hey Jarvis. Check each model's license separately.

## Configuration

Røst reads `--config FILE` when supplied. Otherwise it looks for
`$XDG_CONFIG_HOME/rost/config.toml` (or `$HOME/.config/rost/config.toml` when
`XDG_CONFIG_HOME` is unset or relative), then `./config.toml`. For example,
`rost --config /path/to/config.toml live-test` works from any directory.

Røst resolves the word model directory, VAD and STT model paths, and wake sound
path from the selected config file's directory, including defaults. The repository's
`config.toml` therefore works with the repository's `models/` layout. For an
installed config, put the models relative to that file or set absolute paths.

All commands that read configuration reject unknown sections and keys.
Subcommands require only the sections they use. For example, `transcribe` only
requires `[stt]` and uses the default VAD settings when `[vad]` is absent.
A section that is present must be valid, also for commands that do not use it.
`devices` runs without a config file.

### Audio devices

```toml
[audio]
input_device = "default"   # microphone
output_device = "default"  # speaker (used only for the optional wake sound)
```

Set to `"default"` to use the sound server's default, or the internal name of a device, or a **substring** of its name or description. Run `brokkr run -- devices` to list microphones and speakers. An exact internal name wins. If several devices match a substring, røst keeps the previous match if available. Otherwise it uses the first and warns with the list of matches. A microphone that records what the speakers play (a "Monitor of") is never used, also not as the default.

The sound server converts the audio to what røst needs (16 kHz mono). When the microphone is lost, or the audio is interrupted for another reason, røst types what it heard, opens the microphone again as soon as it can, and logs why. `live-test` uses the same recovery loop and displays its final text.

### Wake sound (optional)

```toml
[audio]
wake_sound = "/path/to/wake.wav"   # played when wake word is detected
sound_volume = 1.0
```

Supported formats: WAV, MP3, OGG (Vorbis), FLAC, MP4/AAC. Files are decoded at startup and held in memory. A clip can contain up to 10 seconds of audio and 1,920,000 sample frames.

The wake sound plays **non-blocking** so it doesn't delay speech capture.
Each wake selects the speaker again, so you can connect it after startup.
If no speaker matches `output_device`, røst logs a warning and skips that
sound. With `output_device = "default"`, each sound uses the server's current
default.

Configuration tables reject unknown keys. Sound volume and explicit word
thresholds must be between 0 and 1 inclusive.

### Wake, submit and cancel words

All three words share the mel and embedding models in `models_dir`. The default
is `models/wake_word` beside the config file, so you can start with just
`[words.wake]`. Whenever you configure words, the wake word is required.

```toml
[words]
models_dir = "./models/wake_word"

[words.wake]
model = "hey_jarvis_v0.1"
threshold = 0.5

# The next two tables are optional. Include only classifiers you have.
[words.submit]
model = "custom/thank_you"

[words.cancel]
model = "never_mind"
```

For each `model`, give a name or a path relative to `models_dir`, or an absolute
path. Leave off `.onnx`. For example, the submit word above loads
`models/wake_word/custom/thank_you.onnx` relative to the config file.

For each wake, submit or cancel classifier, a JSON file beside the ONNX file can
set its confidence cutoff. For example, place `hey_jarvis.json` beside
`hey_jarvis.onnx` with `{"probability_cutoff": 0.65}`. The cutoff must be between
0 and 1 inclusive. Røst warns when this cutoff differs from an explicitly
configured threshold. If the file or cutoff is absent, røst uses the configured
threshold, defaulting to 0.5.
Lower confidence cutoffs trigger more readily. The ONNX classifier defines its
input window.

The submit word sends speech to STT immediately, skipping the silence timeout.
Pause briefly (about 0.3 s) before the submit word so that røst can leave it
out of the typed text. Røst treats everything after the last such pause as the
submit word if it began less than 2 s before recognition. Without a pause røst
cannot tell where the word begins and types it too.

The cancel word discards captured speech and returns røst to idle.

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

### STT
Optional `vocabulary` entries must contain text and have no leading or trailing
comma. The model reads the list before the speech, which can change more than the
listed words: in tests on a few recordings it fixed some names and missed others,
and a list that did not apply added errors. Keep it short and relevant.

```toml
[stt]
model_path = "./models/stt/nb-whisper-small-q5_0.bin"
language = "no"   # Whisper's code: "no" is Bokmål, "nn" Nynorsk
beam_size = 5     # texts the search keeps at a time (1-8), with 1 for greedy decoding
```

## Architecture

- **Main thread**: passes audio from the microphone to the dictation driver, without waiting for it
- **Driver** (`roest::live::Dictation`): one thread runs wake word detection, VAD and speech capture, cut into pieces. A worker transcribes one piece at a time
- **Output**: one thread logs and plays the wake sound. Another types the whole text of each finished dictation into the focused window with `ydotool type`

`brokkr run -- probe-dictation recording.wav` runs a 16 kHz mono WAV through the same driver and prints what would be typed.

The cancel word discards only the dictation being recorded. If transcription falls so far behind that audio no longer fits in the driver's queue, the dictation going on ends as interrupted. Once a dictation is over, saying the wake word again does not take its text back. Finished dictations are typed in order.

If either driver thread panics, røst and `live-test` stop with the panic. The microphone recovery loop handles audio interruptions only.

Keep the intended window focused until typing finishes. If you switch windows while a dictation is pending, its text can land in the new window. Ctrl+C cancels pending work, with a last check just before typing. After the final check, `ydotool` may keep typing even after røst exits.

## Model-backed tests

The ignored wake-word and embedding tests use `models/wake_word` by default.
Set `ROST_TEST_WAKE_MODEL_DIR` to use another directory. The ignored Silero
tests use `models/vad/silero_vad.onnx` by default. Set
`ROST_TEST_VAD_MODEL_DIR` to the directory containing that filename. Run the
ignored tests with `brokkr test` to see skip messages for missing fixtures.
The Silero ONNX Runtime comparison checks for the 6.2.1 export fingerprint
before comparing against its golden data.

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

Copyright (c) 2026 folknor. røst is released under the [MIT License](LICENSE).

Parts of røst are adapted from other projects or use their constants. Their notices are in
`THIRD-PARTY-NOTICES.md` in [`crates/roest-dictation`](crates/roest-dictation/THIRD-PARTY-NOTICES.md), for the
program, and in [`crates/roest-whisper`](crates/roest-whisper/THIRD-PARTY-NOTICES.md) and
[`crates/roest`](crates/roest/THIRD-PARTY-NOTICES.md). Each must go along with every copy of
what it covers, also one compiled into a program.
