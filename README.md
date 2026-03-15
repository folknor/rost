# Røst v2

Always-on voice assistant: wake word → Norwegian STT → Claude Code → TTS → speaker.

Single Rust binary. CPU-only (no CUDA). Runs on a desktop (5900X, 32GB RAM).

## How it works

```
mic → wake word (ONNX) → VAD (Silero) → STT (nb-whisper) → Claude Code → TTS (Piper ONNX) → speaker
```

1. Listens for "Hey Jarvis" wake word via openWakeWord ONNX models
2. Captures speech until Silero VAD detects silence (3s default), or a **submit word** is spoken
3. Transcribes Norwegian speech with nb-whisper (normalizes dialects to Bokmål)
4. Routes to local commands (project switching, shutdown, dictation) or streams to Claude Code
5. Synthesizes response with Piper VITS Norwegian voice, sentence-by-sentence while Claude is still generating
6. Interrupts on new wake word — cancels in-progress STT/Claude/TTS within one sentence boundary

A **cancel word** can discard captured speech mid-sentence and return to idle.

## Building

```bash
# System dependencies (Ubuntu/Debian)
sudo apt install libasound2-dev libopenblas-dev

# Build
cargo build --release
```

## Models

Download these before running:

```bash
mkdir -p models/{stt,wake_word,vad,tts}

# STT — nb-whisper-small q5_0 (~200MB)
wget -O models/stt/nb-whisper-small-q5_0.bin \
  https://huggingface.co/NbAiLab/nb-whisper-small/resolve/main/ggml-model-q5_0.bin

# Wake word — openWakeWord base models (required for all wake words)
wget -P models/wake_word/ \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/melspectrogram.onnx \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/embedding_model.onnx

# Wake word — classifier (pick one or more)
wget -P models/wake_word/ \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/hey_jarvis_v0.1.onnx

# VAD — Silero VAD v5
wget -O models/vad/silero_vad.onnx \
  https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/silero_vad.onnx

# TTS — Piper Norwegian voice
wget -P models/tts/ \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/no/no_NO/talesyntese/medium/no_NO-talesyntese-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/no/no_NO/talesyntese/medium/no_NO-talesyntese-medium.onnx.json
```

Other nb-whisper models (larger = more accurate, slower):

| Model | Size | URL |
|-------|------|-----|
| nb-whisper-small q5_0 | ~200MB | `NbAiLab/nb-whisper-small/ggml-model-q5_0.bin` |
| nb-whisper-medium q5_0 | ~500MB | `NbAiLab/nb-whisper-medium/ggml-model-q5_0.bin` |
| nb-whisper-large q5_0 | ~1.1GB | `NbAiLab/nb-whisper-large/ggml-model-q5_0.bin` |

Other wake word classifiers: [community collection](https://github.com/fwartner/home-assistant-wakewords-collection/tree/main/en/) (100+ words, .onnx + .tflite).

## Configuration

All configuration is in `config.toml`. Run with `cargo run` from the project directory.

### Audio devices

```toml
[audio]
input_device = "default"   # microphone
output_device = "default"  # speaker
```

Set to `"default"` to use system defaults, or a **substring** of the device name. Device descriptions are logged at startup:

```
Default input: "HDA Intel PCH: ALC1220 Analog" (48000 Hz, 2 ch, F32)
Default output: "HDA Intel PCH: ALC1220 Analog"
```

To select a specific device, use any unique part of the name:

```toml
input_device = "USB Audio"
output_device = "ALC1220"
```

### Volume

```toml
[audio]
speech_volume = 1.0   # TTS speech output (0.0–1.0)
sound_volume = 1.0    # sound effects: wake sound, failure sound (0.0–1.0)
```

Volume is applied as sample multiplication before playback. `1.0` is full volume, `0.5` is half, `0.0` is mute.

### Sound effects

```toml
[audio]
wake_sound = "./sounds/wake.wav"         # played when wake word is detected
failure_sound = "./sounds/failure.wav"   # played on STT failure or command error
```

Both are optional — omit the line to disable.

**Supported formats:** WAV, MP3, OGG (Vorbis), FLAC, MP4/AAC. Files are decoded at startup and held in memory, so keep them short (a few seconds max).

The wake sound plays **non-blocking** on the main thread so it doesn't delay speech capture. The failure sound plays **blocking** on the worker thread.

### Wake word

```toml
[wake_word]
model = "hey_jarvis_v0.1"
threshold = 0.5
models_dir = "./models/wake_word"
```

The threshold controls sensitivity (0.0–1.0). Lower = more sensitive but more false positives.

### Submit word (optional)

Detected during listening to immediately submit speech to STT, skipping the silence timeout:

```toml
[submit_word]
model = "thank_you"
threshold = 0.5
models_dir = "./models/wake_word"
```

### Cancel word (optional)

Detected during listening to discard captured speech and return to idle:

```toml
[cancel_word]
model = "never_mind"
threshold = 0.5
models_dir = "./models/wake_word"
```

### Custom word enrollment

Instead of training an openWakeWord classifier (requires Python + PyTorch), you can enroll custom words by recording a few samples. This uses DTW on the same neural embeddings the wake word detector already extracts — no training needed.

**Enroll a word** (records 5 samples by default):

```bash
cargo run -- enroll --name submit --samples 5
```

You'll be prompted to press Enter, then say the word. VAD detects when you stop speaking. Embeddings are saved to `enrollments/submit.json`.

**Test detection** in real time:

```bash
cargo run -- detect --name submit --threshold 0.4 --verbose
```

Listens on mic and prints detections. Use `--verbose` to see continuous DTW distances — this helps you pick the right threshold. Lower threshold = more sensitive.

**Tips:**
- Record in the same environment you'll use (same mic, same room)
- Speak naturally — vary your pace slightly across samples
- Start with `--verbose` to observe distance values: your word should produce distances well below the threshold, while other speech stays above it
- 5 samples is usually enough; add more if detection is unreliable

### STT

```toml
[stt]
model_path = "./models/stt/nb-whisper-small-q5_0.bin"
language = "no"
beam_size = 5
```

### TTS

```toml
[tts]
model_path = "./models/tts/no_NO-talesyntese-medium.onnx"
```

Uses `espeak-rs` (compiled from source) for phonemization and ONNX Runtime for VITS inference.

The voice language is auto-detected from the model's `.onnx.json` sidecar — to switch language, just point at a different model.

#### Downloading other voices

Piper has [hundreds of voices](https://rhasspy.github.io/piper-samples/) in 30+ languages. Each voice needs two files: the `.onnx` model and its `.onnx.json` config.

Download from Hugging Face:

```bash
# English (US) — Amy, medium quality
wget -P models/tts/ \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json

# English (GB) — Alba, medium quality
wget -P models/tts/ \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alba/medium/en_GB-alba-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alba/medium/en_GB-alba-medium.onnx.json

# German — Thorsten, medium quality
wget -P models/tts/ \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/de/de_DE/thorsten/medium/de_DE-thorsten-medium.onnx.json
```

The URL pattern is: `https://huggingface.co/rhasspy/piper-voices/resolve/main/{lang}/{locale}/{name}/{quality}/{locale}-{name}-{quality}.onnx`

Then update `config.toml`:

```toml
[tts]
model_path = "./models/tts/en_US-amy-medium.onnx"
```

Quality levels: `low` (fastest, smallest), `medium` (recommended), `high` (best quality, slower). All run comfortably on CPU.

### Claude

```toml
[claude]
lobby_permission_mode = "plan"
default_allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
timeout_seconds = 300
```

### Projects

```toml
[projects.myproject]
path = "/home/user/projects/myproject"
allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
```

Switch projects by voice: "switch to myproject". Each project gets its own Claude session with `--resume`.

## Voice commands

- **"switch to \<project\>"** — activate a project (fuzzy matched)
- **"new session"** — clear the current project's Claude session
- **"go to lobby" / "lobby mode"** — deactivate project, enter lobby (no tools)
- **"list projects"** — speak configured project names
- **"current project"** — speak the active project name
- **"shut down" / "goodbye"** — stop Røst

Anything else is sent to Claude Code.

### Custom commands

User-defined commands can run shell commands. The `{text}` variable contains the transcribed speech with the trigger pattern removed:

```toml
# Dictation — type words into the focused window
[[commands]]
patterns = ["type this"]
action = "run"
run = "wtype -- '{text}'"

# Type and press Enter (submit to a chat/prompt)
[[commands]]
patterns = ["enter this"]
action = "run"
run = "wtype -- '{text}' && wtype -k Return"
```

So "hey jarvis, **type this** the quick brown fox" types "the quick brown fox" into whatever window is focused (Wayland, via `wtype`).

## Speech-to-code preprocessing

Before transcribed speech reaches Claude, Røst automatically resolves spoken references against the actual project on disk. This happens in two layers:

**Filename resolution** — spoken file and folder names are matched against the project tree:

| You say | Claude receives |
|---------|----------------|
| "read TODO" | `read ./TODO.md` |
| "open cargo toml" | `open ./Cargo.toml` |
| "edit main dot rs" | `edit ./src/main.rs` |
| "read the foobar markdown research document" | `read ./research/foobar.md` |

Resolution works in four phases (most confident first): explicit dot patterns ("X dot Y"), adjacent words as dotted filenames ("cargo toml"), scored multi-signal matching (combining directory names, natural language extensions like "markdown" → `.md`, and fuzzy stem matching), and unique stem fallback ("TODO" → `TODO.md` when unambiguous).

**Project context injection** — every prompt to Claude is prefixed with:

```
[Project: pnpm (node), cargo (rust)]
[Scripts: build, test, lint, dev, type-check]
[Project files: src/, research/, Cargo.toml, package.json, ...]
```

This tells Claude which package manager to use (so it runs `pnpm test`, not `npm test`), what scripts/tasks are available, and what files exist. Toolchain detection checks lock files (`pnpm-lock.yaml`, `Cargo.lock`, `uv.lock`, etc.) and scripts are extracted from `package.json`, `Makefile`, and `justfile`.

## Architecture

Two threads connected by a bounded(1) crossbeam channel:

- **Main thread**: audio capture → wake word detection → VAD → speech capture
- **Worker thread**: STT → command routing → Claude streaming → sentence-by-sentence TTS → playback

An `AtomicU64` interrupt counter enables cancellation: saying the wake word during playback bumps the counter, and all pipeline stages check it between operations.

## v1

The old Python prototype (WebSocket server, phone UI, faster-whisper) is archived in `v1/`.

## License

MIT
