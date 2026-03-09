# Røst v2 — Voice Home Assistant Spec

Rust rewrite. Always-on wake word → Norwegian dialect STT → Claude Code → TTS → speaker.
Runs entirely on a desktop (5900X, 32GB RAM), CPU-only. No CUDA. No Home Assistant. No Python.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                       Single Rust Binary                         │
│                                                                  │
│  cpal mic ──try_send──► [crossbeam bounded(64)] ──► Wake Word   │
│                                                      (ONNX/ort) │
│                                                         │        │
│                                              wake word detected  │
│                                                         ▼        │
│                                                    VAD + Capture │
│                                                   (Silero/ort or │
│                                                    whisper-rs)   │
│                                                         │        │
│                                                  silence detected│
│                                                         ▼        │
│                                                  nb-whisper STT  │
│                                                   (whisper-rs +  │
│                                                    openblas)     │
│                                                         │        │
│                                                         ▼        │
│  rodio playback ◄── TTS (piper/kokoro ONNX) ◄── claude -p      │
│       │                                                          │
│  [hangover 300ms before resuming wake word listener]             │
└──────────────────────────────────────────────────────────────────┘

Pipeline threading (bounded crossbeam channels between stages):
  Audio callback thread ──try_send──► Processing thread ──► STT thread
  (real-time, never blocks)     (wake word + VAD)    (whisper inference)

Cancellation: AtomicU64 interrupt counter — all stages check expected value.
```

**Flow:**
1. cpal mic streams 16kHz mono PCM continuously via `try_send` into bounded channel (never blocks audio thread)
2. openWakeWord (ONNX via `ort`) processes 80ms frames → detects trigger phrase
3. VAD (Silero ONNX or whisper-rs built-in) detects speech boundaries with pre-roll buffer (500ms captures soft onsets)
4. nb-whisper transcribes with `audio_ctx` optimization (~30% speedup for short audio) + hallucination filtering
5. Text sent to `claude -p` (with session management, permission hooks)
6. Response batched at sentence boundaries → TTS (native ONNX, no Python) → rodio playback
7. 300ms hangover after playback ends, then resume wake word listening

## Components

### 1. Audio Capture — `cpal`

**Crate:** `cpal` 0.15+ (cross-platform audio I/O)

- Capture from default input device
- Format: 16kHz, mono, f32 (required by all downstream models)
- `try_send` into bounded crossbeam channel from audio callback (never blocks real-time thread)
- Resample to 16kHz via `rubato` FFT/sinc if device doesn't support 16kHz natively

**Proven patterns from research (6/15 projects use cpal):**
- `try_send` into bounded crossbeam channel(64) — hoover pattern. Lock-free, drops frames under pressure rather than blocking.
- Format negotiation cascade — try i16/16kHz/mono, then f32, then native format with software conversion (voicsh). Validate callbacks actually fire (200ms check) for PipeWire edge cases.
- `PIPEWIRE_NODE` env var trick for device selection on PipeWire (dictr).
- ALSA stderr suppression via `dup2`/`dup` to `/dev/null` during device enumeration (hoover).
- Mono conversion: average all channels per frame.

**Anti-pattern to avoid:** `Arc<Mutex<Vec<f32>>>` in audio callback (used by 4 projects). Mutex can block the real-time audio thread. Use lock-free channel instead.

### 2. Wake Word Detection — openWakeWord via `ort`

**Crate:** `ort` (ONNX Runtime bindings for Rust)
**Models:** `.onnx` files from https://github.com/fwartner/home-assistant-wakewords-collection or openWakeWord pre-trained

**How openWakeWord works (3-stage ONNX pipeline):**
1. **Melspectrogram** — ONNX model that converts 80ms audio frames to mel features
2. **Embedding** — Google's speech embedding model, produces 96-dim feature vectors
3. **Wake word classifier** — small FC/RNN network, outputs confidence 0.0–1.0 per frame

All three are separate `.onnx` files. We load and run them sequentially via `ort`.

**What we know:**
- Models are small (~1-5MB each), CPU inference is fine
- openWakeWord targets <5% false-reject, <0.5/hr false-accept
- Pre-trained words: "hey jarvis", "alexa", "hey mycroft", etc.
- Custom wake words trainable via Colab (~1 hour)
- The collection repo has many community-trained `.tflite` models (need `.onnx` equivalents or conversion)

**What we don't know:**
- Whether the collection's `.tflite` models have `.onnx` equivalents, or if we need to convert them
- Exact ONNX model files needed from openWakeWord repo (melspec model, embedding model, classifier)
- Whether the embedding model is freely redistributable or needs download from Google
- Frame size / hop size expected by the melspec model
- Warm-up / initialization time for the ONNX models
- Whether a Norwegian wake word exists in the collection, or if we need to train one

**Decision needed:** Pick a wake word. Options:
- Use a pre-trained English one ("hey jarvis") for now
- Train a custom Norwegian one later

### 3. Voice Activity Detection (VAD) — Two Options

After wake word triggers, VAD determines when the user starts and stops speaking.

**Option A: whisper-rs built-in VAD (preferred)**
- `whisper-rs` v0.15.1 exposes `WhisperVadContext` and `WhisperVadParams`
- Built into whisper.cpp, so no extra dependency
- Can potentially combine VAD + transcription in one step
- Less control over VAD behavior, but simpler pipeline

**Option B: Silero VAD via `ort` (fallback)**
- **Crate:** `ort` (same runtime as wake word)
- **Model:** `silero_vad.onnx` from https://github.com/snakers4/silero-vad
- Feed 30ms audio chunks → speech probability 0.0–1.0
- Small (~2MB ONNX), very accurate, runs on CPU
- More control, but adds a separate model dependency

**Decision:** Start with Option A (whisper-rs VAD). If the API is too limited or doesn't give us enough control over silence detection timing, fall back to Option B.

**What we don't know:**
- How `WhisperVadContext` works in practice (docs are sparse, 52% documented)
- Whether it gives us frame-level speech/silence events or just filters input
- Optimal silence threshold / duration for "end of speech" in conversational use

### 4. Speech-to-Text — nb-whisper via `whisper-rs`

**Crate:** `whisper-rs` v0.15.1 (bindings to whisper.cpp)
**Source:** https://codeberg.org/tazz4843/whisper-rs (migrated from GitHub)
**Model:** nb-whisper in GGML format

**whisper-rs API:**
```rust
// Load model
let ctx = WhisperContext::new_with_params(path_to_model, WhisperContextParameters::default())?;
let mut state = ctx.create_state()?;

// Configure transcription
let mut params = FullParams::new(SamplingStrategy::BeamSearch { beam_size: 5 });
params.set_language(Some("no")); // Norwegian Bokmål

// Transcribe (input: &[f32] at 16kHz mono)
state.full(params, &audio_f32)?;

// Extract results
for segment in state.segments()? {
    println!("[{:.2}s -> {:.2}s] {}", segment.start, segment.end, segment.text);
}
```

**Helpers:** `convert_integer_to_float_audio()` (i16 → f32), `convert_stereo_to_mono_audio()`
**Callbacks:** `WhisperNewSegmentCallback` (useful for streaming TTS — get text as it's transcribed), `WhisperProgressCallback`, `WhisperAbortCallback`
**VAD:** Built-in `WhisperVadContext` + `WhisperVadParams` (see section 3)

**Cargo features (relevant):**
- `openblas` — CPU BLAS optimization (our choice)
- `tracing_backend` — integrate with `tracing` crate
- All features off by default

**Available models (NbAiLab, Apache 2.0):**

| Model | Params | RAM est. | CPU perf (5900X est.) | Notes |
|-------|--------|----------|----------------------|-------|
| `nb-whisper-tiny` | 39M | ~200MB | ~1s for 10s audio | Fast, lower accuracy |
| `nb-whisper-small` | 244M | ~1GB | ~2-3s for 10s audio | Good speed/quality tradeoff |
| `nb-whisper-medium` | 769M | ~3GB | ~5-8s for 10s audio | Better accuracy |
| `nb-whisper-large` | 1.55B | ~6GB | ~10-15s for 10s audio | Best accuracy, slower |
| `nb-whisper-large-distil-turbo-beta` | 756M | ~3GB | ~4-6s for 10s audio | **Best for real-time**: near-large quality, 49% smaller |

CPU performance estimates based on faster-whisper benchmarks: i7-12700K does `small` at ~4x realtime (int8).
5900X is comparable. int8 quantization roughly halves these times.
For short utterances (5-15s), even `medium` or `distil-turbo-beta` should feel responsive on CPU.

**GGML versions (for whisper.cpp / whisper-rs):**
- Available on HuggingFace, including quantized `q5_0` variants
- int8 quantization significantly reduces RAM and improves CPU speed
- Need to verify exact download URLs and quantization options

**Training data (66,000 hours):**
- NST Norwegian ASR Database
- Norwegian Parliament (Stortinget) transcripts — diverse regional speakers
- NRK TV broadcast subtitles
- Audiobooks from National Library

**Dialect handling:**
- Trained on diverse Norwegian dialects via Parliament and NRK data
- **Normalizes dialect to written standard** (Bokmål by default, Nynorsk with `language='nn'`)
- This is a feature, not a bug — Claude understands written Norwegian better than phonetic dialect
- "Semantic" variants exist for more literal transcription (probably not needed)

**Performance reference (faster-whisper CPU, i7-12700K, small model, 7 min audio):**
- float32: 2m37s (2257MB RAM)
- int8: 1m42s (1477MB RAM) — ~4x realtime
- 5900X is comparable to 12700K in single-threaded, better in multi-threaded
- For a 10s utterance at 4x realtime: ~2.5s. Acceptable for voice assistant.

**What we know:**
- `whisper-rs` v0.15.1 wraps `whisper-rs-sys` v0.14 (whisper.cpp)
- CPU with `openblas` feature for BLAS optimization
- Input: 16kHz mono f32 samples
- Has built-in VAD (`WhisperVadContext`)
- Segment callbacks enable streaming (get text chunks as they're transcribed)
- GGML models can be int8 quantized for lower RAM and faster CPU inference
- Config: `beam_size=5` for accuracy, `language="no"` for Bokmål
- The distil-turbo-beta model is likely the sweet spot for real-time CPU use

**Optimizations from research (confirmed across multiple projects):**
- `audio_ctx = n_samples / 160` (capped at 1500) — **~30% speedup** for short audio (vtx-engine)
- `no_context = true` — prevents cross-segment hallucination contamination (vtx-engine, hoover)
- `suppress_nst = true` — suppress non-speech tokens (hoover, vtx-engine)
- `max_tokens = 16` for short dictation — prevents repetition loops (vtx-engine)
- Hallucination filtering post-transcription: bracket detection `[MUSIC]`, "thank you"/"subscribe", `no_speech_prob > 0.6` (hoover), TOML data file with 76+ known phrases (voicsh)
- Repetition loop detector: 3+ consecutive identical N-grams → keep only first (vtx-engine)
- Warmup: run inference on 1s of silence at startup for fast first transcription (ai-mate)
- `Greedy { best_of: 1 }` for lowest latency (6/15 projects), `BeamSearch { beam_size: 5 }` for accuracy (ai-mate, hoover, scribble)
- `install_logging_hooks()` to suppress whisper.cpp stderr noise (4+ projects)

**What we don't know:**
- Exact GGML model URLs for nb-whisper (need to find on HuggingFace)
- Real-world CPU latency on the 5900X for distil-turbo-beta vs. small
- Whether `openblas` feature works cleanly (need `libopenblas-dev` installed)
- Norwegian-specific hallucination phrases (need to build our own list)

### 5. Claude Code Integration — `claude -p` (Option B)

**Binary:** `claude` CLI (installed via Pro/Max subscription)

**Invocation:**
```bash
claude -p "<user text>" \
  --output-format stream-json \
  --resume <session_id> \
  --allowedTools "Bash,Read,Edit,Write,Glob,Grep" \
  --cwd /path/to/project
```

**Session management:**
- First call returns `session_id` in JSON response
- Subsequent calls use `--resume <session_id>`
- Sessions are **per-folder** (cwd must match)
- Store session_id per project in a config file

**Permission handling (3 tiers):**

| Context | Approach |
|---------|----------|
| General conversation (no project) | `--permission-mode plan` (read-only, no tools) |
| Project work (trusted tools) | `--allowedTools` whitelist |
| Project work (dangerous tools) | Permission hook → voice approval or deny |

**Permission hook flow (from Røst v1):**
1. Claude requests permission → hook script runs
2. Hook POSTs to local HTTP endpoint
3. Server reads aloud "Claude wants to run: git push. Allow?" (TTS)
4. Listens for "yes"/"no" (STT)
5. Returns allow/deny to hook

**Streaming output:**
- `--output-format stream-json` gives line-by-line JSON events
- Can stream partial responses for TTS (read aloud as Claude generates)
- Parse stdout line by line, extract text content

**What we know:**
- The `claude -p` interface from Røst v1 works well
- Session management, `--resume`, `--allowedTools` all tested
- Permission hooks work via stdin/stdout JSON
- `--output-format json` returns `{ session_id, result, ... }`

**What we don't know:**
- Exact `stream-json` event format (need to test / check docs)
- Whether `--cwd` flag exists or if we need to set process cwd
- Latency of claude -p startup (cold start vs. warm)
- How to handle claude -p hanging or timing out
- Whether we want a "no project" mode that still uses Claude (read-only, no tools)

### 6. Text-to-Speech — Piper or Kokoro (native ONNX, NO Python)

**Critical finding from research:** 3 projects (whispercrabs, opencrabs, Rustant) shell out to Piper via Python venv subprocess. This is fragile (~200ms overhead, Python dependency, venv management). We must avoid this.

**Option A: Kokoro TTS via `kokoro-micro` crate (proven in ai-mate)**
- Native Rust ONNX inference via `kokoro-micro` crate
- 24kHz mono f32 output
- 8 languages with multiple voices
- Needs `espeak-rs` for phonemization
- ai-mate has a working integration we can reference

**Option B: Piper via native ONNX (not Python subprocess)**
- Piper models are ONNX — we can run them via `ort` directly
- Norwegian voices exist: `no_NO-talessynth-medium`
- English voices: `en_US-lessac-medium`, etc.
- Need to handle phonemization (espeak-ng or piper-phonemize C library)

**Option C: Piper CLI (fallback only)**
- `echo "text" | piper --model voice.onnx --output_raw`
- Pre-compiled binary, no Python needed
- ~200ms subprocess overhead per invocation

**Text cleaning before TTS (from research):**
- Strip markdown (code fences, bold/italic, headers, bullets, links)
- Collapse punctuation (`!!!` → `!`)
- Skip code blocks entirely
- Batch at sentence boundaries before sending to TTS (ai-mate pattern)

**What we know:**
- Kokoro has a working Rust integration (ai-mate proves it)
- Piper Norwegian voices exist but quality unknown
- CPU inference is fast enough for real-time
- Sentence-boundary batching produces more natural speech

**What we don't know:**
- Quality comparison: Kokoro vs Piper Norwegian voices
- Whether `kokoro-micro` supports Norwegian
- Whether we can run Piper ONNX models directly via `ort` without the piper-phonemize C library
- Latency for first-word output

### 7. Audio Playback — `rodio` or `cpal`

**Crate:** `rodio` (high-level audio playback) or `cpal` (if we want unified I/O)

- Play TTS output through default output device
- Need to handle: queue audio, cancel playback (if user interrupts with wake word)
- `rodio` is simpler for playback; `cpal` gives more control

**What we don't know:**
- Whether we can play audio while simultaneously listening for wake word (full-duplex)
- Echo cancellation: will the speaker trigger the wake word detector? Probably need to mute wake word during playback, or implement basic echo cancellation

## State Machine

```
┌─────────┐  wake word   ┌───────────┐  silence    ┌──────────────┐
│ IDLE    │─────────────►│ LISTENING │────────────►│ TRANSCRIBING │
│(wake    │              │ (VAD      │             │ (whisper)    │
│ word on)│◄─────────────│  active)  │             └──────┬───────┘
└─────────┘  timeout     └───────────┘                    │
      ▲                                                   ▼
      │                                            ┌──────────────┐
      │                                            │ DISPATCHING  │
      │                                            │ (command      │
      │                                            │  matcher)    │
      │                                            └──┬───────┬───┘
      │                                          match │       │ no match
      │                                               ▼       ▼
      │      ┌───────────┐              ┌──────────────────────────┐
      │      │ SPEAKING  │◄─────────────│ PROCESSING               │
      └──────│ (TTS      │   ◄──────────│ (local action or         │
  done/      │  playback)│              │  claude -p)              │
  interrupt  └───────────┘              └──────────────────────────┘
```

**States:**
1. **IDLE** — wake word detector running, microphone streaming. Low CPU.
2. **LISTENING** — wake word detected, now capturing speech. VAD monitors for end-of-speech.
3. **TRANSCRIBING** — speech captured, running through nb-whisper on CPU.
4. **DISPATCHING** — text matched against local command patterns (see Command Matcher below). Fast, no network.
5. **PROCESSING** — either a local action (switch project, run shell command) or `claude -p` call.
6. **SPEAKING** — TTS playing response. Wake word detection paused (or echo-cancelled).

**Interruption:** If wake word detected during SPEAKING, cancel playback, go to LISTENING.

## Lobby / Project Modes

The system operates in two modes:

```
                    ┌─────────────────────────────────┐
                    │           LOBBY MODE             │
                    │  (default at startup)            │
                    │                                  │
wake word → STT ──► │  command matcher:                │
                    │    ├─ "switch to X" → project    │
                    │    ├─ other command → run local   │
                    │    └─ no match → general claude   │
                    │        (--permission-mode plan)   │
                    └──────────────┬───────────────────┘
                                   │ project matched
                                   ▼
                    ┌─────────────────────────────────┐
                    │          PROJECT MODE            │
                    │  (active project: røst)          │
                    │                                  │
wake word → STT ──► │  command matcher:                │
                    │    ├─ "go back" → lobby          │
                    │    ├─ "switch to X" → switch     │
                    │    ├─ other command → run local   │
                    │    └─ no match → claude -p        │
                    │        --resume <id>              │
                    │        --cwd <project_path>       │
                    │        --allowedTools ...         │
                    └─────────────────────────────────┘
```

**Lobby mode** (no active project):
- Commands are matched locally first
- Unmatched utterances go to `claude -p --permission-mode plan` (read-only, no tools)
- Claude can answer general questions but can't modify files

**Project mode** (active project selected):
- Commands are still matched locally first (can always switch/go back)
- Unmatched utterances go to `claude -p --resume <session_id> --cwd <path> --allowedTools <tools>`
- Session IDs are stored per project and reused across wake-ups

## Command Matcher

After STT transcribes the user's speech, the command matcher checks for local commands
before falling back to Claude. This is deterministic string matching — no ML, no Claude call.

**Processing pipeline:**
1. Normalize: lowercase, strip filler words ("please", "could you", "uh", "um")
2. Check each command's patterns for substring/fuzzy match
3. Extract `{project}` captures via fuzzy match against known project names
4. First match wins → run action locally, respond via TTS
5. No match → forward to Claude (lobby or project mode)

**Built-in commands:**

| Patterns | Action | Response |
|----------|--------|----------|
| "switch to {project}", "talk to {project}", "open {project}" | `switch_project` | "Switched to {project}" |
| "new session", "fresh start", "start over" | `new_session` | "Starting fresh session" |
| "go back", "exit project", "lobby" | `lobby` | "Back in lobby" |
| "what project", "which project" | `current_project` | "You're on {project}" / "No active project" |
| "list projects" | `list_projects` | "You have: røst, foo, bar" |
| "shut down", "go to sleep" | `shutdown` | "Goodbye" → exit |

**User-defined commands** (in config.toml):

```toml
# Custom voice-triggered commands — matched BEFORE sending to Claude
# {project} = fuzzy-matched project name from [projects]
# {project_path} = resolved path of active project

[[commands]]
patterns = ["deploy", "ship it"]
action = "run"
run = "cd {project_path} && just deploy"
response = "Deploying"

[[commands]]
patterns = ["run tests", "test it"]
action = "run"
run = "cd {project_path} && cargo test"
response = "Running tests"

[[commands]]
patterns = ["build it", "compile"]
action = "run"
run = "cd {project_path} && cargo build --release"
response = "Building release"

[[commands]]
patterns = ["commit everything"]
action = "run"
run = "cd {project_path} && git add -A && git commit -m 'voice commit'"
response = "Committed"
```

`action = "run"` spawns a shell command. Output can optionally be read back via TTS.

**Fuzzy matching for `{project}`:**
Project names come from `[projects]` in config. Matching uses substring + Levenshtein distance
to handle STT imprecision (e.g., "roost" matching "røst", "my app" matching "myapp").

## Project Configuration

```toml
# config.toml — projects section

[projects.røst]
path = "/home/folk/Programs/røst"
allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
# session_id is stored at runtime, not in config

[projects.dotfiles]
path = "/home/folk/.dotfiles"
allowed_tools = ["Read", "Edit", "Write", "Glob", "Grep"]

[projects.website]
path = "/home/folk/Programs/website"
allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
```

Session IDs are persisted separately in a runtime state file (`state.json`) so the
config stays clean and version-controllable.

## Configuration

```toml
# config.toml

[audio]
sample_rate = 16000
input_device = "default"        # or specific ALSA/PipeWire device name
output_device = "default"

[wake_word]
model = "hey_jarvis"            # openWakeWord model name
threshold = 0.5                 # detection confidence threshold
models_dir = "./models/wake_word"

[vad]
speech_threshold = 0.5          # probability above = speech
silence_duration_ms = 600       # silence before end-of-speech
min_speech_duration_ms = 250    # ignore very short sounds

[stt]
model_path = "./models/nb-whisper-small-q5_0.bin"
language = "no"                 # Norwegian Bokmål
beam_size = 5

[tts]
engine = "piper"
model = "no_NO-talessynth-medium"
speaker_id = 0

[claude]
lobby_permission_mode = "plan"              # lobby mode: read-only, no tools
default_allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]
timeout_seconds = 300

# --- Projects ---

[projects.røst]
path = "/home/folk/Programs/røst"
allowed_tools = ["Bash", "Read", "Edit", "Write", "Glob", "Grep"]

[projects.dotfiles]
path = "/home/folk/.dotfiles"
allowed_tools = ["Read", "Edit", "Write", "Glob", "Grep"]

# --- Voice Commands (matched before Claude) ---
# Built-in commands (switch_project, new_session, lobby, etc.) are always active.
# Add custom commands below.

[[commands]]
patterns = ["deploy", "ship it"]
action = "run"
run = "cd {project_path} && just deploy"
response = "Deploying"

[[commands]]
patterns = ["run tests", "test it"]
action = "run"
run = "cd {project_path} && cargo test"
response = "Running tests"

[[commands]]
patterns = ["build it", "compile"]
action = "run"
run = "cd {project_path} && cargo build --release"
response = "Building release"
```

**Runtime state** (auto-managed, not user-edited):
```json
// state.json
{
  "active_project": "røst",
  "sessions": {
    "røst": "session-abc-123",
    "dotfiles": "session-def-456"
  }
}
```

## Crate Dependencies (Cargo.toml)

```toml
[dependencies]
# Audio
cpal = "0.15"                    # mic capture
rodio = "0.19"                   # playback
rubato = "0.14"                  # sinc resampling to 16kHz
hound = "3.5"                    # WAV encoding (for debug/export)

# ML inference
ort = "2"                        # ONNX Runtime (wake word + VAD)
whisper-rs = { version = "0.15", features = ["openblas", "tracing_backend"] }

# TTS (pick one, TBD)
# kokoro-micro = "1.0"           # Kokoro TTS (ONNX, proven in ai-mate)
# espeak-rs = "0.1"              # phonemization for Kokoro

# Concurrency
crossbeam-channel = "0.5"        # bounded channels between pipeline stages
tokio = { version = "1", features = ["full"] }

# Config & serialization
serde = { version = "1", features = ["derive"] }
serde_json = "1"
toml = "0.8"

# Error handling & logging
anyhow = "1"
tracing = "0.1"
tracing-subscriber = "0.3"
```

**Note:** `whisper-rs` v0.15.1 confirmed. `crossbeam-channel` is the consensus choice across research projects (ai-mate, voicsh, hoover, scribble). TTS crate TBD after testing Kokoro vs Piper.

## Open Questions (Prioritized)

### Must resolve before building

1. **openWakeWord ONNX models** — where exactly are the `.onnx` files? The Python package bundles them, but we need raw files for `ort`. Need to check the openWakeWord repo for model download/export instructions.

2. **whisper-rs + openblas** — verify `features = ["openblas"]` builds cleanly on Linux. Needs `libopenblas-dev` system package. Test that CPU inference is fast enough for short utterances on 5900X.

3. **nb-whisper GGML models** — find exact HuggingFace URLs for the distil-turbo-beta in GGML format. Verify quantization options (q5_0, int8). The NbAiLab page mentions whisper.cpp GGML format is available.

4. **Piper from Rust** — shell out to CLI, or is there a C API we can bind? Need to check piper-phonemize + onnxruntime setup.

### Can resolve during development

5. **Echo cancellation** — does the speaker trigger wake word detection? Simplest fix: disable wake word during TTS playback. Better fix: subtract known output signal.

6. **Full-duplex audio** — can `cpal` capture and play simultaneously on the same device? Probably yes with separate streams.

7. **Streaming TTS** — can we start TTS before Claude finishes? Parse stream-json events, extract partial text, feed to Piper incrementally. Nice-to-have.

8. **Voice-based permission approval** — feasible but adds complexity. Start with auto-deny for non-whitelisted tools, add voice approval later.

9. **Wake word in Norwegian** — no pre-trained Norwegian wake words exist. Options: use English wake word, or train custom one via openWakeWord Colab.

## Build Plan (Incremental)

### Milestone 1: Audio pipeline
- [ ] cpal mic capture → ring buffer → 16kHz PCM stream
- [ ] Load openWakeWord ONNX models via `ort`, run inference on audio frames
- [ ] Detect wake word, print to console
- [ ] **Deliverable:** binary that listens and prints "Wake word detected!"

### Milestone 2: Speech capture + STT
- [ ] After wake word: use whisper-rs VAD (or Silero fallback) for speech boundary detection
- [ ] Capture audio frames until silence detected
- [ ] Feed captured audio to whisper-rs with nb-whisper model
- [ ] Print transcribed Norwegian text to console
- [ ] **Deliverable:** binary that wakes, listens, and prints transcription

### Milestone 3: Claude integration
- [ ] Shell out to `claude -p` with transcribed text
- [ ] Parse JSON response, print to console
- [ ] Session management (resume, project switching)
- [ ] **Deliverable:** voice → text → Claude → text response (printed)

### Milestone 4: TTS + audio out
- [ ] Piper TTS: text → WAV → playback via rodio
- [ ] Mute wake word during playback
- [ ] **Deliverable:** full voice loop — speak → hear response

### Milestone 5: Polish
- [ ] Permission hooks (voice approval or auto-deny)
- [ ] Project management voice commands
- [ ] Config file support
- [ ] Interruption handling (wake word during TTS cancels playback)
- [ ] Streaming TTS (start speaking before Claude finishes)
- [ ] Error handling and recovery (mic disconnect, Claude timeout, etc.)

## Non-Goals (for now)

- Home Assistant integration
- Phone/web remote access (Røst v1 handles this, can be added back later)
- Multi-room / satellite architecture
- Custom wake word training (use pre-trained for now)
- Wyoming protocol compatibility
- Android app
