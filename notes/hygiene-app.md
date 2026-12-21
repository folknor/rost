# Hygiene: the røst binary

1. An entry is removed entirely when completely resolved. No historical record
   stays here.
2. Stable IDs never change and are never reused; removal leaves a gap.
3. An entry adjudicated against, verified incorrect, or whose outcome is that no
   action is taken owes comments at the code sites it names - and, where the
   claim touches a documented contract, the relevant `reference/` or `docs/`
   page - before the entry is removed, so the finding is not hunted again.
4. Once all findings are resolved, the file gets deleted.
5. Finding IDs are never written into the code or other documents. They are
   stable only until this document is drained; the next hunt writes new ones,
   and they are never deduplicated through git history. Carry the context
   inline instead.

Filed from the hygiene hunt. This file covers `src/`: the audio host layer, config, the pipeline, wake words. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## APP-001 - The install layout is the working directory

- `config.toml` is read from the working directory.
- Every model default is relative: `./models/wake_word`,
  `./models/vad/silero_vad.onnx`, the `[stt]` model path, and in `rost-bench`
  the `live --silero` default `models/vad/silero_vad.onnx` and the `score`
  example in `bench.toml`.
- A relative `wake_sound` resolves against the working directory too.

Relative paths inside `config.toml` resolve against the working directory, not
the config file's directory, so even a `--config` flag would not be enough.
`brokkr.toml` has `install = ["rost"]`. Started from a desktop launcher, a
systemd unit or `$PATH`, røst refuses to start ("config.toml not found in the
current directory"). Even with a config, the VAD refusal tells the user to
re-download a file they already have (see BUG-015).

Suggested: `--config`, defaulting to `$XDG_CONFIG_HOME/rost/config.toml` and
then `./config.toml`. Resolve relative paths against the config file's parent
once at load, store them as `PathBuf`, and log the absolute paths. Models go to a config-given absolute path or
`$XDG_DATA_HOME/rost/models`. In the bench, make the flag required rather than
cwd-relative. Enforcement: config fields typed `PathBuf` and resolved in one
`Config::load`, a test that runs with another working directory, and a text rule
against `"./` path literals. (app-host 1.9, 6.3, 11.1, 11.2; app-pipeline 1.5,
6.2, 11.1; wake 1, 6, 11; vad-onnx 1.4, 11.1; live 11; bench-tooling 1.8, 11.2)

The design hunt (cli-app 1.5; cli-io 1.7) adds that the paths are `String` in
`WakeWordConfig::{model, models_dir}`, `VadConfig::model_path`,
`SttConfig::model_path` and `AudioConfig::wake_sound`, that
`config::DEFAULT_MODELS_DIR` is a `&str` that `wake_models_dir` turns into a
`Path` with an `.as_ref()` dance, and that `wake_sound` goes through
`SoundClip::load(&str)` to `Path::new`: `PathBuf` from config down.

## APP-007 - Sizes and formats inside the audio host layer have more than one spelling

- Chunk sizes: `CHUNK_SAMPLES = 512` (32 ms) in `audio.rs`, `FRAGMENT_MS = 32`
  in `pulse.rs` (chosen to match, not derived), and `chunks(160)` (10 ms) in
  both `run_probe_wakeword` and `run_probe_dictation`. The probes feed the
  listener 160-sample calls, while live capture feeds it 512-sample calls. So
  `probe-dictation` is not "everything but the microphone", and if the listener
  is sensitive to chunk size, the probe hides it (see APP-013 for frame assembly).
- Bytes per sample: `BYTES_PER_SAMPLE = size_of::<f32>()` and `const BYTES: u32 = 4`
  inside `bytes_in` in `pulse.rs`, plus `size_of::<f32>()` in `audio.rs`
  `read_audio`, all depending on `wire::FLOAT32_LE`.
- `wav_header(num_samples, sample_rate)` takes a rate, but every caller passes
  `SAMPLE_RATE`.

Suggested: one `CHUNK_SAMPLES` used by capture and probes, with `FRAGMENT_MS`
derived from it and the rate; a `SampleFormat` with `bytes()`. Enforcement: a
test that runs the listener at both chunk sizes and compares the events; beyond
that, review. (app-host 1.4, 1.5, 10.2)

The design hunt (cli-io 1.2, 2.3, 2.4; vad 2.7) found the same sizes and more
spellings of the format: `playback::AudioPlayer::new` encodes `f32` to LE bytes
itself (`to_le_bytes`), `wire::FLOAT32_LE`, `mono_float` and
`expect_mono_float` decide it in the wire layer, `pulse::take_samples` is a
byte-level helper exported for `read_audio`'s one use, and `Reader::format`
returns a bare `(u8, u8, u32)`. `audio::CHANNEL_CHUNKS = 256` says "8s", true
only with the 32 ms chunk, and `CHUNK_SAMPLES = 512` says "32ms", true only at
16 kHz. Its proposal: a `SampleSpec { format, channels, rate }` in `wire`, a
`pulse` API that takes and yields `&[f32]` / `Vec<f32>` with the byte buffer
and partial-sample carry inside the recording handle rather than in
`audio.rs`, and one `CaptureSpec { rate, chunk: Duration }` taken from the
consumer's requirement (`roest::vad::SAMPLE_RATE`), with chunk samples, fragment
bytes and channel depth derived from it. Whether `CHUNK_SAMPLES` equals
`FRAME_SAMPLES` on purpose is not said in the code. The `bytes_in` defect is
BUG-108 in `notes/bugs.md`.

## APP-015 - Typing failures and a dead worker are told only to the journal

The typist thread in `output.rs` logs `Failed to type the dictation` at error
level and moves on. The user is looking at a window, not the journal, and gets
no sound or notification, and the text is not kept anywhere. The doc is right
that it must not be retyped, but it could be saved. If the dictation driver's
owner or worker thread panics (an engine bug, say), the driver panics at drop
and the program ends, but until then `push` keeps accepting audio that nobody
reads and the output thread sees the updates stop, with nothing said. A
dictation abandoned because audio was refused (`OVERFLOW`) does not say how
much audio was thrown away. Suggested: write lost text somewhere the user owns
(`$XDG_STATE_HOME/rost/lost.txt`) or play an error sound; have the driver report
a dead thread as a terminal update and refuse `push`. (app-pipeline 3.4, 4.1)

## APP-018 - Verify the ydotool CLI and typing budget

The output worker polls child status against a deadline every 10 ms. A
child-exit notification could remove that polling. The byte-based budget
is calibrated for ydotool 1.0.4 defaults. Confirm supported versions and
choose whether to pass timing explicitly or detect it at startup. Verify
that `ydotool type --file -` works with the required keyboard layouts and
Norwegian letters. The test suite exercises stdin and deadlines with shell
commands. It does not exercise the installed ydotool CLI. The memfd
capability is checked when typing begins. Consider startup validation if
unsupported kernels are in scope. Audio deadlines live in W7 paths.

## APP-051 - Decide whether finished dictations can be withdrawn

Finished dictations are queued in FIFO order and the app logs when one is
queued for typing. Window focus can change before or during typing. Decide
whether the user should be able to withdraw a finished dictation and how to
identify it. Exercise any new policy with two dictations and a delayed worker.
