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

Filed from the hygiene hunt. This file covers `src/`: the audio host layer, config, the pipeline, wake words and enrollment. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## APP-001 - The install layout is the working directory

- `config.toml` is read from the working directory.
- Every model default is relative: `./models/wake_word`,
  `./models/vad/silero_vad.onnx`, the `[stt]` model path, and in `rost-bench`
  the `live --silero` default `models/vad/silero_vad.onnx` and the `score`
  example in `bench.toml`.
- `enrollments/` is used relative to the working directory, and
  `Path::new("enrollments").join(format!("{name}.json"))` is spelled in both
  `enroll::run` and `detect::run`.
- A relative `wake_sound` resolves against the working directory too.

Relative paths inside `config.toml` resolve against the working directory, not
the config file's directory, so even a `--config` flag would not be enough.
`brokkr.toml` has `install = ["rost"]`. Started from a desktop launcher, a
systemd unit or `$PATH`, røst refuses to start ("config.toml not found in the
current directory"). Even with a config, the VAD refusal tells the user to
re-download a file they already have (see BUG-015). `enroll` writes user data
(voice embeddings, see APP-007) into whatever directory it was started in. When
run through `brokkr run`, that is a gitignored folder in the source checkout.

Suggested: `--config`, defaulting to `$XDG_CONFIG_HOME/rost/config.toml` and
then `./config.toml`. Resolve relative paths against the config file's parent
once at load, store them as `PathBuf`, and log the absolute paths. Enrollments
go to `$XDG_DATA_HOME/rost/enrollments` or a config key, with one
`enroll::path_for(name)`. Better still, `EnrollmentData::load`/`save` take a
name, not a path. Models go to a config-given absolute path or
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

`worker_loop` logs `Failed to type the dictation` at error level and moves on.
The user is looking at a window, not the journal, and gets no sound or
notification, and the text is not kept anywhere. The doc is right that it must
not be retyped, but it could be saved. If the worker thread panics (an engine
bug, say), `try_send` fails and every later dictation reports "The transcription
worker is stuck or gone", forever, without saying which of the two it was. The
`JoinHandle` is dropped, and nothing restarts the worker. A dictation lost to a
full queue also loses the jobs already queued for it, which is correct, but the
log does not say how much audio was thrown away. Suggested: write lost text
somewhere the user owns (`$XDG_STATE_HOME/rost/lost.txt`) or play an error
sound; keep the `JoinHandle`, check `is_finished()` when a send fails, and
report or respawn. Enforcement: a test once the worker can be tested (APP-008).
(app-pipeline 3.4, 4.1)

The design hunt (cli-io 1.6) adds why the pipeline can only log: `type_text`
returns `anyhow::Result<()>`, while its doc states the key fact ("the text must
not be typed again after an error, since part of it may already have
arrived") that nothing in the type carries. Three outcomes a caller could act
on: `NotTyped` (ydotool missing, reaper busy, memfd failure: nothing reached the
window, retrying or keeping the text is safe), `Partial { read, of }` /
`TimedOut` / `Failed(status)` (some text may be in the window, never retry), and
`Typed`. A `TypeError` enum lets `pipeline.rs` decide and the tests match
variants instead of substrings. The object around it is STR-054, the permanent
reaper failure BUG-107.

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

## APP-020 - Custom word enrollment does not reach the product

`EnrollmentData`, `dtw` and `detect::run` are used only by the `enroll` and
`detect` subcommands. `WakeWords`, the live path through `listener.rs`, loads
only openWakeWord ONNX classifiers through `WakeWordConfig.model`. Nothing in
`Config` can name an enrollment, and `listener.rs` never sees a DTW distance.
AGENTS.md lists "Custom word enrollment" as a key concept, and the `Enroll` help
says "enroll a custom wake/submit/cancel word", but an enrolled word can never
wake, submit or cancel anything. So the format versioning
(`ENROLLMENT_FORMAT_VERSION`, with four versions of history), the threshold
calibration and the atomic save all serve a side tool. The pipeline hunter
reached the same question from its side. Around it:
- `ENROLLMENT_FORMAT_VERSION` must be bumped when `EmbeddingExtractor` output
  changes, and a comment in `enroll.rs` and AGENTS.md are the only keepers. The
  golden test `wake_word_matches_onnx_runtime` is `#[ignore]` and compares with
  ONNX Runtime at a tolerance of 1e-3, so it would not catch a change that
  silently invalidates saved enrollments.
- `default_format_version` and `Header` exist only to give a friendlier refusal
  for version-1 files, which predate rost-wake and must be re-recorded anyway.
  That is a compatibility path for files nobody can still use.
- `EnrollmentData.name` is written and read but unused after loading (detect
  prints the CLI name), so a file renamed on disk keeps a stale inner name.
- `to_arrays` uses `copy_from_slice(&emb[..EMBEDDING_DIM])` and is safe only
  because `parse` checked the lengths, while `EnrollmentData` has public fields
  that let a caller build one that panics. The comment gives the reason
  ("arrays > 32 aren't auto-supported"), and that is also why the invariant is
  not structural.
- `from_arrays` is documented as "Convert" but also calibrates the threshold,
  and can fail for reasons a conversion does not suggest.
- `EnrollmentData::save` writes atomically (`.tmp` plus rename) without fsyncing
  the file or the directory. So "a crash mid-write can't corrupt" holds for a
  process crash, not for a power loss.
- `enroll::run` reads `std::io::stdin()` and writes stdout directly, which makes
  it untestable.
- The `dtw.rs` comment says normalisation matters because "detect.rs relies [on
  it] when sweeping query window sizes", which is its only reason.
- `detect.rs` shifts its window with `Vec::remove(0)`, O(n) per embedding.
- `rost-wake` has no `[[dependency_rule]]` in `brokkr.toml`, while every sibling
  library crate does. It depends on `anyhow` and `rost-onnx`. If it is meant to
  be shared like the others (AGENTS.md does not say), the rule is missing, and if
  not, nothing says so.

Decide: either wire enrollments in as a second detector kind behind `WakeWords`
(a `Detector` trait or enum with the same rising-edge semantics, configured
from `Config`), or treat `enroll`/`detect`/`dtw` as an experiment and move or
delete them. As it stands, it is code that carries no load, plus a doc claim
that is not true. If it stays: store the extractor files' fingerprints in the
enrollment and refuse a mismatch; add a test that fails when extractor output
changes without the version moving; parse into `Vec<Vec<Embedding>>` directly;
hand `enroll` a prompt or reader/writer; use a `VecDeque` for the window; add
the dependency rule. See BUG-002 through BUG-006 and BUG-023 for the defects in
this code. Enforcement: once it is wired in, a test that loads a config naming
an enrollment and drives `Listener`. Until then, nothing. (wake "the big one",
1, 4, 5, 6, 10; app-pipeline 8.3, 10.3)

The design hunt (cli-app 3.1, 1.8, lateral; wake-listen 1.8, 1.9, 2.11) reached
the same decision. If custom words are a product feature: move `dtw`, `Matcher`,
calibration and `EnrollmentData` (the format, not the file location) into
`roest::listen` or a `roest::custom` feature, make a DTW word a `Word` kind that
`WakeWords` scores alongside classifiers (it already gets the same embeddings),
and let config name `enrollment = "submit"`; `detect.rs`'s loop becomes
`WakeWords` plus an observer, and `REFRACTORY_EMBEDDINGS` gives way to the
classifiers' rise-across-threshold rule, since today detect has its own second
definition of "a word was heard" (below threshold and cooldown zero). If not,
drop the "wake/submit/cancel" wording; the CLI keeps only path resolution, the
prompt loop and printing. On the format: `samples: Vec<Vec<Vec<f32>>>` "for serde
compatibility" with widths re-checked at load and copied again in `to_arrays`
would be a serde adapter for `[f32; 96]` on `Embedding`, in memory
`Vec<Vec<Embedding>>`; `name` is a `String` where the caller holds a `WordName`;
`roest_cli::enroll::ModelIdentity` is a field-for-field serde mirror of
`roest::listen::ModelIdentity` joined by a `From` in `detect.rs`, which an
optional `serde` feature on `roest` removes; and rather than a comment saying to
bump `ENROLLMENT_FORMAT_VERSION`, a `wake::FRONT_END_VERSION` that `roest`
bumps, saved with each enrollment, moves the duty to the crate that can know
it. `from_arrays` clamps the threshold to `MAX_DISTANCE`, but a threshold at the
cap accepts everything: refuse a calibration whose worst held-out distance is
already near 2. The distance type is CON-013, the VAD divergence BUG-102.

## APP-051 - Decide whether finished dictations can be withdrawn

Finished dictations are queued in FIFO order and the app logs when one is
queued for typing. Window focus can change before or during typing. Decide
whether the user should be able to withdraw a finished dictation and how to
identify it. Exercise any new policy with two dictations and a delayed worker.
