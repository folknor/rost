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

## APP-004 - The dictation's tunables have no index, and several cannot be injected

- `src/dictation.rs`: `MAX_SECONDS = 300` is hard-coded into
  `config.endpoint(MAX_SECONDS)`, so no test can reach `End::Limit` without
  feeding 9375 frames. `dictation.rs` has no such test, and `listener.rs` has no
  tests at all.
- `boundary.rs` (in another crate, see VL-003): `PIECE_FRAMES`,
  `MIN_PIECE_FRAMES`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES`.
- `src/stt.rs`: `CONTEXT_MARGIN`, `NGRAM_SIZE`, `MAX_REPETITIONS`,
  `MAX_LETTERS_PER_SECOND`, the hallucination list, the unnamed `.min(10)`
  n-gram cap, and the unnamed `trimmed.len() < 30` (bytes) of the bracket rule.
- `src/pipeline.rs`: `QUEUE_LEN = 64` and `GAP_MARK = "[...]"`. `GAP_MARK` is a
  fixed string typed into the user's window when a piece fails, in a program
  whose output is otherwise only the user's words.
- `src/ydotool.rs`: `BASE_LIMIT`, `LIMIT_PER_BYTE`, `POLL_INTERVAL`.
- The VAD thresholds in `config.toml`.
- The wake word and enrollment tunables, which are scattered as well:
  `MAX_SAMPLE_SECONDS = 5`, headroom `0.05` and cap `2.0` inline in `enroll.rs`;
  `LENGTH_SLACK = 3` and the verbose cadence `6` in
  `detect.rs`, the latter inline; the enrollment VAD values (600 ms silence,
  200 ms minimum speech) in `VadConfig::for_enrollment` in `config.rs`, away
  from `enroll.rs`; the default classifier threshold `0.5`; the `> 0.01` print
  cutoff in `run_probe_wakeword`, which AGENTS.md restates; and the openWakeWord
  constants (normalisation `x / 10.0 + 2.0`, skipping 4 frames), which are
  inline literals with no name.

The pipeline hunter calls the placement defensible, since each const sits by
the code it explains and its doc comment is good. What is missing is an answer
to "what are the tunables". `QUEUE_LEN`'s comment reasons from a minimum piece
of 10 s that lives in another crate. With `MAX_SECONDS = 300`, a dictation has
at most 30 pieces, so the comment can go stale. Its worst case is about 115 MB
of f32 queued. Suggested: inject the limit (`DictationLimits`, or a field of
`VadConfig`); derive `QUEUE_LEN` from `MAX_SECONDS / MIN_PIECE_SECONDS + 1` with
a const assert; keep the detection and enrollment tunables in one struct owned
by config; name the model constants next to `rost-wake`'s third-party notice;
and add a `reference/tunables.md` or a re-exporting module. Enforcement: partial.
A test can compare the const names with the doc, and a const assert can hold
`QUEUE_LEN`. (app-pipeline 2.1, 2.2, 3.5, 8.2, 12; wake 2)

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

## APP-010 - Route device listings through the CLI result reporter

`src/audio.rs` emits microphone and speaker listings with `info!`.
`rost devices` needs the listing even when tracing is filtered out. Return
the listing to the command so it can report the result to stdout.

## APP-011 - Identify failed audio devices and report persistent wake faults upstream

Include the selected microphone in interruption logs and the sink in playback
failures. Decide how to tell the listener when the wake front end or a
classifier keeps failing and how often to report those counts. Associate VAD
fault diagnostics with the dictation ID as well as the failed frame count.

## APP-013 - VAD frame assembly and tail handling are separate across callers

`src/listener.rs` and `src/enroll.rs` each retain a partial frame.
`Silero::probabilities` pads its final frame with zeros. The live crate and
the live benchmark split input into frame-sized pushes. Review which callers
can share streaming frame assembly while keeping the tail policies: the
listener sends its tail into interrupted dictation, enrollment discards the
partial VAD frame, and whole-clip classification pads.

## APP-014 - Whisper and bench errors lose their subject

- `rost-whisper` builds `Error::Options` strings ad hoc. "invalid spectrogram
  range" omits the range and length, and `rules::not_numbers()` omits the
  window start, step and row. `prompt()` reports a text context too short to
  start a text as `Error::Model` although options cause it. `Error::Io`
  displays "cannot read" even for a failed seek, and `Error::Threads` omits the
  requested count. Use a structured `OptionError` and include the operation and
  relevant values.
- The bench calls `state.full(params, samples)?` and `context.create_state()?`
  without operation context. In `live`, `receive.recv()?` can surface a worker
  panic as a closed channel depending on ordering. Join the worker and report
  the panic. Include the value in "invalid slowdown" and the pass in "the
  passes gave different texts".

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

## APP-021 - Protect voice data outside the live transcription logger

- `ROST_DUMP_WAV` records outside dictations and uses default file permissions
  under the umask. Create dumps privately, including when replacing files.
- An invalid `PULSE_SERVER` setting can echo a hostname in the error.
- Add explicit coverage that both live benchmark scripts omit `--show-text`.
  The scripts already construct fixed argument sets without the flag, and the
  transcribe benchmark test already checks its entire argument list.

## APP-025 - Wake sound and embedding conversion comments need updating

The Rust doc comment on `AudioConfig::wake_sound` still describes only a WAV
path. At `EmbeddingExtractor::extract`, explain the conversion of normalized
float audio to openWakeWord PCM-16 units and why earlier server conversion
from s16 needs no special handling.

## APP-051 - Decide whether finished dictations can be withdrawn

Finished dictations are queued in FIFO order and the app logs when one is
queued for typing. Window focus can change before or during typing. Decide
whether the user should be able to withdraw a finished dictation and how to
identify it. Exercise any new policy with two dictations and a delayed worker.

## APP-146 - App call sites omit error context and dedupe retry text

The microphone reopen loop compares rendered errors. Compare the typed cause
so distinct messages for the same failure class can share the retry log policy.
Keep the full chain available in the warning. `EmbeddingExtractor::new`
should attach the mel and encoder model paths to their parse errors. The
wake classifier caller can attach the window's first frame when reporting a
scoring failure.

## APP-151 - Config lookup can report access errors as a missing file

`read_config` checks `Path::exists` before reading. That check returns false
on metadata errors such as permission denied, triggering the missing-file
instruction even when the caller needs to fix access. Read once and reserve
that instruction for `ErrorKind::NotFound`.
