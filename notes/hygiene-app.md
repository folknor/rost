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

## APP-003 - Capture timeout settings and reopen timing remain fixed

Expose first-audio and idle timeouts through the audio configuration if users
need to tune them for their hardware. The capture reader already accepts these
timeouts and a boot-time clock internally. The daemon reopen interval is still
a fixed two seconds and has no injection point for testing retries.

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
- The 3 s diagnostic periods (APP-005) and the VAD thresholds in `config.toml`.
- The wake word and enrollment tunables, which are scattered as well:
  `MAX_SAMPLE_SECONDS = 5`, headroom `0.05` and cap `2.0` inline in `enroll.rs`;
  `LENGTH_SLACK = 3`, the 1500 ms refractory and the verbose cadence `6` in
  `detect.rs`, the last two inline; the enrollment VAD values (600 ms silence,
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

## APP-005 - The 3 s diagnostic window is spelled per detector and runs on wall time

`src/vad.rs` and `src/wakeword.rs` each hard-code `Duration::from_secs(3)`, keep
their own `Instant` and counters, and put the number into the message text
(`"VAD diag (3s window)"`, `"(3s window)"`), which will lie if it changes.
AGENTS.md documents "every 3 seconds" as one fact. Because the window reads
`Instant::now()`, `probe-dictation` (which goes through `Listener`, so
`SileroVad` and `WakeWordDetector`) logs one line per 3 s of CPU time rather
than per 3 s of audio, unrelated to positions in the recording. `detect.rs`
has a 1500 ms refractory on `Instant` too. Counting frames (93.75 per 3 s) or
embeddings (24 per refractory) would be deterministic and mean the same thing
live and from files, and then no clock is needed. `WakeWords::process` computes
the frame peak for diagnostics, and each of three detectors then folds it into
its own `diag_max_abs_audio`, so one value is tracked three times. `vad.rs`
resets `min_prob`/`max_prob` to the sentinels 1.0 and 0.0, which would log as
data for a window with no frames. Suggested: one `DiagWindow` helper that owns
the period in audio time and puts the value in a field, with the diagnostics
kept once in `WakeWords` with a maximum per word. Enforcement: the helper is the
only holder of the constant, and `disallowed_methods` on `Instant::now` outside
the audio and pulse modules. (app-pipeline 1.4, 6.1; wake 1, 6, other; vad-onnx
1.7, 3.2, 6)

## APP-006 - Device choice is a magic string, and devices are formatted three ways

The literal device name `"default"` is spelled in `config::default_str`,
`audio::choose_device` (`wanted == "default"`), `playback::AudioPlayer::new`
(`unwrap_or("default")` in a log) and the `ROST_TEST_OUTPUT` fallback. The rule
"the string default means the server's default" lives only in `choose_device`,
and a device whose name or description really is `default` can never be chosen.
`pulse::matching` uses `contains`, case-sensitively, on the description, so
`input_device = "M"` matches most devices, with only a warning. Device listings
are formatted in `list_devices` (`"{:?} ({})"`), in `choose_device`'s `names`
closure and in `AudioStream::reopen` ("Listening to {:?} ({})"). Suggested:
config deserialises into `enum DeviceChoice { ServerDefault, Named(String) }`,
and one `Display for Device`. Enforcement: the type. (app-host 1.7, 3.2, other)

## APP-007 - Sizes and formats inside the audio host layer have more than one spelling

- Chunk sizes: `CHUNK_SAMPLES = 512` (32 ms) in `audio.rs`, `FRAGMENT_MS = 32`
  in `pulse.rs` (chosen to match, not derived), and `chunks(160)` (10 ms) in
  both `run_probe_wakeword` and `run_probe_dictation`. The probes feed the
  listener 160-sample calls, while live capture feeds it 512-sample calls. So
  `probe-dictation` is not "everything but the microphone", and if the listener
  is sensitive to chunk size, the probe hides it (see also APP-013).
- Bytes per sample: `BYTES_PER_SAMPLE = size_of::<f32>()` and `const BYTES: u32 = 4`
  inside `bytes_in` in `pulse.rs`, plus `size_of::<f32>()` in `audio.rs`
  `read_audio`, all depending on `wire::FLOAT32_LE`.
- `wav_header(num_samples, sample_rate)` takes a rate, but every caller passes
  `SAMPLE_RATE`.

Suggested: one `CHUNK_SAMPLES` used by capture and probes, with `FRAGMENT_MS`
derived from it and the rate; a `SampleFormat` with `bytes()`. Enforcement: a
test that runs the listener at both chunk sizes and compares the events; beyond
that, review. (app-host 1.4, 1.5, 10.2)

## APP-009 - Subcommands require unrelated config, and enrollment has separate settings

- `src/main.rs` loads all config sections before dispatch. For example,
  `transcribe` requires `[wake_word]` and `enroll` requires `[stt].model_path`.
  The missing-file message lists the sections and points to the README.
- `detect --threshold` still accepts an unchecked DTW distance. In
  `src/enroll.rs`, `EnrollmentData` ignores unknown keys and the maximum DTW
  distance is repeated in construction and parsing.
- `VadConfig::for_enrollment` uses fixed 600/200 ms durations and takes only
  the model path from the configured VAD settings. Decide which enrollment
  settings should be configurable before exposing them.

## APP-010 - Subcommand results and diagnostics share stdout and tracing with no rule

- `run_probe_vad` sends its summary to `info!` and its frames to stdout, so
  `RUST_LOG=warn` loses the summary and keeps the frames.
- `run_probe_wakeword` sends both to stdout, except "Loaded WAV", which is
  `info!`.
- `run_transcribe` prints the text both with `info!` and with `println!`.
- `detect::run` prints everything with `println!`: the loaded templates, the
  threshold, "Listening...", distances and `>>> DETECTED`. Errors go through
  anyhow, and the AudioStream and extractor log through tracing, so the
  operator sees two formats interleaved. There is no tracing at all for the
  loaded enrollment, the chosen threshold or detections, so `RUST_LOG` controls
  nothing in `detect`.
- `enroll.rs` uses `println!`/`print!` for its interactive prompts.

Suggested rule: subcommand results go to stdout through one report module, and
diagnostics go through tracing. Enforcement: `print_stdout = "deny"` workspace
wide, with an `#[allow]` on the report module and the CLI modules, and denied
outright in `wakeword`, `embedding` and `dtw`. (app-host 3.1; app-pipeline 3.1;
wake 3)

## APP-011 - Log lines omit the dictation id, use levels without a rule, and flood on persistent faults

- No line carries the dictation id. "Wake word detected! Listening...",
  "Listening for wake word...", "Dictation finished", "Dictation abandoned" and
  "STT failed" all omit `self.dictation`, which is what ties them to the
  worker's lines. "Audio interrupted" does not name the device, and "Could not
  play the sound" does not name the sink.
- Errors are formatted inconsistently. `error!("STT failed: {e}")`,
  `warn!("The second transcription failed: {e}")` and `warn!("VAD error: {e}")`
  use `{e}`, while ydotool uses `{e:#}`. The wake warnings
  (`"Wake word front end error: {e}"`, `"Classifier error in {}: {e}"`)
  interpolate into the message, while neighbouring info lines use fields.
  `EmbeddingExtractor::new` logs a path in Debug format.
- Levels have no rule. A forced cut is `warn!`, a lost dictation `error!`. A
  lost microphone is `error!` at first, and the retries are `warn!`/`debug!`.
  A forced cut is logged in `Session::handle`, far from where the decision is
  made.
- Faults flood the log. A VAD frame error is a `warn!` on every frame, up to 31
  lines a second until `End::Fault` fires, with no count and no id. If the wake
  front end or a classifier keeps failing, `WakeWords::process` warns and resets
  on every 512-sample frame forever, with no rate limit, no escalation and
  nothing upstream told (`Heard::default()`). rost-vad's endpointer has a
  `Fault` end, and wake has no equivalent.
- Three wake diag lines go out at info every 3 s in normal operation. They drown
  the events someone needs, and they name the model but not its role (wake,
  submit or cancel), though one model file could serve two roles. "Score rose
  across threshold" is logged at info for every rise, including submit and
  cancel rises the listener ignores in its current state, and does not say
  whether the rise was acted on.
- `synthetic_probe` puts its label and value into the message, while `VAD diag`
  uses fields.

Suggested: a `tracing` span per dictation, entered in `Session` and the worker;
`{e:#}` for anyhow errors everywhere; persistent faults counted, logged first
and then periodically, and surfaced to `Listener`; the listener logs the action
and the detector logs at debug. Enforcement: the span carries the id
structurally. A brokkr text rule can flag `{e}"` inside `error!`/`warn!`. A test
with a failing input stream covers flooding. (app-host 3.3, 3.4; app-pipeline
3.3, 4.2; wake 3; vad-onnx 3.2)

## APP-012 - WAV writing and sample scaling are still separate

The shared recording WAV module and the playback-test fixture each construct a
PCM-16 header. The strict recording reader and dump writer use 32767 as
full scale, while the kernel benchmark and Whisper reference inputs use
32768. Decide which scaling contracts should be shared before changing
numerical inputs or combining the writers.

## APP-013 - Splitting audio into VAD frames is written five times, and the probes take other paths than production

`Silero::probabilities` pads the tail with zeros. `src/listener.rs` uses
`as_chunks::<FRAME_SAMPLES>()` and keeps a remainder, copying `partial` on every
call (`rest.to_vec()` after `mem::take`). `src/enroll.rs` uses
`split_first_chunk` with `partial = rest.to_vec()` per 512-sample frame, which
copies everything remaining on each frame. `rost-live/src/lib.rs` and
`rost-bench/src/live.rs` use `(pushed + FRAME_SAMPLES).min(len)`. Each decides
what to do with the remainder. `WakeWordDetector::score` is `pub` only so that
`run_probe_wakeword` can bypass `WakeWords`. The probe therefore exercises
another path than production: the wake word only, no submit or cancel, no
extractor shared among three detectors, no reset on error, and 160-sample
chunks instead of 512 (see APP-007). The `consume_hops` test supports
AGENTS.md's claim that chunk size does not matter, but the probe should still go
through `WakeWords` and report all three words. Make `score` private and
let `Stream::feed(&[f32]) -> impl Iterator<Item = Result<f32>>`
in rost-vad hold the partial frame. Enforcement:
structural. (vad-onnx 5.2; wake 7, 8; app-pipeline 12; app-host other)

## APP-014 - Errors are flattened to strings and lose their subject

- Capture: `Capture::read` stores errors as `String` (`format!("{e:#}")`) in a
  `OnceLock<String>`, `AudioStream` stores `Result<Capture, String>`, and
  callers get `anyhow!("{reason}")`. The error chain and any downcast to an
  `io::Error` kind are gone, and `main` dedupes by comparing formatted strings
  (`reason == last_reason`).
- The PulseAudio cookie: `cookie()` uses `.filter_map(|path| fs::read(path).ok())`
  and skips files of the wrong length, then falls back to `vec![0; 256]` without
  logging it. A permission error on a `PULSE_COOKIE` the user named explicitly
  looks the same as absence, and the user later sees only "access denied" from
  the server.
- `rost-onnx` has `Error(pub String)`, with no byte offset and no field path
  ("a field has the wrong type", "the file ends in the middle of a number").
  `rost-vad` flattens it with `map_err(|e| Error::Model(e.to_string()))` in two
  places, which loses `source()`. `Error::Model` and `Error::Options` are
  strings, so a caller cannot tell an unknown fingerprint (the wrong file) from a
  damaged file (download again) or non-finite weights without matching text.
  `Tensor::read` gives a FLOAT tensor with no data `Data::Floats(vec![])`,
  reported later as "has 0 elements, which does not fit its shape" rather than
  "has no data".
- `rost-whisper`'s `Error::Options` strings are built ad hoc at each site. "invalid
  spectrogram range" omits the range and the length, and `rules::not_numbers()`
  ("it gives scores that are not numbers") has no window start, step or row.
  `prompt()` returns `Error::Model` for a text context too short to start a
  text, which only options can cause. `Error::Io` displays "cannot read" even for
  a failed seek. `Error::Threads` does not say how many threads were asked for.
- Wake: `EmbeddingExtractor::new` propagates `Mel::read(...)?` and
  `Encoder::read(...)?` without the path (`WakeWordDetector::new` contexts
  both). `Classifier::score`'s "incorrect classifier window length" omits the
  lengths.
- The bench: `whisper_cpp` returns `state.full(params, samples)?` and
  `context.create_state()?` with no context. In `live`, `receive.recv()?`
  surfaces a panicked worker as "receiving on a closed channel", and which of
  the two the operator sees depends on ordering. "invalid slowdown" omits the
  value, and "the passes gave different texts" omits the pass.

Suggested: an `AudioError` enum (`Lost`, `TooSlow`, `ServerRefused { code }`,
`NotFound`), deduped by variant; an explicitly named cookie that cannot be read
is an error, and the handshake failure says which guessed paths were tried;
`rost_vad::Error::UnknownNetwork { fingerprint }` and
`Error::Damaged(rost_onnx::Error)` with a source; rost-onnx errors with offset
and field path; a structured `rost_whisper::Error::Options(OptionError)`; the
window's first frame in scoring errors; the bench joins its worker and reports
the panic. Enforcement: the types. Contexting at each site can only be reviewed.
(app-host 4.2, 4.4, 3.6; vad-onnx 3.1, 4.1, lateral; whisper-engine 3.2, 4.4;
wake 4; bench-tooling 4.3, 4.4)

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

## APP-017 - Wake detection resets on error three ways, and debounces two ways

"Reset on error so no window spans the gap" is implemented in
`EmbeddingExtractor::process` (resets itself), in `WakeWords::process` (resets
everything, which resets the extractor a second time) and in
`WakeWordDetector::process` (only that detector). `run_probe_wakeword` and
`detect::run` instead propagate with `?`, so the same error ends the probe and
is shrugged off live. After an extractor error, callers must drop the embeddings
they hold. That rule lives in a doc comment on `EmbeddingExtractor::process`,
not in the structure. A word counts as heard when `RisingEdge` sees the score
cross the threshold live, while `detect` uses a 1500 ms wall-clock refractory
and `window.clear()`, so there are two debounce policies. Suggested:
`WakeWords` as the only public entry, with the probe going through it; a
generation counter on embeddings; one debounce abstraction if enrollments are
ever wired in (APP-020). Enforcement: structural. (wake 5, 7)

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

- `src/main.rs` logs the transcript from the explicit `transcribe` command
  as well as printing it to stdout. Drop the log copy.
- `ROST_DUMP_WAV` records outside dictations and uses default file permissions
  under the umask. Create dumps privately, including when replacing files.
- Enrollment files contain voice embeddings and are written in plaintext
  relative to the working directory. Create them privately in an owned location.
- An invalid `PULSE_SERVER` setting can echo a hostname in the error.
- Bench text output is intentional for manual use. Prevent bench scripts from
  selecting text-printing modes and test the Lua argv contract.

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
