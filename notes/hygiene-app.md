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

## APP-002 - Environment variables have four resolution rules and are read at the moment of use

- `pulse::Connection::open` treats an empty variable as unset
  (`.filter(|v| !v.is_empty())`) and requires UTF-8 (`env::var`), so a non-UTF-8
  `HOME` silently disappears.
- `WavDump::from_env` uses `var_os` and treats empty as a path, so
  `ROST_DUMP_WAV=` gives the warning `could not open ""`.
- `RUST_LOG` goes through `EnvFilter::try_from_default_env().unwrap_or_else(..)`,
  which silently turns an invalid value into `info`.
- The test-only `ROST_TEST_INPUT`/`OUTPUT`/`SECONDS` use `env::var().ok()` with
  neither rule.

`PULSE_SERVER`, `PULSE_RUNTIME_PATH`, `XDG_RUNTIME_DIR`, `PULSE_COOKIE`,
`XDG_CONFIG_HOME`, `HOME` and `/proc/self` are read again on every
`Connection::open`, which means every reopen and every wake sound. The cookie
files are read from disk on every wake sound too. The chosen socket is never
logged on success. Suggested: one env helper (`var(name) -> Option<OsString>`,
empty means unset); every variable read once at startup into a struct; a
`pulse::Server::discover()` that resolves and validates the address and cookie
once, logs the chosen socket, and is handed to every `Connection`. For
`RUST_LOG`, tell "unset" apart from "invalid" and print the parse error to
stderr, since tracing is not up yet. Enforcement: `Connection::open` takes a
`&Server` and so cannot read the environment, and `disallowed_methods` bans
`std::env::var`/`var_os` outside the helper module. (app-host 1.13, 2.3, 3.6,
4.1, 6.3)

## APP-003 - The host layer's timings are scattered constants with no injection point

These are `REOPEN_INTERVAL` (`main.rs`); `OPEN_LIMIT`, `FIRST_AUDIO_TIMEOUT`,
`NO_AUDIO_TIMEOUT`, `CHUNK_SAMPLES` and `CHANNEL_CHUNKS` (`audio.rs`);
`FRAGMENT_MS`, `PREBUFFER_MS`, `MAX_FRAME` and `VERSION` (`pulse.rs`,
`wire.rs`); and `SERVER_LIMIT` (`playback.rs`). Some are protocol facts
(`VERSION`, `MAX_FRAME`), and some are tuning. `FIRST_AUDIO_TIMEOUT` is how long
a Bluetooth headset takes to wake, a fact about the hardware that a user would
want to raise. `audio::OPEN_LIMIT` and `playback::SERVER_LIMIT` (both 5 s) mean
one thing under two names. `FIRST_AUDIO_TIMEOUT` and `pulse/tests.rs::LIMIT`
have the same value with a different meaning.

Nothing can be injected. `a_microphone_that_stops_without_a_word_is_lost` sleeps
`NO_AUDIO_TIMEOUT / 2` and then waits out the full 2 s. A test of the
first-audio path would wait 5 s. The 2 s reopen loop cannot be tested.
`read_audio` reads `capture_time()` (`CLOCK_BOOTTIME`) and `Instant::now()`
directly, so the suspend handling, which the code goes to real lengths for, has
no test at all. `pulse::time_left`, `Connection::open` and `set_deadline` reach
the clock too.

Suggested: one `pulse::SERVER_LIMIT` owned by the client (`Connection::open`
takes no argument, so callers cannot spell their own); `Capture` takes a
`Timing { first, idle }` and a boot-time clock trait; a `[audio.timing]` config
section for the tuning values. Enforcement: `disallowed_methods` on
`Instant::now` in `audio.rs` and `pulse.rs`. A table in `reference/` that a test
checks against the constants. (app-host 1.6, 2.1, 2.2, 6.2)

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

## APP-008 - The interrupt counter is a process global that means both "cancel" and "the current dictation"

`INTERRUPT` in `src/main.rs` is reached through `crate::interrupt` and
`crate::is_interrupted` by the Ctrl+C handler, `Session` and the worker loop.
`Session::handle(Started)` bumps it to start a dictation, `Abandoned` bumps it
to cancel, a failed `send` bumps it, and Ctrl+C bumps it from the signal handler
thread while the main loop may be inside `Session::handle`. Whether this is safe
depends on the order of the calls: `Session.dictation` must come from the same
bump that starts the dictation, and every other bump must fall between
dictations or cancel the current one. After `Abandoned` or a failed `send`,
`Session.dictation` keeps the old id, so later pieces go out with a stale id
and the worker drops them silently. That is probably intended, but it is
implicit, and nothing is logged after the first error. The worker initialises
`dictation = 0`, the counter's starting value, where an `Option<u64>` would say
"none yet". Because of the global, `Session` tests cannot run in parallel, and
`worker_loop`, which also calls `ydotool::type_text` directly and needs a loaded
`Transcriber`, cannot be tested. Its rules have no test: skip stale jobs, check
again after transcribing, check a last time before typing, clear texts on a new
id. `probe-dictation` keeps its own `texts` and calls `pipeline::join`, but does
not model the staleness rule, the queue limit or where `GAP_MARK` goes across an
interruption. That is a second implementation of "pieces to typed text", and its
"typed:" line can differ from what is really typed.

Suggested: an `Arc<Interrupts>` or a cancel token per dictation, handed to
`Session`, the pipeline and the handler. A `Job` cannot be built without its
token. The worker is generic over a transcribe function and a typing sink, and
"pieces to typed text" is a pure function over events that the worker and the
probe share. This also fixes BUG-001. Enforcement: the type, and a text rule
against `static` atomics. (app-host 6.1, other; app-pipeline 2.4, 6.3, 7.1,
7.3, 13.3)

## APP-009 - Config values are accepted unchecked, and unknown keys are ignored

- `sound_volume` accepts negative values, NaN and values above 1.0, which are
  multiplied into the samples. Above 1.0 it clips on the float stream, or not,
  depending on the server.
- `wake_word.threshold` accepts any `f32`, so NaN, 5.0 or -1 give a word that
  never or always fires. So does `detect --threshold`.
- `silence_duration_ms` and the other durations accept zero.
- `[stt] vocabulary` is trimmed silently, so an entry with a stray comma comes
  out as "a,, b.".
- No config struct has `#[serde(deny_unknown_fields)]`, so a typo such as
  `silence_ms = 1500` is accepted and the default is used. The code default for
  `silence_duration_ms` is 3000, while `config.toml` says 2000. Two values exist,
  and the shipped file is the only thing keeping users on 2000.
- No test parses `config.toml`.
- `ClassifierManifest` and `EnrollmentData` ignore unknown keys as well.
  `deny_unknown_fields` is wrong for the openWakeWord manifest, which has other
  keys, but right for `EnrollmentData`.
- The DTW range `0..=2` is spelled in `from_arrays` (`.min(2.0)`), in `parse`,
  and in the `dtw.rs` docs.
- `VadConfig::for_enrollment` hard-codes 600/200 ms in code and copies
  `model_path` from the real config, so it is a second VAD config that nobody
  can set.
- The error for a missing config restates the schema ("Required sections:
  [audio], [wake_word], [vad], [stt]") and points at the README rather than at
  `config.toml`.
- `load_config()` runs before dispatch, so `transcribe` fails without
  `[wake_word]`, and `enroll` fails without `[stt].model_path`. The refusal
  names the wrong thing.

The precedent for doing this right is in the code already: `Threshold` has a
validating `Deserialize`, and `beam_size` is `NonZeroU8`. Suggested: newtypes
with validating `Deserialize` (a `Probability`, mirroring or reusing rost-vad's
`Threshold`, and a `CosineDistance`); `deny_unknown_fields` where it applies; a
test that parses the shipped `config.toml`; and configuration needs declared per
subcommand. Enforcement: the types, the serde attribute and the test.
(app-host 1.11, 2.4, 2.5, 2.6, 4.7; app-pipeline 2.5; wake 1, 5)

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

## APP-012 - PCM-16 WAV reading has three implementations that already disagree

- `src/main.rs` `read_wav_pcm16_mono_16k` truncates a cut-off chunk silently,
  accepts `data` before `fmt `, accepts zero samples, and requires 44 bytes (see
  BUG-010).
- `rost-bench/src/wav.rs` walks chunks, refuses a cut-off chunk, requires `fmt `
  before `data`, and refuses empty audio. Its doc says "scaled as røst scales
  it", which is true only because the copies happen to agree.
- symphonia, in `playback.rs`, decodes WAV for the wake sound.

On the writing side, `audio.rs` `wav_header` + `WavDump::write_samples` and the
`wav()` helper in the playback tests are further copies. Scaling disagrees: the
writer maps `1.0` to `i16::MAX` and clamps, the readers divide by `i16::MAX` (so
`i16::MIN` reads as -1.00003), and the kernel bench's `noise`, the
`rost-whisper/src/mel.rs` tests and `encoder/reference.rs` scale by `32768.0`.
The difference in truncation is a fact today: a damaged recording that røst's
`probe-dictation` or `transcribe` accepts is refused by the bench, and the other
way round for data before fmt. Suggested: one PCM-16 reader and writer with one
scaling rule, in a crate both depend on (a small `wav` module beside
`rost_whisper::SAMPLE_RATE`, or a shared util crate), or symphonia for every read
plus one writer. Enforcement: a round-trip test on the single module, and a text
rule on `i16::MAX)` divisions. (app-host 1.10; bench-tooling 1.10)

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
through `WakeWords` and report all three words. The `probe-dictation` closure
`report` always returns `true` to the listener, so the path where a dictation
has to be given up is never exercised. Suggested: a `Stream::feed(&[f32]) -> impl Iterator<Item = Result<f32>>`
in rost-vad that holds the partial frame; make `score` private. Enforcement:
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

## APP-016 - Losing the audio is handled three ways

The main loop retries forever at a fixed 2 s (`REOPEN_INTERVAL`), with logging
deduped by string (see APP-014). `detect::run` ends the command on the first
interruption (`audio_stream.recv()?`). `AudioStream::drain`, used by enroll,
tries once and defers the error. `AudioStream::start` does not retry at all, so
røst refuses to start if the microphone is unplugged at boot, but survives it
being unplugged a second later. `AudioStream` itself relies on `RefCell` borrow
order: `recv` holds `self.capture.borrow()` across a blocking channel `recv()`
while `reopen` does `capture.replace(..)`, and `dump.borrow_mut()` is taken while
`capture` is borrowed. It is safe only because `AudioStream` is `!Sync` and
nothing reopens from inside `recv`. A callback that re-entered would panic on
the borrow, and a future watchdog on another thread could not reopen. Every
caller has exclusive access, so the interior mutability has no reason to exist.
`Capture` shutdown works by shutting down a cloned socket, and `ended` is set
before the channel closes only because the thread sets it before dropping
`sender`, which is a comment, not a type. `AudioPlayer` threads are detached and
it has no `Drop`, so at shutdown a sound thread may still hold a connection.
`AudioStream::stop` is `drop(self)` plus a log. Suggested: one reopening
`recv` with backoff in `AudioStream` that all three callers use (or the
asymmetry at `start` stated), and `recv(&mut self)`/`reopen(&mut self)`.
Enforcement: the signatures, and making the plain `recv` private. (app-host 5.1,
7.1, 7.2, 7.3, 10.1; app-pipeline 4.3, 5.1)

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

## APP-018 - Three ways to wait for a deadline, and ydotool's assumptions taken as facts

`ydotool::run` polls `try_wait` every 10 ms against an `Instant` deadline, while
`pulse.rs` and `audio.rs` implement their own deadlines. `pidfd` with `poll(2)`,
or `wait_timeout`, would avoid both the polling and the 10 ms of latency.
`abandon` spawns one reaper thread per timed-out ydotool, so if `ydotoold` hangs
for good and `kill` cannot reap (D-state), every dictation leaks a thread and a
zombie. `LIMIT_PER_BYTE` comes from "ydotool 1.0.4 holds a key for 20ms and
then waits for 20ms". Other versions or `--key-delay` settings make the limit
wrong. A slower one gets killed mid-text, and the user sees part of a dictation
plus an error. The version is not detected. The limit is per byte while ydotool
types per character, which errs generously for æøå. `Command::new("ydotool")`
with `["type", "--file", "-"]` is fixed. On a host with ydotool outside `PATH`,
or a 0.x CLI, it fails with "is it installed", and the tests reach the private
`run` with `sh`, so `type_text` as a whole (its limit and the early return for
empty text) is never exercised. `libc::memfd_create` is `unsafe` FFI for
something `rustix::fs::memfd_create` or a file in `$XDG_RUNTIME_DIR` does
safely, and on a kernel without memfd it fails per dictation, not at startup.
See also F140 in `notes/findings.md`: from the upstream source, ydotool may not
type Norwegian letters at all. Suggested: an `Output` trait or a `TypeCommand`
from config (`[output] program = ...`) handed to `Pipeline`, which also gives
the worker a test seam; detect the version once at startup or pass
`--key-delay` explicitly so the assumption becomes a fact; one reaper; check
memfd at startup. Enforcement: tests. (app-pipeline 2.3, 5.2, 8.4, 11.2, 11.3)

## APP-019 - What whisper never sees is decided in three places, and the hallucination list holds dead entries

`Dictation::cut` drops quiet pieces, `Dictation::finish` drops a quiet rest,
`pipeline::join` drops empty texts, and `Transcriber` drops hallucinations. These
layers are not duplicates, and the comments explain each. But "what whisper
never sees, and what is never typed" is one rule with no home, which a
`reference/` entry would give it. `HALLUCINATION_PHRASES` lists `[MUSIC]`,
`[music]` and `[Music]`, `Subscribe` and `subscribe`, `you` and `You`, and more,
but `is_hallucination` compares with `eq_ignore_ascii_case`, so half the list
does nothing. Every bracketed or parenthesised entry under 30 bytes is also
caught by the generic bracket rule, so those entries are dead twice. The list
misleads anyone tuning it. Where the list came from is F311 in
`notes/findings.md`. `pipeline::transcribe` only logs and maps errors to `None`.
It exists so that `probe-dictation` can share it, which is load-bearing, but its
log line duplicates `Transcriber::transcribe`'s (APP-021). Suggested: one
lower-case entry per phrase and no bracketed entries, plus a unit test that
asserts no case duplicates and nothing the bracket rule already covers.
Enforcement: the test. The layering can only be documented. (app-pipeline 1.7,
5.3, 10.1, 10.2)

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

## APP-021 - Dictated text, voice data and the dump reach logs and disk unprotected

- `pipeline::transcribe` logs `info!("Transcribed: {text:?}")` at the default
  filter, and `Transcriber::transcribe` logs the same text at debug, so there
  are two lines for one event. Under systemd, or `brokkr run` with its output
  kept, everything the user says ends up in the journal, including passwords
  dictated into a field and private messages. `debug!("Filtered hallucination:
  ...")` logs text too.
- `run_transcribe` logs the transcription at info as well as printing it.
- The `ROST_DUMP_WAV` file is created with default permissions (`File::create`
  under the umask) and records everything the microphone hears, including
  outside dictations. It grows by about 115 MB an hour, and its header saturates
  at `u32::MAX` samples (about 74 hours), after which it lies.
- Enrollment files are voice embeddings of the user, which are close to
  biometric data, written in plaintext relative to the working directory
  (APP-001).
- `PULSE_SERVER` values are echoed in an error and may contain a hostname
  (minor). The cookie is never logged, which is good.
- In the bench, `main.rs` states that a recording's text must not reach stdout
  or stderr, which brokkr keeps. That holds for the `--json` paths. But `score`
  prints every answer and transcript, `live` without `--json` prints both texts
  on a mismatch and every update with `--show-text`, and `transcribe --show-text`
  prints the text. These are deliberate for humans outside brokkr, but nothing
  structural stops a bench script from passing `show_text`. The Lua allowlists
  are a good structural defence, and this is the remaining hole. It matters for
  the user's own `dump.wav`, which `transcribe --recording` still accepts.

Suggested: info logs only the length and timing, and text goes to debug or
behind an explicit `log_text = true`; one line per event; dump and enrollment
files created `0600` in owned locations; the bench's text-printing modes split
into separate subcommands. Enforcement: a test with a captured subscriber at
info asserting no line contains the transcribed text, and a Lua test asserting
`--show-text` never appears in any bench's argv. (app-host 8.3, 9.1, 9.2, 9.3;
app-pipeline 3.2, 9.1; whisper-engine 9.1; wake 9; bench-tooling 3.1, 9)

## APP-022 - The host layer takes Linux and PulseAudio layouts for granted in places it could detect

- The UID comes from the owner of `/proc/self`. Without procfs, or with
  `hidepid`, it is `None`, and the `/run/user/<uid>/pulse/native` candidate
  silently vanishes, rescued only when `XDG_RUNTIME_DIR` is set. `libc` is
  already a dependency, and `getuid()` is the direct answer.
- `CLOCK_BOOTTIME` is Linux-only. That is correct for this program, but
  `capture_time` should say so, since on another kernel it fails at the first
  packet with "Read the capture clock".
- `PULSE_SERVER` with a `{machine-id}` prefix is stripped without checking the
  machine id, so a list meant for several machines tries sockets meant for
  others. That is harmless for local paths. TCP is refused with a clear message.
- Cookie paths assume `$HOME/.config` when `XDG_CONFIG_HOME` is unset, which
  matches PulseAudio.
- `std::process::id()` is read inside the handshake, which is harmless.

(app-host 6.4, 11.3, 11.4, 11.5, 11.6)

## APP-023 - A test writes into cargo's build output, and tests assume a POSIX userland

`ydotool::tests::a_hanging_command_is_stopped` creates a tempdir with
`tempdir_in("target")`. That relies on the working directory being the crate
root, which is true under cargo, and writes into the build output directory,
which cargo owns. The project rule against `/tmp` makes this a deliberate
choice, but the proper owner is `env!("CARGO_TARGET_TMPDIR")`, which cargo
provides for exactly this purpose for integration tests (for unit tests,
`CARGO_MANIFEST_DIR` joined with `target`). The test also sleeps 2 s by design,
since the child's lifetime cannot be injected. The ydotool tests assume `sh`,
`wc`, `sleep` and `touch`, which is fine on Linux. Enforcement: a text rule
against `tempdir_in("target")`. (app-pipeline 11.4, 11.5)

## APP-024 - The PulseAudio client buffers without bound, and the wake sound has no size limit

`Connection::pending` collects every message that is not a reply while `request`
waits, with no limit. During `record` (corked) and device listing it stays small,
but `request` is bounded only by its deadline, so a server that floods
notifications (subscription events, or audio on a stream before the cork took
effect) fills it until the deadline, about 5 s of traffic. `Connection::buffer`
is bounded by `MAX_FRAME` (16 MiB) per frame, which is fine. `Message::Audio { channel }`
is never checked against the stream's channel in `recorded`, and only tests read
it. That is impossible today, with one stream per connection. The wire
validation is otherwise consistent: unknown commands are logged at debug and
ignored, damaged frames are errors, and tags are checked. `play` builds the
whole clip as bytes on every call (`audio: Vec<u8>`). The wake sound is any user
file, so a 10-minute MP3 is decoded fully into memory at startup and copied on
every wake. Suggested: drop audio in `request` and cap `pending`; a length cap
or refusal in `SoundClip::load`. (app-host 5.3, 8.1, 8.2, 8.4, 10.4)

## APP-025 - Stale examples, stray artefacts and a startup listing in the host layer

- `config.toml` has the commented example `wake_sound = "./sounds/wake.wav"`,
  but no `sounds/` folder exists. `AudioConfig::wake_sound`'s doc says "Path to
  WAV file", while playback accepts six formats.
- `dump.wav` and `server.log` sit in the repository root. `ROST_DUMP_WAV` has no
  default location, so dumps land wherever the user pointed it, typically the
  repo root. Check whether these are ignored. The suggested home is
  `recordings/` (which exists) or a documented scratch directory.
- `audio::list_devices()` runs at every daemon start on its own connection,
  which adds a server round trip and a full list to the log. It does make the
  devices discoverable, but there is no subcommand for it (`rost devices` would
  be the natural home), and the startup listing could go to debug.
- Exit code 130 is a bare literal in `set_ctrlc_handler` (a
  `const EXIT_INTERRUPTED`; see BUG-008).
- `values.index()?` is discarded in `record`, and the stream index and queue
  length are ignored. That is fine as protocol skipping.
- `EmbeddingExtractor::extract` scales f32 to the i16 range and rounds, to match
  openWakeWord's PCM-16 input, so audio the server already converted from s16 is
  quantised twice. That is harmless, and worth a comment.

(app-host 1.12, 10.3, 10.5, 10.6, 10.7; wake other)
