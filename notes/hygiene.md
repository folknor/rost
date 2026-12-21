# Hygiene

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

Filed from the hygiene hunt over eight scopes: app-host, app-pipeline, wake,
whisper-engine, whisper-kernels, vad-onnx, live and bench-tooling. Each entry
names the scope reports it came from, in parentheses. The hunters read the code
without running it, so nothing here is verified. The defects they found on the
way are in `notes/bugs.md`.

Several hunters noted what the build already enforces: the workspace clippy deny
list (casts, `unwrap_used`, `unwrap_in_result`, `float_cmp`, `too_many_lines`,
`let_underscore_must_use` and more), `deny(clippy::undocumented_unsafe_blocks)`
in `rost-whisper`, the `dependency_rule`s in `brokkr.toml`, the gremlin check,
and the compile-time `assert!(PIECE_FRAMES * FRAME_SAMPLES == LONGEST_CLIP)` in
`src/dictation.rs`. There is no `print_stdout` or `print_stderr` lint, no
`disallowed_methods` (`std::env::var`, `Instant::now` and `std::process::exit`
are unrestricted), no `clippy.toml`, and no text rule against literals. Many of
the entries below propose one of these.

## Values with more than one owner

### HYG-001 - The sample rate, the VAD frame, and seconds from samples are spelled everywhere

- Named constants: `audio::SAMPLE_RATE` (`u32`, private) in `src/audio.rs`,
  `rost_vad::SAMPLE_RATE` and `rost_whisper::SAMPLE_RATE` (both `usize`).
  `rost-live` imports the rost-vad one and `rost-bench`'s `wav.rs` the
  rost-whisper one, so one 16 kHz WAV path reads two owners.
- Bare `16_000`/`16000`/`16000.0` in `src/main.rs` (eight times across the
  probes and the WAV reader's `sample_rate != 16_000` check), `src/pipeline.rs`,
  `src/stt.rs` (`is_impossibly_long` writes `letters * 16_000` although the file
  imports `rost_whisper::SAMPLE_RATE`, plus four times in tests),
  `src/vad.rs` (`synthetic_probe`), `src/enroll.rs`, `src/pulse/tests.rs`, and
  `rost-bench/src/live.rs` (`const RATE: f64 = 16_000.0`).
- Seconds from samples, `x as f32 / 16_000.0`, is written by hand about ten
  times (six in `main.rs`, plus `pipeline.rs` and `enroll.rs`).
- The VAD frame: `run_probe_vad` writes `i as f32 * 512.0 / 16_000.0` twice,
  although `rost_vad::FRAME_SAMPLES` exists. `rost-bench/src/live.rs` advances
  the unclocked replay by a literal `0.032`, while the clocked replay in the same
  file uses `FRAME_SAMPLES`. `rost_vad`'s `lib.rs` defines `SAMPLE_RATE`,
  `FRAME_SAMPLES = 512` and `FRAME_MS = 32` as three independent literals. Prose
  restates the frame in other units: `attempt.rs` `MAX_GAP` ("0.32 s"),
  `cut.rs` `MIN_PAUSE` ("96 ms"), `clip.rs`, the `rost-vad` crate doc ("32 ms"),
  `boundary.rs` `MIN_WORD_GAP` ("320ms"), the `rost-live` doc (256 ms against
  `8 * FRAME_SAMPLES` in `preview.rs`).
- `rost-wake` assumes 16 kHz (HOP 80 ms, stride 160) without a constant saying
  so, and `WakeWords::process` accepts any slice.

None of these has diverged yet. If capture changed rate, the WAV reader would
still demand 16 kHz and the probes would print wrong times. If `rost-vad` ever
reported 256-sample frames, the probe's times would silently be off by 2x. The
duplication between the two library crates is forced, because they may not
depend on each other. What keeps those copies in step is meant to be a
`const _: () = assert!(rost_vad::SAMPLE_RATE == rost_whisper::SAMPLE_RATE)` in
each consumer that sees both (the app and `rost-live`), with the app's
`audio.rs` copy deleted. Suggested fixes: one app-level constant plus a
`seconds(samples)` helper; `FRAME_MS` derived from the other two or asserted;
`Silero::probabilities` returning times so callers have nothing to multiply;
prose reworded into frames. A `Samples`/`Seconds` newtype or an `Audio16k(&[f32])`
type was suggested by several hunters to make the rate explicit across crate
boundaries. Enforcement: the const asserts, plus a brokkr text rule that rejects
`16000`/`16_000`/`0.032` outside the defining files. (app-host 1.1, 1.2, 1.3;
app-pipeline 1.1, 1.6; wake 1, 11; vad-onnx 1.1, 1.2; live 1.6, 1.7, 11;
bench-tooling 1.6)

### HYG-002 - The 28 s clip and the 100-position context margin have many owners, and the production owner is private

The margin is spelled at least nine times:
- `src/stt.rs` `CONTEXT_MARGIN: usize = 100`, a private const in the binary,
  with the reasoning for the value
- `rost-live/src/job.rs` `preview_options`: the literal `margin: 100`, in encoder
  positions, which nothing says (see BUG-022)
- `rost-bench`: `transcribe.rs` `default_value_t = 100` with the doc "røst gives
  100", `encode.rs` `default_value_t = 100`, and `score.rs`
  `DEFAULT_MARGIN: u16 = 100`, which `live.rs` reads too
- `brokkr.d/bench.toml` `params.margin` default `"100"` on transcribe and encode
- `brokkr.d/bench_tests/transcribe.lua` and `encode.lua`, which expect
  `--margin 100`

The 28 s piece and the 1500-position window:
- `rost-live/src/boundary.rs` writes
  `PIECE_FRAMES = (28 * SAMPLE_RATE) / FRAME_SAMPLES` as a literal.
- `src/stt.rs` derives `LONGEST_CLIP` from `FULL_CONTEXT - CONTEXT_MARGIN`, and
  a test asserts it equals `28 * SAMPLE_RATE`.
- `src/dictation.rs` ties the two with a const assert, and a test asserts
  `PIECE_FRAMES == 875`.
- `rost-vad`'s `ClipOptions::default().max_ms = 28_000` is documented as "30 s,
  less what Whisper needs after the audio".
- `src/stt.rs` hard-codes `FULL_CONTEXT: usize = 1500`.
- `rost-whisper` holds the window in `loader/file.rs` (`WINDOW_SECONDS = 30`,
  and `check_contexts` refuses anything but 1500), in `mel.rs`
  (`BATCH_FRAMES = 3000`, a literal rather than derived) and in the `options.rs`
  doc.
- Prose says "28 s" and "at least 10 s" (`MIN_PIECE_FRAMES`) in the `rost-live`
  crate doc.

Only the app's copy derives from the margin. The commit "Keep two seconds of
Whisper margin after testing shorter contexts" shows the margin is a tuned
value. Changing `CONTEXT_MARGIN` would fail the røst build, which is good, but
the cause sits in another crate's file, and it would leave rost-vad's default,
rost-live's pieces and every bench at the old value. Meanwhile `bench.toml`
says "røst's silence after the audio". If the loader ever accepts another audio
context (distil or truncated-context models exist), `stt` computes the wrong
`LONGEST_CLIP` and nothing fails.

Suggested: `rost-whisper` exports the window positions (derived from the rate,
frame and position constants) and the longest clip that keeps its margin. stt
reads `engine.model().dims.audio_context` at load. rost-live derives
`PIECE_FRAMES` from it, which removes the binary's assert. `ClipOptions` stops
encoding a Whisper fact, and the caller hands `max_ms`. The docs describe the
rule, not the number. røst's transcription policy (margin, beam,
`suppress_non_speech`, language, the full-context retry) moves into a library
item that `src/stt.rs`, `rost-bench` and `rost-live` all read (see HYG-055).
Enforcement: structural, a const derived from the export. A `rost-bench` unit
test can parse `bench.toml` and assert `params.margin.default` equals the
policy. A grep rule can ban `1500` and `3000` outside `rost-whisper`'s
`lib.rs`. (app-pipeline 1.2; vad-onnx 1.3; live 1.2, 1.3; whisper-engine 1.2;
bench-tooling 1.1)

### HYG-003 - `boundary.rs` is compiled into two crates, and its frame buffer is kept in step by every writer

`src/dictation.rs` does
`#[path = "../crates/rost-live/src/boundary.rs"] mod boundary;`. So the file is
a private module of two crates at once, built against two dependency graphs
with two sets of `dead_code` and visibility rules. It can only use paths that
resolve in both (`rost_vad::...`), and an edit that compiles in one crate can
break the other in a way that is hard to read. Nothing in `rost-live` says that
the second crate exists. Its module doc and the `PIECE_FRAMES` doc ("the silence
that `stt` gives it") cite `src/stt.rs`, which belongs to a crate `rost-live`
does not depend on and that the second program does not have. The comment in
`dictation.rs` says the listener already owns the detector and only wants the
piece rules. That is a reason not to use `Live`, not a reason not to depend on
the crate.

`Boundary`'s `pub` fields `probabilities` and `threshold` are written directly
by `Dictation` and `Live`. Each keeps its own audio buffer in step with
`probabilities`: `Dictation::push`, `cut` and `remove_last_word`, and in `Live`,
`push`, `cut`, `end_before_submit` and the test helper `push_frames`. `Live`
also derives "a frame is done" from `probabilities.len()` against
`audio.len() - open`. Nothing structural ties the two lengths together.

Suggested: export `Boundary` from `rost-live` as public API and have `rost`
depend on it, or move the piece rules (`PIECE_FRAMES`, `MIN_PIECE_FRAMES`, word
gap, cut policy) into `rost-vad` next to `cut_point`, which both consumers
already depend on. Let `Boundary` own both the frames and the samples (methods
`push_frame`, `cut`, `truncate_to`, or a `Boundary<T>` generic over the
per-frame payload). Meanwhile a `debug_assert_eq!` on the lengths would catch
drift. Enforcement: a brokkr text rule that bans `#[path = "../crates` in
`src/`, and the structural ownership. (app-pipeline 1.3, 7.2; live 1.1, 7.3)

### HYG-004 - Tests reach the downloaded models through fixed paths relative to the crate

- `src/embedding.rs` tests join `CARGO_MANIFEST_DIR` with `models/wake_word`.
- `crates/rost-wake/src/tests.rs` uses `CARGO_MANIFEST_DIR/../../models/wake_word`
  and hard-codes the file name `hey_jarvis_v0.1.onnx`.
  `all_installed_words_give_a_score` iterates whatever the host has installed,
  so what it means changes from host to host.
- `rost-vad/src/silero.rs` uses `MODEL = CARGO_MANIFEST_DIR/../../models/vad/silero_vad.onnx`.
  `golden.txt` was made from version 6.2.1 specifically. If another accepted
  file (6.3) sits at that path, `silero_gives_what_onnx_runtime_gave` fails at
  1e-4, even though the file is accepted (the doc says 6.3 differs by up to
  7e-4 at -60 dB). Nothing but prose records which file the golden data needs.

Each path assumes the crate lives two levels under this workspace with `models/`
beside it. When a crate is vendored into the second program, the ignored tests
point at nothing and fail with a panic about "the model". The copies across
crates cannot be shared (there is no test helper crate), and nothing keeps them
in step. Suggested: an environment variable per model directory, defaulting to
the workspace path, with a skip message when it is absent. The golden test
should check the fingerprint first and say which file it needs. Enforcement:
the tests themselves, and a text rule on the path literals. (wake 1, 11;
vad-onnx 1.4, 2.3, 11.2; app-host 11.7)

### HYG-005 - The install layout is the working directory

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
(voice embeddings, see HYG-017) into whatever directory it was started in. When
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

### HYG-006 - Environment variables have four resolution rules and are read at the moment of use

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

### HYG-007 - The host layer's timings are scattered constants with no injection point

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

### HYG-008 - The dictation's tunables have no index, and several cannot be injected

- `src/dictation.rs`: `MAX_SECONDS = 300` is hard-coded into
  `config.endpoint(MAX_SECONDS)`, so no test can reach `End::Limit` without
  feeding 9375 frames. `dictation.rs` has no such test, and `listener.rs` has no
  tests at all.
- `boundary.rs` (in another crate, see HYG-003): `PIECE_FRAMES`,
  `MIN_PIECE_FRAMES`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES`.
- `src/stt.rs`: `CONTEXT_MARGIN`, `NGRAM_SIZE`, `MAX_REPETITIONS`,
  `MAX_LETTERS_PER_SECOND`, the hallucination list, the unnamed `.min(10)`
  n-gram cap, and the unnamed `trimmed.len() < 30` (bytes) of the bracket rule.
- `src/pipeline.rs`: `QUEUE_LEN = 64` and `GAP_MARK = "[...]"`. `GAP_MARK` is a
  fixed string typed into the user's window when a piece fails, in a program
  whose output is otherwise only the user's words.
- `src/ydotool.rs`: `BASE_LIMIT`, `LIMIT_PER_BYTE`, `POLL_INTERVAL`.
- The 3 s diagnostic periods (HYG-014) and the VAD thresholds in `config.toml`.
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

### HYG-009 - rost-vad's frame-level knobs are private, and options are validated at different times by different rules

These are the tunables: `Threshold::default` 0.5 and the `is_quiet` rule (0.15
below, or half) in `threshold.rs`; `MAX_GAP = 10` frames in `attempt.rs`;
`MIN_PAUSE = 3` frames in `cut.rs`; `MAX_SAMPLE = 100.0` in `silero.rs`; the
`ClipOptions` defaults; and the app's defaults (silence 3000, minimum speech
250, no speech 5000) and enrollment overrides (600, 200). `MAX_GAP`, `MIN_PAUSE`
and the quiet offset cannot be injected. `Attempt` is shared by `Endpointer`
and `speech_ranges`, so tuning click rejection means editing the library, and a
test that wants another gap has to accept 10. The options are in milliseconds,
these are in frames.

`Threshold` validates when built. `ClipOptions` is validated on every
`speech_ranges` call, and only for `max_ms / 32 / 3 > 0`. `EndpointOptions` is
never validated: `Endpointer::new` is infallible, accepts `max_ms` below
`no_speech_timeout_ms`, and turns a `silence_ms` of 0 into one frame through
`frames()`'s `max(1)`, while the app's `max_seconds * 1000` can overflow `u32`.
`frames()` rounds down with a floor of 1, but `speech_ranges` computes `padding`
as `padding_ms / FRAME_MS` with no floor. 0 is allowed there by design, but by a
second rule. Suggested: `ClipOptions::new` and `EndpointOptions::new` returning
`Result` and holding frame counts; the frame-level knobs as fields with one
default; a `frames_from_ms` const fn. Enforcement: the types. (vad-onnx 2.1, 2.2)

### HYG-010 - rost-live's piece and preview policy are private consts, partly unnamed, and the bench cannot sweep them

- `boundary.rs`: `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP` (a raw 10
  with "320ms" in prose, unlike its neighbours, which are written as
  `seconds * SAMPLE_RATE / FRAME_SAMPLES`), `MAX_WORD_FRAMES`.
- `preview.rs`: `PREFER` (6 s), `ROLL` (8 s) and `LIMIT` (10 s) are named. The
  3-frame pause test, the 10-frame lead-in (`first - 10`), the 4-frame minimum
  job (`4 * FRAME_SAMPLES`) and the 8-frame hold for agreement are not.
- `lib.rs` `prepare`: `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES` is a 2 s
  head start before a forced cut. It equals `MAX_WORD_FRAMES` by coincidence and
  means something else (call it `CUT_HEAD_START`).
- `job.rs` `preview_options` overrides the caller's search, timestamps, fallback
  and audio context with greedy search, no timestamps, no fallback and
  `Fit { margin: 100, minimum: 0 }`.

Only `Threshold` is injected, through `Live::new`. A second program that wants
beam previews or a smaller margin has to fork the crate. `brokkr bench live`
measures exactly the latency and revisions these knobs trade, but cannot sweep
them. The lead-in subtraction cannot underflow only because
`ROLL / FRAME_SAMPLES` (250) is above 10. Lowering `ROLL` or making the lead-in a
tunable would underflow it (a panic in debug, a wrap in release). Suggested: a
`LiveOptions` (piece policy plus preview policy) with documented units, passed
to `Live::new`, and bench flags or a TOML for it. `PIECE_FRAMES` and
`MIN_PIECE_FRAMES` may stay fixed, since they define the rule røst types by. Use
`first.saturating_sub(LEAD_IN)`, or a const assert `LEAD_IN < ROLL / FRAME_SAMPLES`.
Enforcement: the struct, the const assert. (live 1.4, 1.7, 2.1, 2.2, 2.3)

### HYG-011 - `MAX_WORD_FRAMES` restates a fact owned by rost-wake

How much audio an openWakeWord classifier looks at (2 s) belongs to `rost-wake`.
`rost-live` cannot depend on `rost-wake`, because the second program does not
use it, so the value has to be duplicated, and nothing keeps the copies in step.
The binary depends on both and could carry a const assert that `rost-wake`'s
window `<= MAX_WORD_FRAMES * FRAME_SAMPLES`, if both export the constant. (live 1.5)

### HYG-012 - rost-whisper's quality and pool tunables have no index, and recovery's are inline

- `Thresholds` in `options.rs` holds avg_logprob -1.0, no_speech 0.6 and entropy
  2.4, along with the default ladder.
- `decoding/search.rs`: `TAIL = 32`, `LONGEST_PHRASE = 8`. `decoding/rules.rs`:
  `LATEST_FIRST_STEP = 50`. `decoding.rs`: `TOO_SHORT = 10`. `Engine::transcribe`'s
  doc restates "ten or fewer", where it should link the const.
- Draft verification: `.take(room.min(32))` in `decode_one`, and the doc of
  `decode_window_with_draft` says "up to 32". That is an unrelated 32, next to
  `TAIL`.
- The fallback batch cap: `fallback_temperatures.len().min(8)` in
  `Pass::stream`. Its comment says the default ladder fits in one batch, but the
  ladder (5 entries) lives in `options.rs` and the 8 in `engine.rs`. The 8
  silently decides how many sampling attempts share a pass.
- Recovery (`engine/recovery.rs`) is quality-defining, but neither options nor
  named consts. It has `GAP = 300` frames, `avg_logprob >= -0.5` in `credible`
  (a log-probability threshold of the same kind as `Thresholds::avg_logprob`, in
  another file), `high > low * 16.0`, `high * 100.0 >= loud`, 1 s of slack
  (`end + 100`), a 200 ms pause (`i - 10..i + 10`), "10 dB"
  (`energy(cut) / 20.0 <= loud / 10.0`), `after.len() < before.len() + 3`, "miss
  at most two" in `retains`, and the function-local `const SPAN = 8`.
  Recovery can only be switched off indirectly (set `max_tokens`, or turn off
  timestamps), which changes other behaviour too.
- `mel.rs`: `TASK_FRAMES`, `BATCH_FRAMES`. `pool.rs`: `SPIN = 2 ms`,
  `SPIN_HARD = 50 us`, the region's yield after 4096 spins. These were tuned for
  what the decoder does between two steps on this host. On the slower non-AVX2
  CPU 2 ms may be too short, and on a laptop on battery it is pure burn.
- The `fallback_temperatures` doc in `options.rs` has one line far longer than
  the others, and it describes how recovery is coupled, which belongs on a
  recovery option.

Suggested: a `RecoveryOptions` (or `recovery: Option<Recovery>`) in
`TranscribeOptions` with the literals as named fields; `DRAFT_TOKENS` and the
batch cap named next to the ladder; the pool spins in `EngineOptions` or a
`PoolOptions`; and one `reference/` table of tunables that points at each const.
Enforcement: a test that `Recovery::default()` matches the table, and a test
that the default ladder fits the batch cap. That every magic number is named
cannot be enforced, since clippy has no lint for float literals.
(whisper-engine 1.5, 1.6, 1.7, 2.1, 2.3, other)

### HYG-013 - "Letters per second nobody says" and repetition are implemented independently

- 20 letters a second: `engine/recovery.rs` `credible` has
  `letters * 100 <= frames * 20` inline and unnamed. `src/stt.rs` has
  `MAX_LETTERS_PER_SECOND = 20` in `is_impossibly_long`. Both count
  `char::is_alphanumeric`. The `TAIL` doc in `decoding/search.rs` describes the
  app's copy ("røst decodes a whole clip again at the full context when it has
  more letters than can be said"). So the library cites its consumer's behaviour
  as part of its own safety argument, which contradicts `lib.rs`'s statement
  that the crate "knows nothing about any program's configuration", and it goes
  stale when stt changes.
- Three repetition detectors with unrelated parameters: token tail `TAIL = 32`
  with `LONGEST_PHRASE = 8` in search, the word span `SPAN = 8` in recovery, and
  word n-grams of 3 to 10 with `MAX_REPETITIONS = 2` in stt. The two 8s look
  related, and nothing says whether they are.
- `src/stt.rs` drops bracketed or parenthesised segments under 30 bytes, while
  `suppress_non_speech = true` (set by stt) already suppresses the bracket and
  parenthesis tokens at the start of a word. The two layers overlap, and nothing
  says which is meant to catch what.

Suggested: one `pub const MAX_LETTERS_PER_SECOND` or a
`Transcript::is_implausibly_fast()` helper in `rost-whisper` that both use, with
the `TAIL` doc naming the helper; the repetition parameters in one module with a
doc that says how they relate. Enforcement: the shared symbol. The relation of
the repetition parameters cannot be enforced. (whisper-engine 1.3, 1.4, other)

### HYG-014 - The 3 s diagnostic window is spelled per detector and runs on wall time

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

### HYG-015 - Three FNV-1a fingerprints and two copies of "a known network's weights"

FNV-1a with the same offset basis and prime is implemented in
`rost-wake/src/file.rs`, `rost-vad/src/file.rs` and `rost-bench/src/digest.rs`.
The bench spells the prime `0x0100_0000_01b3`, the others
`0x0000_0100_0000_01b3`. The blanking policies differ:
- rost-vad blanks raw FLOAT tensors whose name ends with one of `WEIGHTS`,
  across all graphs (`graph.all()`), and `ends_with` also catches names such as
  `foo_stft.forward_basis_buffer`.
- rost-wake's `file::fixed` blanks raw FLOAT tensors with any dimension above 1,
  in the top graph only (`graph.tensors()`).

So rost-wake's doc "As in rost-vad" is already false in two ways. Both blanking
loops compute offsets with `values.as_ptr().addr() - file.as_ptr().addr()`,
which is correct only if the graphs were parsed from that very slice. Called
with a copy, it underflows or indexes out of bounds. Both skip weights stored
as `Data::Floats` (packed `float_data`), so a retrained export that stores them
that way would get a fingerprint that includes the weights and be refused,
contrary to the doc "With another training of the same network it stays the
same".

The check that follows is also written twice. rost-vad's `read` + `weight`
matches by name suffix and refuses two matches, while rost-wake's `fixed` +
`weights` uses exact `graph.tensor(name)`. The error texts differ ("{name} is
missing" against "missing tensor {name}", "not finite" against "non-finite
weight"). `file::fixed` reports the found hash but not the expected one.
Suggested: `rost-onnx` records each tensor's byte range at parse time, and
offers `Tensor::raw_range()`, a `fingerprint(file, |name, tensor| blank?)`
helper (or `Model::fingerprint`) and a `Weights::get(name, shape)` that checks
finiteness. rost-onnx's crate doc already says programs use it "to check that a
file holds the network they know". Enforcement: one function, and a text rule
banning `cbf2_9ce4` outside rost-onnx. (wake 1, 4; vad-onnx 1.5, 5.1, 7.1,
lateral)

### HYG-016 - Device choice is a magic string, and devices are formatted three ways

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

### HYG-017 - Sizes and formats inside the audio host layer have more than one spelling

- Chunk sizes: `CHUNK_SAMPLES = 512` (32 ms) in `audio.rs`, `FRAGMENT_MS = 32`
  in `pulse.rs` (chosen to match, not derived), and `chunks(160)` (10 ms) in
  both `run_probe_wakeword` and `run_probe_dictation`. The probes feed the
  listener 160-sample calls, while live capture feeds it 512-sample calls. So
  `probe-dictation` is not "everything but the microphone", and if the listener
  is sensitive to chunk size, the probe hides it (see also HYG-024).
- Bytes per sample: `BYTES_PER_SAMPLE = size_of::<f32>()` and `const BYTES: u32 = 4`
  inside `bytes_in` in `pulse.rs`, plus `size_of::<f32>()` in `audio.rs`
  `read_audio`, all depending on `wire::FLOAT32_LE`.
- `wav_header(num_samples, sample_rate)` takes a rate, but every caller passes
  `SAMPLE_RATE`.

Suggested: one `CHUNK_SAMPLES` used by capture and probes, with `FRAGMENT_MS`
derived from it and the rate; a `SampleFormat` with `bytes()`. Enforcement: a
test that runs the listener at both chunk sizes and compares the events; beyond
that, review. (app-host 1.4, 1.5, 10.2)

## Configuration nobody can trust

### HYG-018 - The interrupt counter is a process global that means both "cancel" and "the current dictation"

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

### HYG-019 - Config values are accepted unchecked, and unknown keys are ignored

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

## Channels

### HYG-020 - Subcommand results and diagnostics share stdout and tracing with no rule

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

### HYG-021 - Log lines omit the dictation id, use levels without a rule, and flood on persistent faults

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

### HYG-022 - PCM-16 WAV reading has three implementations that already disagree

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

### HYG-023 - Engine decisions that explain lost words are not reported to the operator

`rost-whisper` and `rost-live` have no logging, by design, and `brokkr.toml`
keeps `rost-whisper` free of dependencies. But they make decisions that someone
debugging "it dropped my words" needs to see, and return only some of them:
- `rost-whisper`: `Work.recovery_halves` counts recovery attempts, but not
  whether one was accepted or which test (`credible`, `recovers`, `retains`)
  rejected it. A window dropped as silence (`Session::finish` with
  `silent() && unlikely()`) is counted nowhere. `Work.fallbacks` counts the
  attempts started, not the temperature that won. A text cut by `max_tokens` or
  the context limit, or stopped by `repeats_tail`, is not reported. When
  `Spectrogram::section` falls back to a full recompute because `try_lock`
  failed, it reports `reused = 0` with no other signal.
- The chosen ISA and thread count are never logged. The app has no call to
  `isa()` under `src/`. A silent fall to `Scalar` on the second program's
  AVX-only CPU (XSAVE disabled in the OS, a VM masking AVX) would cost many
  times the run time with nothing saying why. `physical_cores()` does not say
  whether it counted from sysfs or fell back to logical CPUs (HYG-040).
- `rost-live`: `frame_done` swallows detector errors
  (`d.push(frame).ok()`) into "not quiet". That is the safe direction for the
  final text, and the crate doc makes it policy, but a detector that fails on
  every frame turns into "no frame is ever quiet": nothing is shown (previews
  need `is_speech`), every cut is forced, no piece is dropped, and there is no
  signal. `Live::cut` throws away `Cut::in_pause`, which `Dictation` exposes as
  `Piece::forced`, so the second program cannot tell whether a word may have
  been split. Dropped quiet pieces and jobs cancelled by a cut or a candidate
  change are not reported. `pieces()` yields bare ranges.
- `rost-vad`: `Silero::load` reports which known fingerprint or version it found
  only on refusal. On success the app logs "Loading" and "loaded", without the
  version, which is the most useful fact when a user swaps model files.

Suggested: without a logging dependency, return the facts. `Work` or a
per-window `WindowReport` in `Transcript` gets `silent_windows`,
`recovery_accepted`, `stop_reason` and `winning_temperature`. `Compute` gets a
one-line `Display` of ISA and threads, and every consumer logs it once at load.
`Snapshot` or a `pieces()` item type carries `forced`, `dropped_quiet` and a
detector-failure count or first error. `Silero::version()` exists. The app logs
all of these through tracing. Enforcement: a test per stop reason, the API
shape, and a text rule flagging `.ok()` that discards a `Result` in production
code (the workspace denies `ok_expect` and `let_underscore_must_use`, but
nothing flags `.ok()`). That the load line exists cannot be enforced
mechanically. (whisper-engine 3.1, 11.1; whisper-kernels 3.1; live 3.1, 4.1,
lateral; vad-onnx 3.2)

### HYG-024 - Splitting audio into VAD frames is written five times, and the probes take other paths than production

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
chunks instead of 512 (see HYG-017). The `consume_hops` test supports
AGENTS.md's claim that chunk size does not matter, but the probe should still go
through `WakeWords` and report all three words. The `probe-dictation` closure
`report` always returns `true` to the listener, so the path where a dictation
has to be given up is never exercised. Suggested: a `Stream::feed(&[f32]) -> impl Iterator<Item = Result<f32>>`
in rost-vad that holds the partial frame; make `score` private. Enforcement:
structural. (vad-onnx 5.2; wake 7, 8; app-pipeline 12; app-host other)

## Errors

### HYG-025 - Errors are flattened to strings and lose their subject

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

### HYG-026 - Library crates abort on input that callers or model files control

- `rost-vad`: `speech_ranges` does
  `assert_eq!(probabilities.len(), samples.div_ceil(FRAME_SAMPLES))`, although
  it is public and already returns `Result`. `cut_point` does
  `assert!(earliest < probabilities.len())`, and rost-live calls it with
  computed windows (`ROLL / FRAME_SAMPLES` against a slice of
  `LIMIT / FRAME_SAMPLES`), so correctness rests on rost-live's constant
  arithmetic. The subtractions in `speech_ranges` rely on stretches being
  ordered and disjoint, which holds by construction but is not checked.
- `rost-live`: `push` asserts `samples.is_empty() || !self.ended` ("audio after
  the end"). In the second program, an audio callback that arrives after the
  user stops would bring the process down, while `end()` tolerates being called
  twice. The `expect("a whole frame")` in `frame_done` is an internal invariant
  and fine. `Preview::missing` indexes
  `boundary.probabilities[(start - open)/F..(through - open)/F]`, relying on
  `through <= arrived`.
- `rost-whisper`: `Spectrogram::section` slices `self.samples[range.clone()]`
  and its only caller checks the range first, so one validation has two owners.
  `recovery::frame` uses `expect("within one window")`, which holds only because
  `cut` clamps segments. `Mel::new` is a `pub` constructor that asserts.
  `draw` in `decoding/search.rs` starts at `token = 0` and returns it (`"!"` in
  GPT-2 vocabularies) when no weight is above zero. That is safe today only by
  reasoning across three functions.
- The kernels assert on model-file content instead of the loader refusing it:
  `encode` asserts `conv1.weight.cols() == CONV_KERNEL * bins`. `Gemm::audio`
  indexes `caches[0]` (zero decoder layers panics) and asserts
  `weight.rows() == caches.len() * 2 * state`. `Inputs::audio` splits by
  `stack.weight.rows() / (2 * state)`, which floors silently. `KeyValues::with_format`
  asserts `state.is_multiple_of(heads)`. Only `Matrix::from_q5_0` refuses (q5_0
  columns a multiple of 32). The loader is the neighbour scope and should
  confirm which of these it covers.
- `Decoder::check_prompt` and `check_tokens` assert. Whether a caller's initial
  prompt plus previous text can push past `context_limit` was not verified from
  the kernels scope.

Suggested: refusals (`Error::Options`) or clamping on public entry points, the
range check moved into `section`, `draw` returning `Result` or a `debug_assert`,
and one `ModelShape::validate` in the loader that states every invariant the
kernels assert and returns `Error::Model`, with the kernel asserts kept as
backstops. Enforcement: clippy's `missing_panics_doc` on the library crates'
public surface; a text rule against `assert!`/`panic` outside `#[cfg(test)]` in
rost-vad, rost-onnx and rost-live, with an allowlist for internal invariants; a
loader test per invariant with a crafted header; a decoding test that the
longest allowed prompt fits; a `draw` test with all `-inf` but one.
(vad-onnx 4.4; live 4.2, 4.3, lateral; whisper-engine 4.2, 4.3; whisper-kernels
3.2, 4.2, 4.3)

### HYG-027 - Typing failures and a dead worker are told only to the journal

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
report or respawn. Enforcement: a test once the worker can be tested (HYG-018).
(app-pipeline 3.4, 4.1)

## Policy invented per call site

### HYG-028 - Losing the audio is handled three ways

The main loop retries forever at a fixed 2 s (`REOPEN_INTERVAL`), with logging
deduped by string (see HYG-025). `detect::run` ends the command on the first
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

### HYG-029 - Wake detection resets on error three ways, and debounces two ways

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
ever wired in (HYG-033). Enforcement: structural. (wake 5, 7)

### HYG-030 - Three ways to wait for a deadline, and ydotool's assumptions taken as facts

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

### HYG-031 - What whisper never sees is decided in three places, and the hallucination list holds dead entries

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
log line duplicates `Transcriber::transcribe`'s (HYG-034). Suggested: one
lower-case entry per phrase and no bracketed entries, plus a unit test that
asserts no case duplicates and nothing the bracket rule already covers.
Enforcement: the test. The layering can only be documented. (app-pipeline 1.7,
5.3, 10.1, 10.2)

## Ambient dependencies and host assumptions

### HYG-032 - The AVX kernel tested on the dev host is not the AVX kernel that ships, and other arches do not build

`lib.rs` says "Each machine builds its own binary and may use `target-cpu=native`".
On the 5900X, a native build enables AVX2 and FMA globally, and then:
- `#[target_feature(enable = "avx,ssse3,sse4.1")]` adds features to a baseline
  that already has AVX2 and FMA. LLVM may then emit AVX2 and FMA inside the
  "Avx" kernel, fusing `mul` and `add` (which changes rounding) and widening the
  128-bit integer halves.
- `Avx::add_16` picks wrapping adds under `cfg!(target_feature = "avx2")` and
  saturating adds otherwise. So the run-time `Isa::detect` and the compile-time
  `cfg!` read the host in two different ways, and the AVX2 branch is dead on the
  host that ships the AVX kernel.

So `Isa::all()` tests and `rost-bench kernel --isa avx` on the dev host prove
neither that the kernel runs on Sandy Bridge (no illegal instruction) nor that
its bits match what the AVX-only host computes. The kernels doc's strongest
invariant, that results do not depend on the thread count, is tested, but not
across `target-cpu` builds. `.cargo/config.toml` sets no `rustflags`, so whether
any of this applies depends on each developer's environment, which is itself an
ambient assumption.

Separately, `isa.rs` has a non-x86 fallback to `Scalar`, but `vector.rs`'s
`entry!` names `Avx` and `Avx2` unconditionally while `simd.rs` exports them only
on x86_64. So the crate does not compile on aarch64, and the non-x86 `supported`
is dead code that suggests portability the crate does not have.

Suggested: a `brokkr check` sweep or CI job that builds the tests with
`-C target-cpu=sandybridge` (or `x86-64-v2` plus avx) and runs them under Intel
SDE or `qemu-x86_64 -cpu SandyBridge`; remove the `cfg!(target_feature = "avx2")`
branch or test both arms; either cfg-gate `vector` and every vector dispatch on
x86_64, or delete the non-x86 branch and add a `compile_error!`. Enforcement: an
emulated run wired into the build. A cheaper partial check is to run `objdump`
on the avx monomorphisations of a Sandy Bridge build and grep for `vpbroadcast`,
`vfmadd` and 256-bit integer ops. Add a
`cargo check --target aarch64-unknown-linux-gnu` step. (whisper-kernels 6.2,
10.4, 11.1, 11.4, 11.5)

### HYG-033 - Custom word enrollment does not reach the product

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

### HYG-034 - Dictated text, voice data and the dump reach logs and disk unprotected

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
  (HYG-005).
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

### HYG-035 - The host layer takes Linux and PulseAudio layouts for granted in places it could detect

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

### HYG-036 - A test writes into cargo's build output, and tests assume a POSIX userland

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

## rost-whisper structure

### HYG-037 - Frames, positions and samples are converted by hand with bare 10s

`lib.rs` defines `SAMPLES_PER_FRAME = 160` and `SAMPLE_RATE` but no frame
duration. Frames become times by hand in `engine.rs` `transcribe_windows`
(`Duration::from_millis(10 * first as u64)`), in `engine/recovery.rs` (`retry`
writes `cut as u64 * 10`, and `frame()` writes `time.as_millis() / 10`), in
`decoding/segments.rs` `cut`, in the engine tests, and in prose (`transcript.rs`
"Real 10 ms frames", the `decoding.rs` `Window` doc). `frame()` rounds down
while the forward conversions are exact, so a round trip through `Segment` times
works only because every time is a whole number of frames. A sub-frame time from
a future source, such as a prompt timestamp or a VAD cut handed in, would drift
by one frame on each recovery round trip. `FRAMES_PER_POSITION` is multiplied in
by hand in `rules.rs`, `engine.rs` and `options.rs`. `Pass::pair` builds
`Window { encoded: FRAMES_PER_POSITION * positions, remaining }` with its own
closure, `transcribe_windows` builds the same thing, and the engine tests build
it a third and fourth time (`2 * FIT.positions(...)`, `window.encoded / 2`).
Suggested: `Frames(usize)` and `Positions` newtypes with `to_duration()` and
`from_duration()`, a `FRAME: Duration` derived from the constants, and a
`Window::for_remaining(context, remaining, full) -> Result<Window>` with private
fields. Enforcement: the types, plus a text rule banning `from_millis(` in
`crates/rost-whisper/src` outside the newtype. (whisper-engine 1.1, 5.2)

### HYG-038 - What depends only on the engine and the options is recomputed for every window and call

`Rules::new` walks all of the roughly 50k vocabulary pieces and runs
`is_non_speech` on each, once per `Session`, which means per window, per
recovery half and per batch member. The suppressed list depends only on the
vocabulary and `suppress_non_speech`. `Engine::validate` runs
`options.validate()`, `audio_context.positions(0, full)` and builds the whole
prompt (tokenizing the user's prompt) to check its length, on every call.
`prompt()` then runs again in `decode_one` for every window and in
`decode_batch`, and again for the app's second, full-context decode. Nothing has
the type "options valid for this model". Suggested: compute the suppressed set
and `blank` once in `Vocab`, and add an `Engine::prepare(&TranscribeOptions) -> Result<Prepared>`
holding the validated options, prompt tokens and rule sets, which is the only
thing `transcribe` accepts. rost-live and stt would build it once at startup,
which also moves the refusal to startup, where the operator sees it.
Enforcement: the type. (whisper-engine 1.8, 2.5)

### HYG-039 - The ISA cannot be chosen, has many owners per process, and is layered by coincidence

- `Engine::load` always calls `Isa::detect()`. `EngineOptions` has threads and
  formats but no ISA. `rost-bench` can pick a level through `Isa::new`, but the
  program cannot, so comparing AVX with AVX2 on the dev host, or forcing scalar
  to rule out a kernel bug, takes a code change. The engine-level tests use
  `Isa::detect()`, so on this host they never run the AVX or scalar paths end to
  end. Only the kernel and head tests iterate `Isa::all()`, so a bug in the AVX
  path at engine level (the window loop, recovery, batching) cannot be seen
  here.
- `if isa.level() == Level::Scalar { scalar::... } else { vector::... }` is
  decided again at about fifteen sites: in `mod.rs` (`product`, `attend`,
  `layer_norm`, `gelu`, `softmax`, `log_sum_exp`), `gemm.rs` (`write`, `audio`),
  `window.rs::attend`, `matrix.rs` (twice), `key_values.rs` (lanes,
  `Branches::check`) and `decoder.rs` (`fused`).
- Several sites cannot be scalar only because of which `Weights` variant
  exists: `vector::entry`'s `Avx::new(isa).expect("vector instructions")`,
  `gemm.rs`'s `unreachable!()` on `Input::Floats` for scalar,
  `products::prepared`'s `unreachable!("weights for the scalar kernels")`, and
  `window.rs::normalize` calling `vector::layer_norm` unconditionally in the
  blocks branch (right only because `takes_blocks` implies non-scalar weights).
- `Compute`, every `Matrix` and `KeyValues`, `BeamCache`, `Selection`
  (`pub isa`), `Head` and `Batch` each carry an ISA, compared at run time with
  `assert_eq!(weight.isa(), self.isa, "weights packed for another CPU")` and
  similar asserts in `gemm.rs::new`, `products::logits` and `window.rs::attend`.
  `decoder.rs::forward` turns off the fused logits path when
  `requests.iter().all(|r| r.isa == compute.isa())` fails, so a second owner of
  the ISA is a supported, silent switch of code path. `KeyValues::step_table`
  mints `Isa::new(Level::Scalar).expect("scalar")` inside a vector run for the
  scalar layout, which is a layout choice dressed as an ISA. In production every
  copy comes from the one `Isa::detect()`, so they cannot have diverged there.

Suggested: `EngineOptions::isa: Option<Level>`, validated through `Isa::new` at
load and refused above what was detected, with the engine tests parameterised
over `Isa::all()`; `enum Isa { Scalar, Vector(VectorIsa) }` with `vector::*`
accepting only `VectorIsa`, or a `Kernels` choice made once on `Compute` with
`Matrix` and `KeyValues` parameterised by it; `Matrix`, `KeyValues` and
`BeamCache` built only through `Compute`; the reduction ISA of a `Selection`
named as its own concept; layout separated from instruction set. Enforcement:
the types (the `expect` becomes unrepresentable, and constructors become
`pub(crate)` on `Compute`), and a test that loads at `Level::Scalar` and
transcribes. (whisper-engine 2.2, 11.3; whisper-kernels 1.7, 1.8, 2.3, other)

### HYG-040 - The pool counts cores from procfs and sysfs, falls back silently, and spins without bound across callers' callbacks

- `physical_cores()` in `pool.rs` reads `/proc/self/status` and
  `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` whenever
  `EngineOptions::threads` is `None`, once at `Engine::load`. It cannot be
  injected, and its test only checks `<= available_parallelism`.
  `linux_cores()` returns `None` without procfs (non-Linux, some sandboxes,
  gVisor) or when any one sibling file is unreadable (an offline CPU, a
  restricted sysfs in a container). `physical_cores()` then falls back to
  `available_parallelism()`, which counts logical CPUs, doubling the threads on
  an SMT host, with two spinners per core, which the `EngineOptions::threads`
  doc says "adds nothing". That is a silent slowdown, and the app can learn the
  count only through `engine.compute()`. `Cpus_allowed_list` is read at load, so
  a later `taskset` or cgroup change is not seen. The function says "linux" but
  is compiled everywhere.
- `src/stt.rs` loads with `EngineOptions::default()` and `[stt]` has no `threads`
  key, so on a shared desktop the engine always takes every physical core.
- `Pool::region` holds `turn` for the whole body through `dispatch`. The body,
  the decoder step via `kernels/mod.rs`, runs the caller's serial code between
  phases, including `cancel.check()`, which calls a closure the caller supplies.
  rost-live's closure in `job.rs` (`self.cancelled() || cancel.check().is_err()`)
  chains to another caller's closure. Meanwhile every worker spins in
  `changed()` without sleeping (yielding every 4096 spins), so N-1 cores burn at
  100% for as long as the closure takes. Any other transcription on the same
  engine blocks on `turn` for the whole step, not one loop, although rost-live
  runs a preview and a final on one engine and the engine docs promise "one
  never affects another's text, only its speed". That the callback is cheap and
  never re-enters the engine is not structural. `IN_TASK` and `OWNER` make a
  re-entrant `transcribe` run inline rather than deadlock, but that run then
  executes a whole transcription single-threaded inside another's step.
- `Shared::job` and `Region::job` are both `UnsafeCell<Job>`, published under
  different protocols (a word CAS against a sense flip), with the same
  transmute-to-`'static` trick in `dispatch` and `Region::phase`, and a SAFETY
  comment at each site. The invariant that a region's `dispatch` keeps
  `Shared::job` pointing at `region.worker` while `Region::job` changes per
  phase is written down nowhere as one rule. It is correct as far as the hunter
  traced it.
- `Region::range` computes `threads = self.done.len() + 1`, while `region()`
  dispatches `self.workers.len()` tasks. They agree by the order of
  construction, not by type.
- Threads are named `whisper-{i}` in every pool, so two engines (preview and
  final, or two models) give duplicate names in `top -H` and profilers.

Suggested: return the source of the count (`Topology { cores, source: Sysfs | Logical }`),
log it at startup, and inject the reader (a file-reading closure or a parsed
`Topology`) so tests can feed SMT, non-SMT, offline-CPU and container layouts;
a `threads` config key; check cancellation outside the region, between steps,
or document `Cancel` as "must be cheap, must not block, must not call the
engine" and refuse re-entry with a thread-local; region workers spin for a
bounded time, then park; one `Published<Task>` abstraction with the lifetime
erasure in one function and one SAFETY argument; build `Region` from the
spawned count; prefix thread names with a pool id. Enforcement: fixture tests
for the topology; a re-entrancy test (easy) and a worker-CPU test with a slow
cancel closure (hard); `cargo miri test -p rost-whisper pool` or loom wired into
brokkr. (whisper-engine 2.4, 6.1, 6.2, 7.1, 7.2, 7.3, 11.1, 11.2; bench-tooling 6)

### HYG-041 - Engine state reuse, poisoned locks, and retained memory

- `Engine::prepared` pops a workspace, runs, and pushes it back, after an error
  too (only a panic drops it). Whether a workspace is reusable after `Cancelled`
  mid-step depends on `Decoder::new` and `BeamCache::prepare` resetting it
  fully. The comment covers panics, not errors, and the invariant ("storage is
  reset on take, never trusted on return") lives in `decoder.rs` and `beams.rs`.
  `the_caller_can_stop_it_at_any_point` does not compare the next run's results.
- `Engine::spare` holds the workspaces of peak concurrency forever. Each is
  hundreds of MB, nothing trims them, and the bound is only the peak.
- `pool.rs` has a `lock()` helper with a documented rationale. `engine.rs`
  repeats `lock().unwrap_or_else(PoisonError::into_inner)` inline with another
  rationale. `mel.rs` uses `try_lock` and treats a poisoned lock as busy, so one
  panic while holding the spectrogram cache disables reuse for the life of that
  `Spectrogram`, silently (HYG-023).
- `Transcript::work.computed_frames -= reused` in `Engine::section` relies on
  `reused <= stored_frames`, which holds by construction.
- `Attempt::arena` is bounded by `width * text_context`, an implicit bound.
- `Random::for_attempt(index, context)` seeds attempt 0 with
  `INCREMENT * 0 = 0`, so for every model, clip and window the first fallback
  draws the same sequence, and a window that fails at 0.2 fails the same way on
  every run. That is by design, but it should be stated in the
  `fallback_temperatures` doc.
- `recovery::pause` sums 20 energies for each of about frames/3 candidates, and
  `levels` sorts a full copy three or four times per retry (once in `pause` via
  `loud`, then in each `active`).

Suggested: a doc line on `Workspace` that every user resets on take, plus a
test that cancels mid-window and checks the next transcription is identical; a
capped spare list (for example at the thread count) or
`Engine::release_buffers()`; one crate-level `lock()` helper, with a poisoned
mel cache cleared; a `debug_assert` or `checked_sub`. Enforcement: the test, and
`disallowed_methods` for `Mutex::lock` outside the helper. (whisper-engine 5.1,
5.3, 6.3, 8.2, 8.3, other)

### HYG-042 - Audio and spectrograms grow without bound, and caches trust that the audio is append-only

- `Spectrogram` in `rost-whisper`: `samples`, `Prefix::data` (bins times frames)
  and `Prefix::peaks` grow with every `append`, uncapped. Each `section` call
  copies all of `prefix.data` into a new `Vec`, which is O(n) per preview and
  O(n^2) overall. rost-live creates a new `Spectrogram` per utterance
  (`job.rs` `through`), so in practice the caller's VAD is the bound, and a VAD
  that never closes a segment (steady noise, a stuck microphone) grows memory by
  about 64 KB/s of samples plus about 32 KB/s of mel. Reuse is valid only while
  `samples` is append-only, which is structural today, since the field is
  private and only `append` mutates it. `filters` equality compares the whole
  weight vector (about 16k floats) on every call.
- `rost-live`'s `job::Input::through` reuses a cached `Spectrogram` keyed only
  by `range.start` and only ever appends, which is correct only while
  `self.audio[start..]` never changes once seen. `end_before_submit` truncates
  `self.audio`, and is safe today only because it calls `end()` at once. A
  feature that kept listening after removing the last word would make the cache
  serve stale samples.
- `Live::audio` is never drained, and offsets count from the start of the
  recording. There is no maximum length, while the binary's `Dictation` has
  `MAX_SECONDS = 300` because "a noise that the VAD takes for speech would keep
  røst from ever hearing the wake word again". That is about 230 MB an hour,
  plus `pieces` growing, and a detector that is never quiet makes it more
  likely. `Preview::prefix` is bounded by a piece.

Suggested: a documented maximum length on `Spectrogram` (refuse `section` past N
windows) or a way for the caller to drop a prefix; invalidate rost-live's
`inputs` on truncation, or key the cache by a generation counter; drain audio
before the oldest piece that still lacks text, keep a base offset for the
ranges, and add an optional maximum duration to `LiveOptions`. Enforcement:
tests with a cap, a test that truncates and requests the same start, a debug
assertion on the cached prefix length, and a test that pushes N minutes and
bounds `audio.capacity()`. (whisper-engine 7.4, 8.1; live 7.1, 8.1, 8.2)

### HYG-043 - Kernel tiles, blocks and depths are scattered, coupled to each other, and tuned to one host

These are the constants: `PRODUCT_BLOCK = 12`, `LINEAR_BLOCK = 48` and
`ATTENTION_BLOCK = 24`; `FEWEST = 4` inside `for_blocks`; the `4 * state`
chunking in `layer_norm`; `FLOAT_DEPTH` and `INTEGER_DEPTH = 32` in
`products.rs`; `4 * pool.threads()` ranges and `<= 5` packed rows; `STRIP`,
`POSITIONS = 48`, `FLOAT_DEPTH` and `BLOCKS = 16` in `gemm.rs`; `PIECES = 3` and
`WHOLE = 256` in `attention.rs`; `QUERIES = 24` and `POSITIONS = 64` in
`flash.rs`; the function-local `TOGETHER = 4 * LINE` in `vector.rs`; `TASK = 256`
in `scalar.rs`; and the `4 * stride` chunking in `window.rs`. Nothing answers
"what can I tune here", and `reference/` has no `performance.md` recording why
each value was chosen or on which host. Some must stay const because they size
stack arrays or the compiler unrolls on them. Others only steer scheduling
(`LINEAR_BLOCK`, `PRODUCT_BLOCK`, `WHOLE`, `INTEGER_DEPTH`, `4 * threads`,
`TASK`), so the second program's AVX-only CPU gets tiles tuned for the 5900X,
and the bench cannot sweep them. The couplings between them:

- `FLOAT_DEPTH = 256` is defined in both `products.rs` ("a panel fits in the
  first-level cache") and `gemm.rs` ("A float panel is 16 KiB"). The gemm module
  doc claims each sum "follows the decoder kernel's K order, including across
  slices", which is a bit-exactness claim between the two paths. No test
  compares them.
- `PIECES = 3` in `attention.rs`, while `vector/decoder.rs::merge_body`
  hard-codes three (`parts[0]`, `parts[stride]`, `parts[2 * stride]`,
  `ratios[..3]`, three `mul_add`s). With `PIECES = 4` the fourth piece is
  silently dropped, and with 2, `merge` reads the next head's scratch or past
  the end. The value is tuned to "an integral number of tasks per core for both
  16 and 20 heads on six cores", while the 5900X gives 12 and the AVX-only
  host's core count is unknown, so 60/8 is uneven on 8 cores. The
  `heads.is_multiple_of(pool.threads())` branch picks a different path per
  thread count (bit-identical, and tested at 1, 2, 4 and 5 threads). `WHOLE`
  is a measured crossover with no host recorded. `Batch::finish` decides merge
  against copy with `run.seen(0) > WHOLE`, while `part` uses
  `partition(run.most_seen())`. They agree today, but they are two expressions
  for one decision.
- Register tiles: `Simd::FLOAT_INPUTS = 6` is never read beyond a cap. Both
  impls set it to 6, and `float_tiles` hard-codes `1..=5, _ => 6` and
  `count.min(6)`. `INTEGER_INPUTS` (2 or 4) is load-bearing, and
  `integer_products_body` matches `1..=3, _ => 4`. `packed_products_body` has
  `unreachable!()` beyond 5, which relies on `products::integers` checking
  `sums.len() <= 5`, a fourth spelling. `gemm.rs::POSITIONS = 48` is documented
  as a multiple of both register tiles, and nothing checks that.
  `decoding::Tiles` must agree with `panel` (16 for f32, 8 for q5_0), which only
  the `products::logits` assert enforces, at run time.
- `matrix.rs::GROUP = 8`, while the signatures in `vector.rs` say
  `[[f32; 8]]` and `simd.rs` says `scales(&[u16; 8])`, meaning "eight floats in a
  256-bit register", which happens to equal `GROUP`.
- `LINE = 16` in `buffer.rs`, with `Line` at `align(64)` and `Half` at
  `align(32)`. The 64 is a second spelling, and `size_of::<Line>() == 64` is not
  asserted. `mod.rs` re-exports `LINE as PANEL`, two names for one value.
- `ATTENTION_BLOCK` sizes stack arrays in `mod.rs` (twice) and in
  `attention.rs::compute`. The bound, one group per row and so
  `n <= ATTENTION_BLOCK`, holds by construction but is argued nowhere, and an
  overflow would be an index panic.
- Cache assumptions: "A float panel is 16 KiB. Four unpacked integer panels
  together are 18 KiB", `FLOAT_DEPTH` "fits in the first-level cache",
  `TOGETHER` "each takes the same places in a cache with 8 ways", and `flash.rs`
  "6 KiB of scores". Sandy Bridge and Zen 3 both have a 32 KiB, 8-way L1D, so
  these hold on both current hosts by luck, not detection. A 48 KiB L1D (Ice
  Lake and later, Zen 5) is under-tuned. Nothing reads `/sys/.../cache/` or
  CPUID leaf 4. Because results are tile-independent by design, a host that
  differs is slower, never wrong.
- `LAYER_NORM_EPSILON` in `kernels/mod.rs` is a property of the Whisper model,
  not of the kernels.

Suggested: one `kernels/tiles.rs` holding every tile, block and depth constant,
each with a line saying what it trades and on which CPU it was measured, and
the measurements in `reference/performance.md`; a `Tiles` struct on `Compute`
with defaults per `Level` for the scheduling-only values; `merge` taking
`[&[[f32; LINE]]; PIECES]` or a const generic, and later a piece count derived
from threads and heads; dispatch written as a macro over the trait constants;
`PACKED_MOST = 5` shared by `products.rs` and `vector.rs`; `[[f32; GROUP]]` in
the signatures; the partition result stored on the group once. Enforcement:
const asserts (`POSITIONS % S::FLOAT_INPUTS == 0` and
`POSITIONS % S::INTEGER_INPUTS == 0`, `size_of::<Line>() == 64`,
`GROUP` equals the f32 lanes of `S::F`, `n <= ATTENTION_BLOCK` as a
`debug_assert`), the array type for `PIECES`, a text rule refusing
`const [A-Z_]+: usize` under `kernels/` outside `tiles.rs` (format constants
such as `BLOCK` and `BLOCK_BYTES` excepted), a test comparing
`Gemm::write` and `products::linear` bits if that equality is meant, a test
with 24 one-row runs, and a bit-exactness sweep over piece counts once it is a
parameter. (whisper-kernels 1.1 to 1.6, 1.10, 2.1, 2.2, 4.4, 10.3, 11.2, 11.3,
other)

### HYG-044 - Kernel work splitting, scratch memory and cache protocols are each written several ways

- Rows are split over threads five ways: `Compute::for_blocks` (two blocks per
  thread, `FEWEST = 4`), `products::linear` (`threads` or `4 * threads` ranges,
  depending on `in_region`, an ambient condition rather than a parameter),
  `layer_norm` (`4 * state` chunks above `PRODUCT_BLOCK` rows),
  `window.rs::normalize` (`4 * stride` chunks), `scalar::linear` (`TASK = 256`
  outputs), and `attention.rs` (heads times pieces, special-cased when heads
  divide threads).
- "Grow, never shrink, contents are stale" is implemented in `buffer::reuse`
  (a thread-local free list), in `window::Inputs::floats` and `blocks`, in
  `activations::part`, and in `encoder::between_zeros` (resize).
- `buffer::with_floats`, `with_inputs` and `with_groups` reach `thread_local!`
  pools, so a kernel's memory depends on which thread runs it, including the
  caller's thread, which is not a pool worker. `reuse` pops any free buffer and
  grows it to the request, so every buffer grows to the largest request its
  thread ever served (`attention.rs`'s `heads * PIECES * lines * rows * LINE`
  floats, or `gemm::strip`'s `count * STRIP` at full audio context), times the
  nesting depth (2 in `feed_forward`, `add_attention`, `attention.rs` and
  `project`), times threads plus one. The calling thread's scratch outlives
  `Engine` drops and model reloads. Because the pool pops LIFO regardless of
  size, a small nested request can take the big buffer and force the outer one
  to grow a second copy, which doubles the peak.
- Per-call allocations that grow with the input run against the module doc's
  "products of a few rows do not allocate each time": `window.rs::heads`
  (`Vec<&mut [T]>` of `heads * padded`, per layer per window), `gemm.rs::audio`
  (`destinations` and per-head `chunks`), `scalar::attention` (`rows`, per-head
  `scores`), `decoder.rs::forward` (`indices`, `inputs` per step), and
  `with_streams` from three streams up.
- The "fits" rule (reuse a cache if its shape is compatible, else rebuild) is
  restated field by field in `EncoderState::finish` for the cross caches, in
  `encode` for the self-attention cache, and in `BeamCache::fits`.
- `KeyValues`' write protocol rests on call order: `parts()` sets `len = first`
  and `prepared = end`, and `finish(len)` checks `len..=prepared`.
  `store_window` calls `drop(self.parts(0, count))` only to set `prepared`, then
  writes through `self.data`. `gemm.rs::audio` must `drop(destinations)` and then
  call `cache.finish(self.count)` per cache. Nothing checks that every part
  handed out was written, so stale data from an earlier window would be
  counted.
- `Decoder::forward` takes `models[0].storage.activations` for the batch, and
  `logits` and `tiles` of `models[0]` serve the whole batch, so stream 0's
  storage doubles as batch storage by convention.
- `forward` computes `i * inputs[0].len() + p`, right only because
  `prefill_batch` passes the same prompt to every model. A future caller with
  prompts of different lengths would score the wrong rows with no error.
- `Gemm::audio` and `Inputs::audio` call `self.normalize(..., &stacks[0])` only
  for its side effect on `self.blocks`, dropping the returned `Input`.

Suggested: one scheduling helper on `Compute` taking the unit of work and a
minimum grain, with `in_region` made an explicit argument or a `Team` handle;
scratch owned by `Compute` per worker and freed with the pool, or best-fit
selection in `reuse`; `KeyValues::fits(&self, want: &Shape)` with the shape
built by one function; a `Write<'_>` guard from `parts` that `finish` consumes;
batch scratch owned by the caller of `step_batch` or by `Compute`; a
`debug_assert!` on equal prompt lengths, or offsets from a running sum;
`#[must_use]` on `normalize`. Enforcement: the guard type with `#[must_use]`, a
test that bounds the free-list capacity after a full-context window, and an
allocation-counting test in the bench. The scheduling split is structural and
cannot be linted. (whisper-kernels 1.9, 5.1, 5.2, 6.1, 7.1, 7.2, 7.3, 8.1, 8.2,
other)

### HYG-045 - Public surface and options that carry no load outside the bench

- `TokenModel::vocab_size` is never called through the trait. The only callers
  are `self.vocab_size()` inside `decoder.rs`, and the scripted test model
  implements it for nothing.
- `decode_window_with_draft` is `pub` with no caller outside the crate, and
  `decode_window` is used only by the engine tests. Both exist "so that
  benchmarks can run one stage at a time", and the bench calls neither.
- `Mel::new` is `pub` only for benchmarks and comparisons, while
  `mel::Spectrogram` is used by rost-live and stays.
- `#[cfg(test)] fn repeats` exists only to test `repeats_tail`, and checks the
  length differently (`tokens.len() <= TAIL`) from production (`count > TAIL` in
  `ends`).
- `EngineOptions`' `encoder_weights`, `decoder_weights`, `audio_cache` and
  `threads` are `Default` in every caller outside the bench, so
  `WeightFormat::F32` and `Format::Bf16` audio caches are bench-only paths in
  production code. That is legitimate, but the `EngineOptions` doc does not say
  so, and the `encoder_weights` doc ("Choosing f32 on AVX needs timings and a
  text comparison on that CPU") is a standing note-style instruction inside API
  docs. F120 in `notes/findings.md` is the open bf16 measurement.
- `KeyValues::new` and `with_format(..., Format::F32)` both exist, which is fine.
  `Matrix::read_row` is live (token embedding), but gathers one row from a
  16-row panel per token, because the embedding is stored only in the product
  layout. `Matrix::from_f32` fills a zeroed `Buffer` with a strided scatter at
  load.

Suggested: remove `vocab_size` from the trait (keep an inherent method), make
the public wrappers and `Mel::new` `pub(crate)` if nothing outside uses them,
test `repeats_tail` directly, and say in the `EngineOptions` doc which fields are
for benchmarking. Enforcement: none in clippy for unused trait methods, so
removal is the fix. (whisper-engine 2.4, 10.1 to 10.5; whisper-kernels 10.1,
10.2, other)

## The audio host layer, smaller items

### HYG-055 - The PulseAudio client buffers without bound, and the wake sound has no size limit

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

### HYG-056 - Stale examples, stray artefacts and a startup listing in the host layer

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

## rost-vad, rost-onnx and rost-live structure

### HYG-046 - rost-vad restates its version knowledge, rules and doc claims, and offers no load from bytes

- Silero versions are named in the `KNOWN` comments (5.0, 5.1 to 6.2.1, 6.3,
  6.3 op15), the refusal message ("Version 6.2.1 is one, and version 4 cannot
  be"), the `Silero::load` doc ("version 5 or 6"), the `network.rs` module doc
  ("versions 5 and 6") and the golden test doc. The test
  `other_weights_load_but_another_network_does_not` pins "6.2.1" in the message,
  which keeps one pair in step. A `KNOWN: [(u64, &str)]` table with version
  labels would let the message list what is accepted from data.
- `TOLERANCE = 1e-4` and the `Silero` doc's "within 0.0001". Reword the doc to
  point at the test.
- `threshold.is_quiet` is wrapped as `Option<f32> -> bool` (`None` is not quiet)
  identically in `rost-live/src/boundary.rs` and in `cut.rs` `longest_pause`. It
  belongs on `Threshold`.
- The 0.15 hysteresis in `is_quiet` ("Silero's own code also ends speech 0.15
  below") is used for cutting, while `Endpointer` treats everything below the
  threshold as silence. Two definitions of silence in one crate are documented
  as deliberate, and are listed as a known pair.
- `Endpointer::push` says that after an end, "what it returns for later frames
  means nothing". A type consumed by the end would make the misuse
  unrepresentable.
- `Stream::push` resets on error by design, and the app's `SileroVad::process`
  repeats the doc ("On error it forgets").
- `Silero::load(&Path)` reads the file itself. A consumer that has the bytes
  (embedded, or packaged by the second program) must write a file first, while
  `file::read` takes bytes but is private. Add a public `from_bytes`.
- `file::read`'s `known` parameter is a legitimate injection point for tests,
  but `KNOWN` is `pub const` inside a private module, so the `pub` is noise.
- `speech_ranges`, `ClipOptions` and `Silero::speech` have no caller in the
  workspace (src, rost-live, rost-wake, rost-bench). They are presumably for the
  second program. If so, its crate doc should say so. If not, they are dead
  here, and their default encodes a Whisper limit (HYG-002). `speech_ranges`
  copies all probabilities into `Vec<Option<f32>>` just to call `cut_point`.
  Which is the case cannot be told from this tree, and is worth asking.
- In `rost-onnx`, `Model::opsets` and `Node::domain` are read by nobody outside
  the crate's tests. The fingerprint covers them in bytes, but checking opset
  domains is nobody's job, and the doc's warning about functions that change
  what a node means is the only guard. `wire::varint` at shift 63 is correct,
  but its test covers only `0x02`.

(vad-onnx 1.6, 1.8, 4.5, 5.3, 6, 10.1 to 10.4, lateral)

### HYG-047 - rost-live leaves the job-completion protocol to every caller, and its second final-text path is untested against the first

The contract: run the job; on `Ok` call `apply`; on `Cancelled` with
`job.cancelled()` call `abandon`; on other errors, decide. It is written out in
the bench's `Replay::complete`, partly in `rost_live::transcribe` (which returns
the first `Err`, including `Cancelled`, and never calls `abandon`), and
presumably again in the second program. `apply` and `abandon` silently ignore a
job that matches nothing. `Pending` and `Job` use `Ordering::Relaxed` on the
cancel flag, which is fine for a hint, since correctness rests on the
`Arc::ptr_eq` check in `apply`. `rost_live::transcribe` runs jobs in order with
no previews, while `Live` driven live can take its final text from a candidate
job prepared earlier. The crate claims both give identical text, and nothing
tests that a candidate-sourced final equals `transcribe` for the same audio and
detector. The bench's `--json` checks only that passes agree. Cut placement is
chosen at three sites that share `cut_point` but pick "earliest" and the window
ad hoc: `Boundary::proposed_cut` (earliest `MIN_PIECE_FRAMES`), `preview.rs`
(`ROLL / FRAME_SAMPLES`) and `rost-vad/src/clip.rs`. `push` accepts any
`&[f32]` with no rate parameter, so audio at the wrong rate gives a wrong answer
silently.

Items with no caller in the repo: `with_submit_word` and `end_before_submit`
(tests only; `end_before_submit` works without `with_submit_word`, whose flag
changes only the head start in `prepare`, so the builder is an optimisation
switch, not the mode its name suggests); the `pub use` of `MIN_PIECE_FRAMES`
(the binary gets it through the path include); `Snapshot::received` and
`Job::samples`. They may serve the second program, which this repo cannot
confirm. The bench's human output compares the live text with one
`engine.transcribe` of the whole recording and prints "differs from", which for
recordings over 28 s must differ by contract, and the output does not say so.

Suggested: `Live::finish(job, Result<Transcript>) -> Result<()>` owning the
decision, with `Job` consumed by value so it cannot be applied twice, or both
applied and abandoned; a test that a candidate-sourced final equals
`transcribe`; a rate checked at `Live::new`, or a 16 kHz mono buffer type.
Enforcement: the single entry point. (live 4.4, 5.1, 5.2, 7.2, 10.1 to 10.4, 11,
lateral)

## rost-bench and brokkr.d

### HYG-048 - The bench restates røst's settings in many spellings, and the claim that they are røst's has diverged

- Beam: `src/config.rs` `default_beam_size`, `bench.toml` `params.beam` default
  "5" (transcribe, encode), `score.rs` `default_value = "5"`, and the hard-coded
  `Search::Beam { width: 5 }` in `score::options()`, which `live` also uses
  (`live` has no `--beam`).
- Language: `transcribe.rs` has `const LANGUAGE: &str = "no"`, parsed at run
  time. `score.rs` uses `Language::NORWEGIAN`, `src/config.rs` has
  `default_language`, and `fasit.json` has `"language": "no"` (BUG-019).
  whisper.cpp gets the string, and rost a typed constant from a parse.
- Threads: `transcribe.rs` says every engine gets røst's settings, but røst
  loads with one thread per physical core and every bench defaults to
  `--threads 4`. `bench.toml` says the pass counts were calibrated "on bygg with
  the small model at 6 threads", while its header says "a minute or so on bygg
  at its defaults", and the defaults are 4. So three thread counts describe one
  calibration.
- The retry: røst's full-context retry depends on `is_impossibly_long`, while
  `--context fit-then-full` always retries. That is documented, but the "røst's
  settings" sentence is not true of it.
- Fit: `transcribe.rs::audio_context` and `encode.rs` compute one fixed position
  count for all windows, while `score` and røst use `AudioContext::Fit` per
  window. `bench.toml` documents that. The rule is written three times
  (`audio_context` in transcribe, an inline `match` in encode, `fit()` in score),
  and encode does not share transcribe's tested function. The
  `transcribe::fit` doc mentions `frames` that it does not take.
- Ownership follows whichever module came first. `live.rs` imports
  `crate::score::options`, whose doc says "How every clip is transcribed in
  `live`", so `score`'s `DEFAULT_MARGIN` is live's margin. `encode` and `score`
  import `fit` from `transcribe`.
- Inside rost-bench: `Switch { On, Off }` is defined in `transcribe.rs` and
  `score.rs`. `Cache { F32, Bf16 }` in `encode.rs` and `score.rs` each have a
  `match` to `Format`, and transcribe does the same through the engine names
  `rost` and `rost-bf16`. The beam to `Search` match (`1 => Greedy, n => Beam`)
  is in `transcribe.rs` and `score.rs`. The build string `"rost-whisper, {:?}"`
  is formatted in three files. `micros` exists as `main.rs::micros` (u64,
  saturating) and as a closure in `live.rs` (f64 round, NaN-propagating, see
  BUG-017).

Suggested: the policy item of HYG-002, read by all four subcommands through one
`settings.rs`; the whisper.cpp side takes `Language::NORWEGIAN.code()`; the
calibration thread count recorded once next to `passes` and made the default;
encode calls `transcribe::audio_context`; a `cli.rs` with shared `ValueEnum`s
that implement `From` into engine types, one `search(beam)`, one
`build(compute)` and one `micros`. Enforcement: the policy-object test from
HYG-002. The prose claim needs a human. (bench-tooling 1.2, 1.3, 1.11, 1.12,
5.1, 10.6)

### HYG-049 - The Rust-to-Lua contract is restated by hand and stores unstable spellings

- The work-counter field list exists four times: `rost-bench/src/main.rs`
  `work()`, `brokkr.d/transcribe.lua`, `brokkr.d/live.lua` (inline lists), and
  the prose in `bench.toml`. Adding a counter to `rost_whisper::transcript::Work`
  takes four edits, and forgetting a Lua one silently drops the field from stored
  records. The Lua allowlist is right by design, for privacy.
- Each Lua script hand-rolls its "field must be non-nil" loops, and `live.lua`
  has three tolerance policies (required fields, optional new counters, and a
  conditionally required `cancelled`).
- `format!("rost-whisper, {:?}", compute.isa().level())` stores the Debug output
  of an enum in every record and compares it across commits, so renaming a
  `Level` variant changes stored data with no version bump. `IsaLevel` in the
  kernel bench is a third enum mirroring `Level`.
- `bench_tests/transcribe.lua` restates `PASSES = 50`, `"--passes" == "50"`,
  `pass_list(800)` for `short` and `#call.argv == 21`, and `encode.lua` restates
  `report(130)`, `"130"` and `#call.argv == 19`. Commit 80d09bc ("Raise benchmark
  passes") is exactly the change that forces edits here. The tests are meant to
  pin the contract (the recording decides the passes), not the number.

Suggested: one shared Lua module for the field lists and a
`require_fields`/`optional_fields` helper, if brokkr's Lua supports `require`; a
Rust test that serialises a `Work` and asserts its key set equals a const list
the Lua tests also assert, or `Serialize` on `Work` behind a feature so the key
set is structural; a stable `Level::name()`, by exhaustive match, used by the
kernel bench's `--isa` as well; tests that read `passes.transcribe` from the data
table and assert the argv set rather than its length. Enforcement: the tests and
the type. (bench-tooling 1.4, 1.9, 3.4, 5.2)

### HYG-050 - Two independent default sets for the same bench commands

- `bench.toml` params have defaults, and the clap definitions in four Rust files
  have their own.
- Several clap defaults are never reached through brokkr, because the Lua always
  passes the flag: `transcribe --context`, `--margin`, `--prompt` and
  `--encoder-weights`, `encode --margin`, `live --passes`, `--silero` and
  `--slowdown`. They apply only to hand runs, a second set of defaults nothing
  checks.
- `encode` has no clap default for `--context`, `--encoder-weights` or
  `--audio-cache`, but has one for `--margin`. `transcribe` has defaults for
  those, and `score` has its own.
- `live --threads` is optional, while `bench.toml` forces 4.

`params.clock = { choices = ["independent"] }` is a switch with one value since
it was added, there only to make `live.lua` add `--clocked`, although the bench
name `live-clock` already says so. One test,
`revisions_count_words_even_when_text_grows_or_changes_status`, sits at module
level in `live.rs`, outside a `cfg(test)` module, unlike every other file.
`transcribe` keeps every pass's text (`texts: Vec<String>`, up to 1300 passes on
`short`) only to compare with the first. `score` loads every clip up front for
all models. `bench.toml` has one comment line over 200 characters, and
`live.rs::report` prints about 300 characters with fourteen numbers on one line.
whisper.cpp's `FullParams` are built inside the timed loop while rost's options
are built outside, so the two engines' timed regions differ in shape (the cost
is tiny). `encode` checks `audio.positions == positions` after a
`Decoder::new` that has already consumed the window. `kernel.rs` `q5_0` sizes its
PRNG bytes with an integer division that would quietly under-allocate for
columns that are not a multiple of the block (fine for 768, a trap for a new
shape). Suggested: the Rust binary has no defaults for bench-facing subcommands
and `bench.toml` is the single owner (`score`, used outside brokkr, takes its
defaults from the policy item); branch on the bench name if brokkr exposes it;
compare passes on the fly. Enforcement: a test that every `#[arg]` in
bench-facing subcommands is required. (bench-tooling 2.1, 3.3, 8, 10.3, 10.4,
10.5, lateral)

### HYG-051 - The kernel bench's model shapes are a frozen copy that says nothing about being frozen

`kernel.rs` has `STATE 768`, `HEADS 12`, `VOCAB 51_865` and `AUDIO 1500`, and
`attention_audio_layers` writes `(12, 12, 768)` and `(24, 16, 1024)` for small
and medium instead of using `HEADS`/`STATE`. `src/stt.rs` has its own
`FULL_CONTEXT = 1500` (HYG-002). The kernel bench runs without a model, and a
case name promises a shape that does not change, so this copy must exist. What
is missing is a statement that it is frozen. Suggested: a
`const SMALL: Dims` and `const MEDIUM: Dims` table with a comment that the case
names freeze it, which the attention-audio cases read. Enforcement: an ignored
test that the table matches a loaded model's `dims` when `models/` is present.
(bench-tooling 1.7)

### HYG-052 - Bench calibration is tied to named hosts, and nothing checks the 30 s floor or the threads behind a run

`passes` and `count` are tuned so a run takes 30 to 60 s "on bygg". On kdbrain,
the comment says, a run takes "several times that". On a faster machine, the
documented 30 s floor (the noise guard) is violated silently, and nothing
reports a run that fell below it. `bench.toml` names `bygg` and `kdbrain` and
their CPUs ("kdbrain has avx but not avx2", "on kdbrain use 1"), so when a host
is replaced, every calibration claim goes stale with nothing to flag it. `live`
takes `Instant::now()` directly in both replays. The unclocked replay exists to
simulate a clock, yet job durations still come from the wall, so testing its
gap, age and withdrawal arithmetic requires a real engine. `score` and `live`
without `--threads` take the core count from rost-whisper's detection. `score`
has no `--threads` at all and does not print the count, so score runs on
different hosts or cgroup limits are not comparable and do not say so.
whisper.cpp reads `OPENBLAS*`, `GGML*` and `WHISPER*` from the environment.
`bench.toml`'s `capture_env` records them, but nothing sets them. OpenBLAS by
default starts as many threads as there are cores for its own GEMMs regardless of
`--threads`, so the engine-against-engine race likely gives whisper.cpp more
cores than `--threads` says. This is unmeasured, and past `capture_env` records
may show it. Suggested: the Lua fails or warns when the measured wall time is
below the documented floor; the prose describes the calibration target by
property ("the development machine, with AVX2 and 6 physical cores"), or a
`[calibration] host = ...` table records it as data; a `Clock` trait or
`fn() -> Duration` passed into `replay`/`clocked`; `score` reports its thread
count; the transcribe Lua sets `OPENBLAS_NUM_THREADS` for the whisper.cpp
engine, if brokkr allows env per call. Enforcement: the wall-floor check, a Lua
test on the call's env, and a type for the clock. (bench-tooling 2.2, 2.3, 6,
11.3)

### HYG-053 - `.cargo/config.toml` hard-codes a Debian BLAS path for the whole workspace

`BLAS_INCLUDE_DIRS = "/usr/include/x86_64-linux-gnu/openblas-pthread"` is the
layout of `libopenblas-pthread-dev` on Debian and Ubuntu x86_64. On Arch,
Fedora, NixOS, aarch64, or Debian with the openmp or serial variant, the
directory does not exist. `[env]` without `force = true` does not override an
exported variable, so an operator can inject the right path, but nothing tells
them to. On such a host the whisper-rs-sys build of ggml-blas most likely fails
to find `cblas.h`. Because `brokkr check` builds the whole workspace including
`rost-bench`, the main program's check is refused there too, although røst needs
no BLAS. The `[env]` also applies to every crate's build scripts. Fixes,
strongest first: move `rost-bench` (or its whisper.cpp engine) behind a cargo
feature, or out of the default `brokkr check` members, so the product and the
engine libraries never need a C++ toolchain; detect the path with `pkg-config
openblas` in a small `build.rs` in rost-bench, possible only for its own build,
so the feature split is the real answer; at the least, document the override in
AGENTS.md next to "Its BLAS include path is set in `.cargo/config.toml`".
Enforcement: the feature split is structural, and a brokkr check could verify
the configured path exists before building. (bench-tooling 11.1)

### HYG-054 - `score` reads fixtures nobody pins

`bench.toml` pins every recording and model by xxhash, but `score` reads the
same files without a digest, and the `npsc-short-south` and `npsc-short-east`
clips are not in `bench.toml` at all, so nothing pins them. `fasit.json`'s clip
field `tests` is used by nobody. serde ignores it silently because there is no
`deny_unknown_fields`, so a misspelled optional key would be ignored as well
(`accept` and `ignore` are required, so misspelling those fails). Suggested:
`fasit.json` carries the digests, or `score` reads them from `bench.toml`; add
`deny_unknown_fields`, or document `tests` as a comment field. Enforcement: a
check in `score` and the serde attribute. Fetching the models themselves is F331
in `notes/findings.md`. (bench-tooling 4.2, 10.2)
