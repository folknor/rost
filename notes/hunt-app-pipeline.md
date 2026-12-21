# Hygiene hunt: app-pipeline

Scope: `src/pipeline.rs`, `src/listener.rs`, `src/dictation.rs`, `src/vad.rs`,
`src/stt.rs`, `src/ydotool.rs`, `src/detect.rs`, plus the parts of `src/main.rs`
they cannot be understood without (the `INTERRUPT` counter, `Session`, the probe
commands). Findings are unranked. Each one says how a fix could be enforced.

Existing enforcement read first: `[workspace.lints.clippy]` in `Cargo.toml` and
the gremlin check run by `brokkr check`. Neither one covers any finding below.
The one structural guard in scope is the compile-time
`assert!(PIECE_FRAMES * FRAME_SAMPLES == LONGEST_CLIP)` in `dictation.rs`, and it
is the right model for several of these findings.

## 1. One value, one owner

### 1.1 The sample rate is written as a literal at many sites
`16000` / `16_000` appears in `pipeline.rs` (`audio.len() as f32 / 16000.0`),
`stt.rs` (`is_impossibly_long`: `letters * 16_000`, and four times in tests),
`vad.rs` (`synthetic_probe` sine), and in `main.rs` (eight times across the
probes, plus the WAV reader's `sample_rate != 16_000` check). `enroll.rs` has
`16000.0` too. There are also three named constants for it: `audio.rs`
`SAMPLE_RATE: u32`, `rost_vad::SAMPLE_RATE` (used by `boundary.rs`), and
`rost_whisper::SAMPLE_RATE` (used by `stt.rs`). `stt.rs` imports
`rost_whisper::SAMPLE_RATE` and still spells `16_000` by hand in
`is_impossibly_long`. Nothing has diverged yet, because every one of them is
16 kHz. But no single type or constant says "the pipeline's rate", and nothing
checks that the three crate constants agree.
Fix: one `crate::SAMPLE_RATE` (or a `Samples`/`Seconds` newtype with a
`seconds()` method) re-exported from one place, and a `const _: () = assert!`
that `rost_vad::SAMPLE_RATE == rost_whisper::SAMPLE_RATE` and that both equal the
capture rate in `audio.rs`. The literals could be caught by a brokkr text rule
that rejects `16000`/`16_000` outside the defining sites. The duplication
across crates is justified, because the library crates have no dependencies on
each other. The assert is what keeps those copies in step.

### 1.2 The 28 s piece length has two owners
`boundary.rs` writes `PIECE_FRAMES = (28 * SAMPLE_RATE) / FRAME_SAMPLES` as a
literal. `stt.rs` derives `LONGEST_CLIP` from `FULL_CONTEXT - CONTEXT_MARGIN`.
The two must agree, and the compile-time assert in `dictation.rs` makes them
agree, but only in the røst binary. `rost-live` has its own copy of the
dependency (its own STT margin), and nothing ties it to `boundary.rs`'s 28. If
someone retunes `CONTEXT_MARGIN` (the docs record that 50 and 75 were tried),
the røst build fails, which is good. The cause, though, sits in a file of
another crate. Fix: make the margin, or `LONGEST_CLIP`, a `rost-whisper` or
`rost-live` export and derive `PIECE_FRAMES` from it. Then there is one owner,
and the assert is no longer needed.

### 1.3 `boundary.rs` is compiled into the binary from another crate's source tree
`dictation.rs` uses `#[path = "../crates/rost-live/src/boundary.rs"] mod boundary;`.
That file then belongs to two crates at once, gets its lints and visibility from
whichever crate includes it, and can only use paths that resolve in both
(`rost_vad::...`). If someone edits `rost-live` and has it use `crate::` there,
the røst build breaks in a way that is hard to read. Its `pub` fields
(`probabilities`, `threshold`) are written directly by `Dictation`, so
`Dictation` and `rost-live` both keep `probabilities` in step with their audio
buffers. That is two writers sharing one invariant (see 7.2). Fix: export
`Boundary` from `rost-live` as a real public item, or move it into `rost-vad`
next to `cut_point`. To enforce it, add a brokkr text rule that bans
`#[path = "../crates`.

### 1.4 Diagnostic cadence is written twice
`vad.rs` and `wakeword.rs` each hard-code `Duration::from_secs(3)` for their
"diag" lines, and each keeps its own `Instant` and its own counters. AGENTS.md
documents "every 3 seconds" as one fact. Fix: one `DiagWindow` helper that owns
the period and the clock (see 6.1). That can be enforced structurally, because
the helper is the only thing that holds the constant.

### 1.5 The enrollment path and the models directory have two owners
`detect.rs` and `enroll.rs` each build `Path::new("enrollments").join(format!("{name}.json"))`.
`main.rs` gives `Enroll` and `Detect` a CLI default of `./models/wake_word`,
while the wake-word path reads `config.wake_word.models_dir`. The two can
already disagree: if `config.toml` points elsewhere, `detect` and `enroll` still
use `./models/wake_word` unless the flag is passed. That is a fact, not a
prediction. Fix: an `enroll::path(name)` function, with the CLI flag defaulting
to the config value (`Option<PathBuf>` that falls back to config). This could be
tested.

### 1.6 Frame duration is written as `512.0 / 16_000.0` in the probes
`run_probe_vad` writes `i as f32 * 512.0 / 16_000.0`, although
`rost_vad::FRAME_SAMPLES` exists. Fix: use the constant. The same text rule as
1.1 would catch it.

### 1.7 Hallucination phrases list case variants that a case-insensitive comparison already covers
`HALLUCINATION_PHRASES` lists `[MUSIC]`, `[music]` and `[Music]`, and also
`Subscribe` and `subscribe`, `you` and `You`, and so on. `is_hallucination`
compares with `eq_ignore_ascii_case`, so half of the list does nothing. Every
bracketed or parenthesised entry shorter than 30 bytes is also caught by the
generic bracket rule, so those entries are dead twice over. The list
misleads anyone tuning it, and it holds the same phrase several times. Fix:
keep one lower-case entry per phrase, with no bracketed entries, and add a unit
test that asserts there are no case duplicates and nothing the bracket rule
already covers.

## 2. Values nobody can find, change, or trust

### 2.1 The tunables of the pipeline are scattered, and nothing lists them
These are the tunables that decide how a dictation behaves:
`MAX_SECONDS = 300` (`dictation.rs`), `PIECE_FRAMES`/`MIN_PIECE_FRAMES`/
`MIN_WORD_GAP`/`MAX_WORD_FRAMES` (`boundary.rs`, in another crate),
`CONTEXT_MARGIN`/`NGRAM_SIZE`/`MAX_REPETITIONS`/`MAX_LETTERS_PER_SECOND`/
the hallucination list (`stt.rs`), `QUEUE_LEN`/`GAP_MARK` (`pipeline.rs`),
`BASE_LIMIT`/`LIMIT_PER_BYTE`/`POLL_INTERVAL` (`ydotool.rs`), the 3 s diag
periods, and the VAD thresholds from `config.toml`. Some are config, some are
consts, and one lives in another crate's source. A person tuning endpointing
has to know all five files. Apart from the `rost-live` one, the placement is
defensible, because each const sits next to the code it explains, and the doc
comments are good. What is missing is an index: `reference/` has no "tunables"
table. Fix: a `reference/tunables.md`, or a `tunables` module that re-exports
them, with a test that the doc names every one of them. This can only be
partly enforced. A test could compare the `const` names in these files with
the doc.

### 2.2 `MAX_SECONDS` cannot be injected
`Dictation::new` takes `VadConfig` but hard-codes `MAX_SECONDS` into
`config.endpoint(MAX_SECONDS)`. So no test can check `End::Limit` without
feeding 300 s of frames (9375 frames). `dictation.rs` has no such test, and
`listener.rs` has no tests at all. Fix: pass the limit in (as a field of
`VadConfig` or a `DictationLimits` struct), with the const as the default. This
can be enforced by a test once the value can be injected.

### 2.3 The ydotool program and its arguments are fixed
`Command::new("ydotool")` with `["type", "--file", "-"]` is fixed in
`type_text`. Tests work around it by calling the private `run` with `sh`, so
`type_text` itself (its time limit and the empty-text early return) is never
exercised as a whole. On a host where ydotool sits outside `PATH`, or where
ydotool 0.x has a different CLI, it fails with "is it installed". Fix: an
`Output` trait or a `TypeCommand` built from config (`[output] program = ...`)
and handed to `Pipeline`. That would also give the worker loop a test seam
(see 2.4). This could be tested.

### 2.4 The worker loop cannot be tested
`worker_loop` reaches `crate::is_interrupted` (a global), calls
`ydotool::type_text` directly, and needs a real `Transcriber` (a loaded model).
Its staleness and interruption rules (skip stale, re-check after transcribing,
last check before typing, clear texts on a new id) have no test. Fix: make the
worker generic over a `transcribe` function and a `type` sink, and hand it a
cancellation token instead of the global (see 7.1). Then it can be tested.

### 2.5 The language is checked at startup, but the vocabulary and the model path are not
`stt::options` parses the language and fails early, which is good. `vad::load`
and `Transcriber::new` also fail at startup, which is good. `[stt] vocabulary`
is trimmed silently, so an entry with a stray comma produces
"a,, b." with no warning. This is minor. Fix: validate it in `Config` and
reject entries that contain `,` or `.`. This could be tested.

## 3. One channel, one implementation

### 3.1 `detect.rs` reports with `println!`
All of `detect::run`'s output (loaded templates, threshold, "Listening...",
distances, `>>> DETECTED`) goes to stdout with `println!`. Startup errors go
through `tracing`, and the AudioStream and extractor log through `tracing`
too, so the operator sees two interleaved formats. For a CLI tool that is
arguably the intended output channel, but then it should be one deliberate
report path, not mixed with info logs. The probes in `main.rs` mix them the
same way. `run_transcribe` logs `Transcription: ...` at info level and also
`println!`s it, so the text appears twice. Fix: decide that probe and CLI
results go to stdout and diagnostics go to tracing, and route the results
through one `report!` helper. To enforce it, add the clippy lint
`print_stdout` with an `allow` on the report module only.

### 3.2 The full transcription text is logged at info level, twice
`pipeline::transcribe` logs `info!("Transcribed: {text:?}")`.
`Transcriber::transcribe` logs `debug!("Transcribed: {text:?}")` for the same
text. The info line puts everything the user dictates (passwords, messages)
into the journal by default (see 9.1). There are two lines for one event, at
two levels. Fix: one line at debug, and at info log only the length and timing.

### 3.3 Levels for the same class of event are inconsistent
- A VAD frame error is `warn!` on every frame (`listener.rs`). A persistent
  fault produces up to 31 warn lines a second until `End::Fault` fires, and
  none of them carries the dictation id or a count.
- STT failure is `error!("STT failed: {e}")`, with no dictation id and no piece
  index. The gap it leaves is visible only as `[...]` in the typed text.
- "Dictation finished" and "Dictation abandoned" are info, and the lost
  dictation in `Session::send` is error. That is reasonable. But "Wake word
  detected! Listening..." and "Listening for wake word..." do not carry the
  dictation id either, so no line can be tied to a dictation in the log.
- `forced` cuts are warned about in `Session::handle` (main) and printed again
  by the probe, which is fine. But the decision is logged far from where it is
  made.
Fix: give every pipeline log line a `dictation` field, using a `tracing` span
entered per dictation in `Session` and in the worker. That can be enforced
structurally, because the span carries the id.

### 3.4 Nothing is logged for significant events
- The worker thread can panic (for example on an engine bug). Then
  `try_send` fails, and the user sees "The transcription worker is stuck or
  gone" for every later dictation, forever. Nothing says which of the two it
  was, and nothing restarts the worker. The `JoinHandle` is dropped.
- A dictation lost because the queue was full also loses the jobs already
  queued for it. That is correct, but the log does not say how many seconds
  of audio were thrown away.
- `Event::Started` during a still-transcribing previous dictation silently
  kills that dictation (see 13.1). Only a debug line is written.
Fix: keep the `JoinHandle` and check `is_finished()` when a send fails. Report
it, or respawn the worker. This could be tested.

### 3.5 `GAP_MARK` is operator-facing text typed into the user's window
`[...]` is typed into whatever window has focus when a piece fails. That is a
deliberate design, but it is a fixed string with no config entry, in a
program whose output is otherwise only the user's words. Note it as a
tunable (2.1).

## 4. Errors

### 4.1 Typing failures go nowhere except the log
`worker_loop` logs `Failed to type the dictation` at error level and moves on.
The user, who is looking at a window and not at the journal, gets no signal
(no sound, no notification), and the text is gone for good: it is not saved
anywhere. The doc comment is right that it must not be retyped, but it could
be kept. Fix: on failure, write the text somewhere the user owns (for example
`$XDG_STATE_HOME/rost/lost.txt`), or play the error sound. This cannot be
enforced mechanically.

### 4.2 STT errors lose their context
`error!("STT failed: {e}")` uses `{e}`, not `{e:#}` or debug, and has no
duration or piece number. `warn!("The second transcription failed: {e}")` is
the same. `warn!("VAD error: {e}")` is the same. Contrast `ydotool`, which
uses `{e:#}`. Fix: be consistent about `{e:#}` for anyhow errors and include
the ids. A clippy lint cannot catch this. A brokkr text rule could flag
`{e}"` inside `error!`/`warn!`.

### 4.3 `detect::run` cannot be stopped cleanly and turns a lost microphone into an exit
`audio_stream.recv()?` ends the command on the first audio interruption. The
main loop reopens the microphone in that case (see `reopen`). This is
another policy for the same failure (see 5.1). `detect` also installs no Ctrl+C
handler, which is acceptable.

### 4.4 Empty templates are not refused
`detect.rs` uses `min().unwrap_or(1)`. An enrollment file with zero templates
makes `best_match_distance(query, &[])` run every frame. It presumably returns
infinity, so detection is silently never possible. Fix: refuse to start with
"no templates in {path}". This could be tested.

### 4.5 `remove_repetition_loops` changes whitespace in all text with 6 or more words
It rebuilds the text with `join(" ")`, so a newline or double space that
whisper produced is collapsed, even when no loop is found. That is probably
harmless, but it is a silent transformation. Returning `text.to_string()` when
nothing was removed would make it exact. This could be tested.

## 5. Policy invented per call site

### 5.1 Audio-loss handling has three policies
In the main loop, the listener's `audio_lost`, the session's handling and
`reopen` with backoff. In `detect.rs`, the command exits. In `enroll.rs`,
presumably it exits as well. Fix: `AudioStream` could offer a
`recv_reconnecting` used by all three. This can be enforced structurally, if
`recv` is no longer public.

### 5.2 Three implementations of "wait for a deadline"
`ydotool::run` polls `try_wait` every 10 ms against an `Instant` deadline.
`pulse.rs` and `audio.rs` implement their own deadlines. Polling a child every
10 ms is a choice of its own: `pidfd` with `poll(2)`, or `wait_timeout`, would
avoid both the 10 ms latency and the polling. This is minor, but it is policy
invented at the site.

### 5.3 What is dropped as quiet audio is decided in three places
`Dictation::cut` drops quiet pieces. `Dictation::finish` drops a quiet rest.
`pipeline::join` drops empty texts, and `Transcriber` drops hallucinations.
They are layered rather than duplicated, and the comments explain each one.
They are listed here because "what whisper never sees" is a single rule with
no single home. A reference entry would answer it. This cannot be enforced.

## 6. Ambient dependencies

### 6.1 The clock in `vad.rs` and `detect.rs`
`SileroVad` reads `Instant::now()` for its diag window, so the output of
`probe-dictation` (which uses `Listener`, and so `SileroVad`) depends on wall
time. A fast replay logs one VAD diag line per 3 s of CPU time, not per 3 s of
audio. Counting frames (93.75 frames per 3 s) would be deterministic and would
mean the same thing for live audio and for files. `detect.rs` has the same
problem with its refractory period (`Instant`), which in audio-time would be
24 embeddings. Fix: count frames. Enforce it with the clippy
`disallowed_methods` lint on `Instant::now` outside the audio and pulse
modules.

### 6.2 The working directory
`load_config` reads `./config.toml`. `detect`/`enroll` read and write
`./enrollments/`. The CLI default is `./models/wake_word`. Config paths for the
models are relative too. Started from systemd or from another directory, røst
refuses to start ("config.toml not found in the current directory"). That is a
refusal, which is the safe outcome, but it fits a host layout of one checkout
(see 11.1).

### 6.3 The global interrupt counter
See 7.1. The worker, `Session` and the Ctrl+C handler all reach a process
global through `crate::is_interrupted`/`crate::interrupt`, rather than being
handed a token.

## 7. Shared state and locking

### 7.1 The interrupt counter is two concepts in one global
`INTERRUPT` is both "cancel everything" and "the id of the current dictation".
`Session::handle(Started)` bumps it to start a dictation. `Abandoned` bumps it
to cancel. `send` failure bumps it. Ctrl+C bumps it. Whether that is safe rests
on the order of the calls: `Session.dictation` must be set from the same bump
that starts the dictation, and every other bump must come only between
dictations or cancel the current one. Ctrl+C calls `interrupt()` from the
signal handler thread while the main loop may be in `Session::handle`. That is
harmless today only because the result cannot make a later dictation look
current. Consequences:
- Starting a new dictation cancels the previous finished one that is still
  transcribing or still waiting to be typed (13.1).
- `Event::Abandoned` bumps the counter although `Session.dictation` stays at the
  old value. Any job of the old id that is still being sent is stale, which is
  intended. But the intent is implicit.
Fix: give the worker a per-dictation `CancelToken` (an `Arc<AtomicBool>` or
generation pair) created by `Session` on `Started` and kept with the jobs.
Cancel means cancel this dictation, and starting a new one does not cancel the
old one unless policy says so. This can be enforced with a type: the global
goes away, and a `Job` cannot be built without its token.

### 7.2 `Boundary::probabilities` and `Dictation::audio` must stay the same length
`Dictation::push` pushes one probability per frame, `cut` drains both by
`cut.at`, and `remove_last_word` truncates both. Nothing structural ties the
two together: `probabilities` is a `pub` field of a type from another crate.
`rost-live` keeps the same invariant independently. Fix: let `Boundary` own the
frame buffer as well (a `Vec<(frame, Option<f32>)>`, or `Boundary<T>`
generic over the per-frame payload). That can be enforced structurally, and a
`debug_assert_eq!` on the lengths would catch drift meanwhile.

### 7.3 The worker's `dictation` starts at 0, which is also the counter's initial value
`worker_loop` initialises `dictation = 0`. The first job has id at least 1, so
`texts.clear()` runs, which is fine. But an id of 0 means both "none yet" and
"the counter's start". `Option<u64>` would say it.

## 8. Unbounded growth

### 8.1 `Listener::partial` and `Dictation::audio` are bounded, but only by policy
`partial` holds less than a frame. `Dictation::audio` is bounded by
`PIECE_FRAMES` between cuts plus `MAX_SECONDS`, and
`boundary.probabilities` likewise. Fine.

### 8.2 The worker's `texts` is bounded by `MAX_SECONDS / 10 s`, and the queue by `QUEUE_LEN`
`QUEUE_LEN = 64` holds at most about 64 x 28 s of audio = 1.8 s x 16k x 4 B x 64
= roughly 115 MB of f32 in the worst case. It is bounded, but large. The comment
reasons from 10 s minimum pieces, and that minimum lives in another crate
(`MIN_PIECE_FRAMES`). With `MAX_SECONDS = 300`, a dictation has at most 30
pieces, so 64 slots are more than two dictations. Fix: derive `QUEUE_LEN`
from `MAX_SECONDS / MIN_PIECE_SECONDS + 1` with an assert, so the comment
cannot go stale. A const assert can enforce it.

### 8.3 `detect.rs` shifts its window with `Vec::remove(0)`
The window is bounded, but it is O(n) per embedding. Use a `VecDeque`. This is
minor.

### 8.4 Ydotool reaper threads
`abandon` spawns one thread per timed-out ydotool. If `ydotoold` hangs for good
and `kill` cannot reap (D-state), every dictation leaks a thread and a zombie.
That is bounded by the number of dictations only. This is minor. A single
reaper would bound it.

## 9. Secrets or personal data in diagnostic output

### 9.1 Every dictation's text is logged at info level
`pipeline::transcribe` writes `Transcribed: {text:?}` at the default `info`
filter. Under systemd or `brokkr run` with output kept, everything the user
says (passwords dictated into a field, private messages) ends up in the
journal. `[stt] vocabulary` (names) is not logged. Fix: info should log only
bytes and duration. Text should go to debug, or behind an explicit
`log_text = true`. Enforcement is partial: a test with a captured subscriber at
info level could assert that no line contains the transcribed text.

## 10. Code that is no longer load-bearing

### 10.1 Duplicate hallucination entries
See 1.7. The case variants and the bracketed entries cannot match anything the
generic rules would not already match.

### 10.2 `pipeline::transcribe` and `Transcriber::transcribe`
The pipeline wrapper only logs and maps errors to `None`. It exists so that
`probe-dictation` can share it, which is load-bearing, but the duplicate log
line (3.2) is not.

### 10.3 `detect` and DTW enrollment are a parallel wake path
`detect.rs` is a CLI around DTW templates. Whether the main loop uses DTW
enrollments was not verified from this scope: `WakeWords` uses openWakeWord
classifiers and `wakeword.rs` appears not to read `enrollments/`. If nothing in
the main loop reads enrollments, then `detect`, `enroll`, `dtw` and
`ENROLLMENT_FORMAT_VERSION` form an experiment, not a feature. AGENTS.md lists
"Custom word enrollment" as a key concept. That needs checking by the wake and
enrollment scope.

### 10.4 `Event::Finished.reason` and `Abandoned.reason` are `&'static str`
They are used only for log text. That works, but an enum would let tests
assert the reason and keep the log text in one place. This is minor.

## 11. Host assumptions

### 11.1 The current directory is the install layout
`config.toml`, `enrollments/`, `models/wake_word` and the model paths in config
are all relative to the CWD. This assumes a single checkout run from its root.
On a host where røst runs as a service or from `$PATH`, it refuses to start,
and `detect`/`enroll` read and write `enrollments/` wherever they were started.
`enrollments/` is not under a location røst owns. Where it should go: config at
`$XDG_CONFIG_HOME/rost/config.toml` (with `--config` to override), enrollments
and lost text at `$XDG_DATA_HOME/rost/` or `$XDG_STATE_HOME/rost/`, and models
in `$XDG_DATA_HOME/rost/models` or a config-given absolute path. Resolve them
once at startup.

### 11.2 ydotool version and timing
`LIMIT_PER_BYTE` is derived from "ydotool 1.0.4 holds a key for 20ms and then
waits for 20ms". Other versions or `--key-delay` settings make the limit wrong.
A slower one gets killed mid-text, and the user sees a partial dictation plus an
error. The version is not detected. The limit is per byte, but ydotool types
per character, and multi-byte Norwegian letters (æøå) are 2 bytes, so the
limit errs on the generous side for them, which is fine. Fix: query
`ydotool --version` once at startup, or make the delays config, and pass
`--key-delay` explicitly so that the assumption becomes a fact. This could be
tested.

### 11.3 Linux-only `memfd_create`
`ydotool.rs` calls `libc::memfd_create`. It is fine on Linux >= 3.17, and røst
is Linux-only anyway (`/dev/uinput`). But it is `unsafe` FFI for something
`rustix::fs::memfd_create` or a `tempfile` in `$XDG_RUNTIME_DIR` would do
safely. On a kernel without memfd it fails with an OS error, which is a refusal
per dictation, not at startup. Fix: check it once at startup.

### 11.4 Test writes under `target/`
`ydotool::tests::a_hanging_command_is_stopped` creates a tempdir with
`tempdir_in("target")`. That relies on the CWD being the crate root (true under
cargo) and writes into the build output directory, which belongs to cargo.
The project rule forbids `/tmp`, so this is a deliberate choice. The proper
owner would be `env!("CARGO_TARGET_TMPDIR")`, which cargo provides for exactly
this purpose (integration tests only; for unit tests, `CARGO_MANIFEST_DIR`
joined with `target`). It can be enforced with a text rule against
`tempdir_in("target")`. The test also sleeps 2 s by design (2.x: no injection
point for the child's lifetime).

### 11.5 `sh`, `wc`, `sleep` and `touch` in tests
The ydotool tests assume a POSIX shell with coreutils. That is fine on Linux,
but worth noting.

### 11.6 Core count, threads and NUMA
The worker is one thread, and `EngineOptions::default()` decides the whisper
thread count inside `rost-whisper` (not checked from here). The pipeline itself
makes no assumption about core count. Whether the engine default suits the
second program's non-AVX2 CPU belongs to the rost-whisper scope.

## 12. Smaller observations

- `listener.rs` copies `partial` on every call (`rest.to_vec()` after
  `mem::take`). A `drain`, or keeping a fixed `[f32; FRAME_SAMPLES]` with a fill
  index, avoids the allocation per audio chunk. This is an optimisation, noted
  only because the audio path is supposed to avoid allocation.
- `Listener::process` does not reset the VAD when `handle` returns `false`. The
  next `Started` resets it, so nothing is wrong.
- In `Listener::frame`, a cancel word in the same frame as `End::Silence`
  abandons the dictation. That is as documented ("cancel wins").
- `vad.rs` `diag_min_prob` starts at 1.0, so a window with zero frames would
  log min = 1.0. That cannot happen, because the log runs inside `process`
  after a frame.
- `stt.rs` `remove_repetition_loops` caps n-grams at 10 words (`.min(10)`), an
  unnamed tunable.
- `is_hallucination` uses `trimmed.len() < 30` (bytes) for the bracket rule,
  another unnamed tunable.

## 13. Bugs and surprises

### 13.1 A new wake word discards the previous dictation before it is typed
`Session::handle(Started)` calls `interrupt()`, which makes every job of the
previous dictation stale. If the user finishes a long dictation and says the
wake word again before the worker has transcribed and typed it (a 28 s piece on
medium can take seconds), the earlier dictation is cancelled mid-transcription
and never typed. The only trace is a debug line ("Interrupted while
transcribing" or "Skipping audio of an interrupted dictation"). The `Job` doc
says "Once another interrupt has come, the job is stale", so it is consistent
with the code. But a finished dictation is not something the user cancelled.
Fix: give each dictation its own token (7.1), so that `Started` does not cancel
a dictation that has already finished. A test can enforce it once the worker
can be tested (2.4).

### 13.2 Ctrl+C also cancels a finished dictation that is still being typed
The handler interrupts so the worker "should not type meanwhile". `ydotool`
may already be running. The interrupt cannot stop it, and the process may
exit in the middle of typing. That is probably acceptable, but it is
undocumented.

### 13.3 `probe-dictation` does not mirror `Session`
The probe keeps `texts` and calls `pipeline::join`, but does not model the
staleness rule (13.1), the queue limit or `GAP_MARK` placement across
interruption. Its "typed:" line can therefore differ from what the real
pipeline types. Two implementations of the "pieces to typed text" policy:
make the worker logic a pure function over events that both use (2.4).
