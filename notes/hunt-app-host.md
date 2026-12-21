# Hygiene hunt: app-host

Scope: `src/main.rs`, `src/config.rs`, `config.toml`, `src/audio.rs` + `src/audio/`,
`src/pulse.rs` + `src/pulse/`, `src/playback.rs` + `src/playback/`. Findings are
unranked. Each one says how the fix could be enforced.

Existing enforcement, read first: `[workspace.lints.clippy]` in `Cargo.toml`
denies `unwrap_used`, `unwrap_in_result`, the cast lints, `too_many_lines`,
`let_underscore_must_use` and others. There is no `print_stdout`/`print_stderr`
lint, no `disallowed_methods` (so `std::env::var`, `Instant::now`,
`std::process::exit` are unrestricted), and no `clippy.toml`. Several findings
below are directly enforceable by adding those.

## 1. One value, one owner

**1.1 The pipeline sample rate has at least three owners, plus bare literals.**
`audio::SAMPLE_RATE` (`u32`, private), `rost_whisper::SAMPLE_RATE` (used by
`stt.rs`), and bare `16_000` / `16000.0` in `main.rs` (probe-vad, probe-wakeword,
transcribe, probe-dictation, `read_wav_pcm16_mono_16k`), `enroll.rs`, `pipeline.rs`,
`vad.rs`, `stt.rs` (`is_impossibly_long`), and `pulse/tests.rs`. Not diverged
yet, but nothing ties them: if capture changed rate, the WAV reader would still
demand 16 kHz and the probes would print wrong times. Fix: one `pub const
SAMPLE_RATE` the app reads everywhere (re-exported from the crate that requires
it, `rost_whisper`/`rost_vad`, with a `const` assert that they agree). Enforce:
a text rule in the gremlin-style check forbidding `16_000`/`16000` outside the
owning definition; or a `SampleRate` type carried by the audio buffer so time
conversions go through it.

**1.2 Seconds-from-samples is spelled ad hoc about ten times.** `x as f32 /
16_000.0` in `main.rs` (six sites), `pipeline.rs`, `enroll.rs`. One helper
(`fn seconds(samples: usize) -> f32`) next to the rate constant. Enforce with
the same literal rule as 1.1.

**1.3 The VAD frame size is restated in `run_probe_vad`.** `512.0` appears twice
in `main.rs` to turn a frame index into a time. The frame size belongs to
`rost-vad`; if it ever reported 256-sample frames (Silero at 8 kHz, or a
different model in `KNOWN`) the probe would print times off by 2x silently.
Fix: have `rost-vad` expose its frame length, or return times with the
probabilities. Enforce: make `probabilities` return `(Duration, f32)` so the
caller has nothing to multiply.

**1.4 Audio chunk sizes are three unrelated numbers.** `CHUNK_SAMPLES = 512`
(32 ms) in `audio.rs`, `FRAGMENT_MS = 32` in `pulse.rs` (the server fragment,
chosen to match the chunk but not derived from it), and `chunks(160)` (10 ms) in
both `run_probe_wakeword` and `run_probe_dictation`. The probes deliberately
feed a different granularity than live capture, which means probe-dictation is
not "everything but the microphone": the listener sees 160-sample calls in the
probe and 512-sample calls live. If the listener has any chunk-size sensitivity,
the probe hides it. Fix: one `CHUNK_SAMPLES` read by capture and probes (or a
documented reason to differ, with the probe made to use both). `FRAGMENT_MS`
should be derived from `CHUNK_SAMPLES` and the rate. Not mechanically
enforceable beyond a test that runs the listener at both chunk sizes and
compares events.

**1.5 Bytes per sample has two owners inside `pulse.rs`.** `BYTES_PER_SAMPLE =
size_of::<f32>()` at module level, and `const BYTES: u32 = 4` inside
`bytes_in`. Also `audio.rs` uses `size_of::<f32>()` directly in `read_audio`.
`wire::FLOAT32_LE` is the format they all depend on. Fix: one constant derived
from the format tag. Enforce: none practical beyond review; a type
`SampleFormat` with a `bytes()` method would make the second spelling pointless.

**1.6 The server deadline is two constants with one meaning.** `audio::OPEN_LIMIT`
(5 s) and `playback::SERVER_LIMIT` (5 s), plus `FIRST_AUDIO_TIMEOUT` (5 s) which
is a different meaning with the same value, and `pulse/tests.rs::LIMIT` (5 s).
Fix: `pulse::SERVER_LIMIT` owned by the client, read by both callers. Enforce:
make `Connection::open` take no argument and own its limit, so callers cannot
spell their own.

**1.7 The magic device name `"default"` is spelled at four sites.**
`config::default_str`, `audio::choose_device` (`wanted == "default"`),
`playback::AudioPlayer::new` (log fallback `unwrap_or("default")`), and the test
`ROST_TEST_OUTPUT` fallback. The rule "the literal string default means the
server's default" lives only in `choose_device`. A device whose internal name or
description really is `default` can never be selected (minor). Fix: config
deserializes into `enum DeviceChoice { ServerDefault, Named(String) }`, and
`choose_device` matches on it. Enforce: the type makes the string comparison
unrepresentable.

**1.8 The wake-word models directory has three owners, and they already
diverge in behaviour.** `config::default_models_dir()` = `./models/wake_word`,
and the CLI `--models-dir` default on both `Enroll` and `Detect` =
`./models/wake_word`. `Enroll`/`Detect` ignore `config.wake_word.models_dir`
entirely even though `load_config` has already loaded it. So a user who moves
the models and edits `config.toml` gets a running daemon but failing
`enroll`/`detect` (and, worse, could enroll against one mel/embedding model and
detect live with another, which the `ENROLLMENT_FORMAT_VERSION` guard does not
catch because it versions code, not files). Fact, not prediction: the copies
are different sources for one value today. Fix: CLI flag `Option<PathBuf>`
defaulting to `config.wake_word.models_dir`. Enforce: one `default_models_dir`
function referenced by clap's `default_value_t`, or drop the flag.

**1.9 `enrollments/` is spelled in two files.** `enroll.rs` and `detect.rs` each
build `Path::new("enrollments").join(format!("{name}.json"))`. Not configurable,
relative to cwd. Fix: one `enroll::path_for(name)` (and a config key). Enforce:
text rule or simply one function.

**1.10 WAV PCM-16 format knowledge has three owners.** `main.rs::read_wav_pcm16_mono_16k`
(reader), `audio.rs::wav_header` + `WavDump::write_samples` (writer), and the test
helper `wav()` in `playback.rs` tests. The reader and writer disagree on
scaling: writer maps `1.0 -> i16::MAX` and clamps; reader divides by
`i16::MAX`, so `i16::MIN` reads as `-1.00003`. Tiny, but it is a divergence.
`playback.rs` also decodes WAV via symphonia, a fourth reader. Fix: one `wav`
module (reader + writer) used by dump, probes, transcribe, and tests; or use
symphonia for reading everywhere and keep only the writer. Enforce: a
round-trip test on the single module.

**1.11 The config-file-not-found message restates the schema.** `load_config`
says "Required sections: [audio], [wake_word], [vad], [stt]", a hand-copy of
`Config`'s non-`Option` fields. Correct today; drifts when a section is added.
It also points at "see README" for the format rather than at `config.toml`
itself. Fix: drop the list (serde already names a missing field) or generate
it. Not enforceable except by deletion.

**1.12 Exit code 130 is a bare literal** in `set_ctrlc_handler`. Only one site,
so a naming finding: a `const EXIT_INTERRUPTED`. Also `process::exit` skips
`WavDump::drop`, so a second Ctrl+C leaves a dump with a zero-length header
(the AGENTS.md text says "sized correctly on graceful Ctrl+C shutdown", which is
true only for the first). Enforce: `disallowed_methods = ["std::process::exit"]`
with one allowed site.

**1.13 Environment-variable resolution rules disagree.** `pulse::Connection::open`
treats an empty variable as unset (`.filter(|v| !v.is_empty())`) and requires
UTF-8 (`env::var`, so a non-UTF-8 `HOME` silently disappears).
`WavDump::from_env` uses `var_os` and treats empty as a path: `ROST_DUMP_WAV=`
yields a warn "could not open \"\"". `RUST_LOG` via `EnvFilter::try_from_default_env`:
an invalid value is silently replaced with `info` (error swallowed; see 4.1).
Test-only `ROST_TEST_INPUT/OUTPUT/SECONDS` use `env::var().ok()` with neither
rule. Four rules for one question. Fix: one `env` helper (`fn var(name) ->
Option<OsString>` with "empty = unset"), and read every variable once at
startup into a struct (see 2.3). Enforce: `disallowed_methods` for
`std::env::var`/`var_os` outside that module.

## 2. Values nobody can find, change, or trust

**2.1 The tunables of the host layer are scattered and none are in config.**
`REOPEN_INTERVAL` (`main.rs`), `OPEN_LIMIT`, `FIRST_AUDIO_TIMEOUT`,
`NO_AUDIO_TIMEOUT`, `CHUNK_SAMPLES`, `CHANNEL_CHUNKS` (`audio.rs`),
`FRAGMENT_MS`, `PREBUFFER_MS`, `MAX_FRAME`, `VERSION` (`pulse.rs`, `wire.rs`),
`SERVER_LIMIT` (`playback.rs`). `FIRST_AUDIO_TIMEOUT` in particular is the
Bluetooth-headset wake time, which is a per-hardware fact a user would want to
raise. Nothing lists them. Some are protocol facts (VERSION, MAX_FRAME), some
are tuning. Fix: a `[audio.timing]` (or similar) config section with defaults
for the tuning ones, the protocol ones left as constants. Not mechanically
enforceable; a doc table in `reference/` that a test checks against the
constants would be.

**2.2 Timeouts have no injection point, so tests wait them out.**
`a_microphone_that_stops_without_a_word_is_lost` sleeps `NO_AUDIO_TIMEOUT / 2`
and then waits for the full 2 s timeout; any test of the first-audio path would
wait 5 s; the reopen loop's 2 s interval is untestable. `read_audio` reads
`capture_time()` (CLOCK_BOOTTIME) and `Instant::now()` directly, so suspend
handling, which the code goes to real lengths for, has no test at all. Fix:
`Capture` takes a `Timing { first, idle }` and a clock trait (`fn now() ->
Duration`, boot-time based). Enforce: `disallowed_methods` on `Instant::now`
in `audio.rs`/`pulse.rs`.

**2.3 Configuration and environment are read at the moment of use.**
`ROST_DUMP_WAV` is read inside `AudioStream::start`, so `enroll` and `detect`
also dump (and overwrite the same file) whenever the variable is set, which is
probably not intended. `PULSE_SERVER`, `PULSE_RUNTIME_PATH`, `XDG_RUNTIME_DIR`,
`PULSE_COOKIE`, `XDG_CONFIG_HOME`, `HOME` and `/proc/self` are re-read on every
`Connection::open`, i.e. on every reopen and every wake sound. Cookie files are
re-read from disk on every wake sound. Fix: resolve the server address and
cookie once (`pulse::Server::discover()`), validate, log the chosen socket at
startup, and hand it to every `Connection`. Enforce: `Connection::open` takes a
`&Server`, so it cannot read the environment.

**2.4 `sound_volume` is not validated.** Negative, NaN, or `> 1.0` are accepted
and multiplied into the samples; `> 1.0` clips on the float stream (or not,
depending on the server). The VAD threshold uses a validating deserializer
(`threshold` in `config.rs`) and `beam_size` uses `NonZeroU8`: the precedent
exists and was not applied here, nor to `wake_word.threshold` (any `f32`),
`silence_duration_ms` etc. (zero accepted). Enforce: newtypes with validating
`Deserialize`, as `Threshold` already does.

**2.5 Unknown config keys are silently ignored.** No `#[serde(deny_unknown_fields)]`
on any config struct, so `silence_ms = 1500` (a typo) is accepted and the
default 3000 is used. Note the code default for `silence_duration_ms` is 3000
while `config.toml` says 2000: two values, and the shipped file is the only
thing keeping users on 2000. Enforce: `deny_unknown_fields` on every struct,
and a test that parses `config.toml` (none exists in scope).

**2.6 `VadConfig::for_enrollment` hard-codes 600 / 200 ms in code**, away from
the other VAD defaults, and builds a `VadConfig` with a `model_path` copied
from the real one: the enrollment tuning is a second VAD config nobody can set.
Enforce: none; move to config or to `enroll.rs` with the other enrollment
constants.

## 3. One channel, one implementation

**3.1 Subcommand output mixes `println!` and `info!` with no rule.** In
`run_probe_vad` the summary goes to `info!` (stderr, filtered by `RUST_LOG`)
while the frames go to stdout; in `run_probe_wakeword` both summary and frames
go to stdout; `run_transcribe` prints the text both as `info!` and `println!`.
`RUST_LOG=warn brokkr run -- probe-vad` loses the summary line but keeps the
frames. Rule worth stating: subcommand results to stdout, diagnostics to
tracing. Enforce: `print_stdout = "deny"` workspace-wide with `#[allow]` on a
single `report` module the subcommands write through.

**3.2 The daemon's operator text is assembled ad hoc.** Device listings are
formatted in `list_devices` (`"{:?} ({})"`), again in `choose_device`'s `names`
closure, and again in `AudioStream::reopen` ("Listening to {:?} ({})"). One
`Display for Device`. Enforce: none beyond the impl existing.

**3.3 Logs omit identifiers.** `Session::handle` logs "Wake word detected!",
"Dictation finished", "Dictation abandoned" without the dictation id
(`self.dictation`), which is exactly what ties them to the pipeline worker's
lines. "Audio interrupted" does not name the device. "Could not play the
sound" does not name the sink. Fix: structured fields (`dictation =`,
`device =`). Enforce: none.

**3.4 Level inconsistency for the same event class.** A forced cut is `warn!`;
a lost dictation is `error!`; the microphone being lost is `error!` at first
and then the retry is `warn!`/`debug!`. A failed wake sound is `warn!`. A
second Ctrl+C exits with nothing logged. Fine individually, but no stated rule.

**3.5 Repeated warn on every wake.** `playback::play` calls `choose_device` on
each sound with `previous = None`, so when `output_device` is ambiguous the
"Several devices match" warning is logged once per wake word, forever, from
the `wake-sound` thread. The capture path avoids this by passing `previous`.
Fix: resolve once in `AudioPlayer::new` and remember the name, passing it as
`previous` (also fixes 5.2).

**3.6 Significant events with no log.** The chosen server socket (which of
`PULSE_SERVER`/runtime path/`/run/user`/`/run/pulse` won) is never logged on
success. Falling back to a zero cookie is not logged. `WavDump` write failures
are silent (see 4.3).

## 4. Errors

**4.1 Invalid `RUST_LOG` is swallowed.** `try_from_default_env().unwrap_or_else(..)`
turns a typo into silent `info`. Fix: distinguish "unset" from "invalid" and
print the parse error (to stderr, since tracing is not up yet). Enforce: none.

**4.2 Cookie read failures are swallowed into a zero cookie.**
`cookie()` uses `.filter_map(|path| fs::read(path).ok())` and wrong-length
files are skipped, falling back to `vec![0; 256]`. A permission error on
`PULSE_COOKIE` (a file the user named explicitly) is indistinguishable from
absence; the user later sees only "access denied" from the server. Fix: an
explicitly named `PULSE_COOKIE` that cannot be read or has the wrong length is
an error; the guessed paths may fall through, but say which were tried in the
handshake failure. Enforce: none.

**4.3 `WavDump::write_samples` corrupts its own header on error.** On a write
failure it returns early, but `samples_written` was not yet updated, fine; yet
subsequent calls keep writing after a partial chunk, so the data and the count
disagree from then on, silently. Errors are never reported. Fix: on first
failure log once and disable the dump. Enforce: `let_underscore_must_use` is
already on; an `is_err() { return }` pattern escapes it.

**4.4 Context lost across the capture thread.** `Capture::read` stores errors as
`String` (`format!("{e:#}")`) in a `OnceLock<String>` and `AudioStream`
stores `Result<Capture, String>`; callers get `anyhow!("{reason}")`, so the
error chain (and any downcast to `io::Error` kind) is gone. Main then
compares formatted strings (`reason == last_reason`) to dedupe. Fix: an
`AudioError` enum (`Lost`, `TooSlow`, `ServerRefused { code }`, `NotFound`)
carried as a type; dedupe on the variant. Enforce: the type.

**4.5 `read_wav_pcm16_mono_16k` accepts a file without a data chunk** (returns an
empty vec; `run_probe_vad` then divides by zero for `global_rms`, printing
NaN) and accepts a missing `fmt ` chunk only because channels defaults to 0
and fails as "Expected mono, got 0 channels", which misleads. Fix: track
"seen fmt"/"seen data" explicitly. Enforce: a test.

**4.6 Process aborts on operator input?** None found: no `unwrap`/`expect` on
config or wire input (the lint config forbids it). The `expect("not zero")`
in `default_beam_size` is a const. Good.

**4.7 Every subcommand requires the full config.** `load_config()` runs before
dispatch, so `transcribe` fails if `[wake_word]` is missing, `enroll` fails if
`[stt].model_path` is missing. Not wrong, but the refusal is about the wrong
thing. Fix: per-subcommand config needs, or make sections optional and
validate at use by the subcommand that needs them.

## 5. Policy invented per call site

**5.1 Retry policy lives in `main.rs` only.** `reopen` retries forever at a fixed
2 s with string-dedupe logging. `AudioStream::drain` (used by enroll) tries
once and defers the error. `AudioStream::start` does not retry at all, so
røst refuses to start if the mic is unplugged at boot but survives it being
unplugged one second later. Fix: one policy in `AudioStream` (`recv` that
reopens with backoff), with `start` either sharing it or the asymmetry stated.

**5.2 Device resolution is done twice per player with different inputs.**
`AudioPlayer::new` resolves the sink to validate, discards the result, then
`play` resolves again each time. If devices change between, the sound goes
somewhere `new` never vetted. See 3.5.

**5.3 Wire validation is consistent and good.** Unknown commands are logged at
debug and ignored, damaged frames are errors, `MAX_FRAME` bounds frames, tags
are checked. `refusal` maps a handful of codes and points at "the error codes
of PulseAudio" for the rest. No finding beyond noting that
`Message::Audio { channel }` is never checked against the stream's channel in
`recorded`: audio for another channel (impossible today, one stream per
connection) would be accepted.

## 6. Ambient dependencies

**6.1 Global `INTERRUPT` static** in `main.rs` is both cancellation and the
dictation id, reached by `interrupt()` from the Ctrl+C handler, from
`Session`, and (per AGENTS.md) every stage. Ids come from a process global
rather than being handed to the session. Tests of `Session` cannot run in
parallel. Fix: an `Arc<Interrupts>` handed to `Session`, the pipeline and the
handler. Enforce: structural (no `static` atomics; `clippy::declare_interior_mutable_const` does not catch it, a text rule would).

**6.2 Clock reached directly** in `read_audio` (`capture_time`, `Instant::now`),
`pulse::time_left`, `Connection::open`, `set_deadline`. See 2.2.

**6.3 Environment and working directory reached directly** by
`Connection::open`, `WavDump::from_env`, `load_config` (cwd), all relative
model paths, `enrollments/`. See 2.3 and 11.

**6.4 `std::process::id()`** is read inside the handshake; harmless.

## 7. Shared state and locking

**7.1 `AudioStream` relies on `RefCell` borrow order.** `recv` holds
`self.capture.borrow()` across a blocking channel `recv()`; `reopen` does
`capture.replace(..)`. Safe only because `AudioStream` is `!Sync` and nobody
calls `reopen` from inside `recv` today. A future Ctrl+C or watchdog path that
wants to reopen from another thread cannot. A panic-on-borrow is the failure
mode if a callback ever reenters. Also `dump.borrow_mut()` while `capture` is
borrowed. Fix: `recv(&mut self)`/`reopen(&mut self)`; there is no reason for
interior mutability, since every caller has exclusive access. Enforce: the
signature.

**7.2 `Capture` shutdown depends on a cloned socket.** Drop shuts down the clone
to unblock the thread's read; the thread then sees an error and sets `ended`.
Structural enough, but `ended` is set "before the channel closes" only
because the thread sets it before dropping `sender`; that ordering is a
comment, not a type.

**7.3 `AudioPlayer` threads are detached.** `play` overwrites `self.thread` only
when the last one finished, and `AudioPlayer` has no `Drop`, so at shutdown a
sound thread may still hold a server connection. Benign; note that
`AudioStream::stop` exists for symmetry while the player has none.

## 8. Unbounded growth

**8.1 `Connection::pending`** collects every non-reply message while `request`
waits, unbounded. During `record` (corked) and device listing this is small;
but `request` is called with a deadline only, so a server that floods
notifications (e.g. subscription events, or audio on a stream before cork
took effect) fills it until the deadline. Bounded in practice by 5 s of
traffic. Fix: drop audio in `request`, cap `pending`.

**8.2 `Connection::buffer`** is bounded by `MAX_FRAME` (16 MiB) per frame. Fine.

**8.3 `WavDump`** grows without bound while running (about 115 MB/hour), and
the header saturates at `u32::MAX` samples (~74 h) producing a lying header.
It is a debug feature; note it.

**8.4 `play` builds the whole clip as bytes per call** (`audio: Vec<u8>`); the
wake sound is any user file, so a 10-minute MP3 is decoded fully into memory
at startup and copied per wake. A length cap or refusal in `SoundClip::load`
is owed.

## 9. Secrets and personal data

**9.1 `run_transcribe` logs the transcription at info** in addition to printing it.
For a dictation tool, transcriptions are the user's private text; the daemon
path (pipeline, outside scope) should be checked for the same. Fix: debug
level, or never.

**9.2 The cookie is never logged.** Good. `PULSE_SERVER` values are echoed in an
error, which may contain a hostname; minor.

**9.3 The dump file is created with default permissions** (`File::create`, umask)
and records everything the mic hears, including outside dictations. Should be
`0600`.

## 10. Code that is no longer load-bearing

**10.1 `AudioStream::stop`** is `drop(self)` plus a log; the log could be in
`Drop`. Harmless.

**10.2 `wav_header(num_samples, sample_rate)`** takes `sample_rate` but every
caller passes `SAMPLE_RATE`.

**10.3 `values.index()?` result discarded in `record`** and the stream index
and queue length ignored; fine as protocol skipping.

**10.4 `Message::Audio.channel`** is read only by tests.

**10.5 `config.toml` comments `wake_sound = "./sounds/wake.wav"`** but there is
no `sounds/` folder in the repo; the commented example points nowhere.
`AudioConfig::wake_sound`'s doc says "Path to WAV file" while playback
accepts six formats. Stale.

**10.6 `dump.wav` and `server.log` sit in the repository root.** `ROST_DUMP_WAV`
has no default location so it lands wherever the user pointed it, typically
the repo root. Check whether they are ignored; if not they are stray
artefacts. Suggested home: `recordings/` (exists) or a documented
`target/`-adjacent scratch directory.

**10.7 `audio::list_devices()` runs at daemon start** on its own connection,
adding a server round-trip and a full list to the log on every start. It is
load-bearing as discoverability, but there is no subcommand for it (`rost
devices` would be the natural home, and the startup listing could go to
debug).

## 11. Host assumptions and writes

**11.1 Everything is relative to the working directory.** `config.toml`, every
model path default (`./models/...`), `enrollments/`, and any relative
`wake_sound`. Run from anywhere but the checkout and røst refuses ("config.toml
not found in the current directory"). Relative paths inside `config.toml`
resolve against cwd, not against the config file's directory, so even a
`--config` flag would not be enough. Fix: `--config` (defaulting to
`$XDG_CONFIG_HOME/rost/config.toml`, then `./config.toml`), and resolve
relative paths against the config file's parent at load time, storing
`PathBuf`s. Enforce: config fields typed `PathBuf` resolved in one
`Config::load`.

**11.2 Enrollment writes go to `./enrollments/`**, which is the checkout when
run via `brokkr run`. That is user state in the source tree. Proper owner:
`$XDG_DATA_HOME/rost/enrollments` (or a config key).

**11.3 The UID is taken from `/proc/self`'s owner.** On a host without procfs, or
with `hidepid`, this is `None` and the `/run/user/<uid>/pulse/native`
candidate silently vanishes. `libc` is already a dependency; `getuid()` is
the direct answer. Silent degradation, rescued only if `XDG_RUNTIME_DIR` is set.

**11.4 `CLOCK_BOOTTIME` is Linux-only.** Correct for this program, but
`capture_time` should be documented as the Linux dependency; on another
kernel it fails at the first packet with "Read the capture clock".

**11.5 Socket discovery assumes PulseAudio's layouts**, including the system-mode
`/run/pulse/native`. Covered and correct; TCP `PULSE_SERVER` is refused with a
clear message (a proper refusal). Note `PULSE_SERVER` with a `{machine-id}`
prefix is stripped without checking the machine id, so a list meant for
several machines will try sockets meant for others; harmless for local paths.

**11.6 Cookie paths assume `$HOME/.config`** rather than `$XDG_CONFIG_HOME`
when unset, which matches PulseAudio. Fine.

**11.7 Test fixtures** use `env!("CARGO_MANIFEST_DIR")/src/playback` (fine,
owned) and `tempfile` (fine). `embedding.rs` tests read
`CARGO_MANIFEST_DIR/models/wake_word`, an ignored, downloaded folder: tests
that depend on a host-local download (outside scope, flagged).

## Other observations

- `probe-dictation` closure `report` returns nothing about whether `Session`
  would have accepted the job; the probe always returns `true` to the
  listener, so the "dictation had to be given up" path is not exercised.
- `Session::send` on failure calls `interrupt()` but `self.dictation` keeps the
  old id, so later pieces of the same dictation are sent with a stale id and
  silently dropped by the worker. Probably intended, but nothing logs it after
  the first error.
- `pulse::matching` uses `contains` on description, so `input_device = "M"`
  matches most devices; only a warning. Case-sensitive, too.
