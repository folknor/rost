# Hunt: cli-io (audio, pulse, playback, ydotool)

Scope: `crates/roest-cli/src/audio.rs`, `audio/`, `pulse.rs`, `pulse/`,
`playback.rs`, `playback/`, `ydotool.rs`, and the wiring they force in `lib.rs`,
`pipeline.rs`, `live_test.rs`, `detect.rs`, `enroll.rs`, `config.rs`.

Headline: the PulseAudio client is the best-built part of this scope, but it
talks in bytes, `u32`s and `Option<&str>`, and every caller above it re-derives
the domain from those primitives: what a usable microphone is, what "the
server's default" is, what the sample format is, how long a chunk is, and what
kind of failure just happened. The recommended end state is a small typed
`sound` layer (device identity, stream spec, typed failures, a recording handle
and a playback handle) with `pulse` reduced to protocol, and the typing edge
turned into an object with a typed outcome. Details below, then a proposed
layout.

---

## 1. Axes that should be types

### 1.1 Device identity: `String` / `Option<&str>` / `Option<String>` everywhere

A device's internal name travels as `String` (`Device::name`), `Option<&str>`
(`previous`, `source`, `sink`), `Option<String>` (`AudioStream::device`,
`AudioPlayer::sink`, `routed_sink`) and is compared against free text
(`wanted: &str`) in `pulse::matching`. Three distinct things share one
primitive:

- what the user typed in config (a pattern: exact name or substring of name or
  description),
- the server's stable internal name of a device,
- "no device named, the server picks" (encoded as `None`).

`config::DeviceChoice` already types the first and third at the config edge,
but `audio::choose_device` immediately flattens it back to `Option<String>`, so
`None` means "server default" again in `Connection::record`, `Connection::play`,
`AudioPlayer`, and in two hand-written `"server default"` log fallbacks in
`playback.rs`. `matching(devices, wanted, previous)` takes two `&str`/`Option<&str>`
that are trivially swappable (pattern vs. internal name).

Proposal: `DeviceName(String)` (server-minted only, from `parse_devices` or a
stream reply), `DevicePattern(String)` (config-minted only), and a
`Target { Default, Named(DeviceName) }` that `record` and `play` take. The
"fail rather than be moved" flag (`.bool(source.is_some())` in `record`,
`.bool(sink.is_some())` in `play`) then becomes a property of `Target`, decided
once.

### 1.2 Stream format: bytes plus a `rate: u32`

Audio crosses the `pulse` boundary as `Vec<u8>` / `&[u8]` of little-endian f32,
with a separate `rate: u32`. Consequences:

- `playback::AudioPlayer::new` encodes `f32` to LE bytes itself (`to_le_bytes`),
  so the wire sample format is decided in `playback.rs` as well as in
  `pulse/wire.rs` (`FLOAT32_LE`, `mono_float`) and `pulse.rs`
  (`BYTES_PER_SAMPLE`, `take_samples`, and a third private `const BYTES: u32 = 4`
  inside `bytes_in`).
- `audio::read_audio` has to know the byte size of a sample
  (`CHUNK_SAMPLES * size_of::<f32>()`) to cut chunks; the conversion back is
  `pulse::take_samples`, a byte-level helper exported for that one caller.
- `Reader::format` returns a bare `(u8, u8, u32)` tuple, compared against
  another tuple in `expect_mono_float`.

Proposal: a `SampleSpec { format, channels, rate }` struct in `wire`, and a
`pulse` API that takes and yields `&[f32]` / `Vec<f32>`. The byte buffer and
partial-sample carry belong inside the recording handle, not in `audio.rs`.
`bytes_in`'s `BYTES` must go: it is a second copy of `BYTES_PER_SAMPLE`.

### 1.3 Protocol integers: command, sequence, channel

`wire::command::*` are bare `u32` consts, `Message::Command { command: u32,
sequence: u32, .. }`, `Message::Audio { channel: u32, .. }`,
`Writer::new(command: u32, sequence: u32)` and `audio_frame(channel: u32, ..)`.
`Writer::new(seq, cmd)` compiles. The `match command { ... _ => }` arms in
`recorded` and `play` cannot be checked for exhaustiveness, so a new server
event silently falls into "Ignored a message". Newtypes `Sequence`, `Channel`
and an enum `Command` (with an `Unknown(u32)` arm for what the server may send)
are cheap and remove the swap class entirely. Same for the `UNSET` sentinel:
`Reader::index` already converts it to `Option`, but writers still pass
`u32(UNSET)` by hand in six places.

### 1.4 Server refusal codes

`ServerRefused { code: u32 }` with a `match` from number to prose. `lib.rs`
`ReopenCause::ServerRefused(u32)` then dedups on the raw number. A
`#[non_exhaustive] enum Refusal { AccessDenied, NoSuchDevice, Busy, ...,
Other(u32) }` would let the reopen loop branch on meaning (e.g. NoSuchDevice
and DeviceNotFound are the same operator situation, and today they dedup as
two different causes).

### 1.5 Audio failures that reach callers as `anyhow`

`AudioError` is a good typed enum (`NotFound`, `Open`, `Lost`, `TimedOut`,
`TooSlow`, `Ended`, `NotOpen`), but `AudioStream::recv` and `reopen` return
`anyhow::Result`, so every caller gets prose:

- `lib.rs::run_main_loop` logs and reopens regardless of variant.
- `lib.rs::reopen_cause` recovers the variant by walking `error.chain()` and
  `downcast_ref`ing three different types (`AudioError`, `ServerRefused`,
  `io::Error`). That is a typed outcome rebuilt from an untyped one.
- `live_test::listen` ends the whole session on any audio error, `detect` ends
  on any, `enroll` drains by reopening. None can tell `TooSlow` (our fault,
  retrying is right) from `NotFound` (config/hardware, retrying is waiting) from
  `Lost` (server restarted).

Proposal: `recv(&mut self) -> Result<Chunk, AudioError>` and
`reopen(&mut self) -> Result<(), AudioError>`, with `AudioError::Open` carrying
a typed `OpenError { NotFound{..}, NoServer, Refused(Refusal), NotAMicrophone,
Io(ErrorKind), Protocol(..) }`. `ReopenCause` then disappears: it is
`OpenError` minus its payload.

Related bug (probable): `AudioError::Open(e)` displays as the inner error's
`Display`, and its `source()` returns `SharedError::source()`, which is the
inner error itself. So `{e:#}` prints the top message twice
(`"No device matches ..: No device matches .."`). `NotFound` is also nested
*inside* `Open` (it is created by `choose_device` inside `Capture::start`, then
wrapped), which only works for `reopen_cause` because the chain walk happens to
pass through. Worth a test that pins the rendered message.

### 1.6 Typing outcome

`ydotool::type_text` returns `anyhow::Result<()>`. The doc comment states the
key domain fact - "the text must not be typed again after an error, since part
of it may already have arrived" - but nothing in the type carries it. There
are really three outcomes a caller could act on:

- `NotTyped` (ydotool missing, reaper busy, memfd failure): nothing reached the
  window; retrying or queueing is safe.
- `Partial { read, of }` / `TimedOut` / `Failed(status)`: some text may be in
  the window; never retry.
- `Typed`.

The tests assert on substrings (`"could not be reaped"`, `"not done"`,
`"failed"`, `"0 of 3"`), which is the symptom: the error text is the API. A
`TypeError` enum would let `pipeline.rs` decide (today it only logs) and let
the tests match variants.

### 1.7 Paths and durations as strings and ints

- `AudioConfig::wake_sound: Option<String>` -> `SoundClip::load(&str)` ->
  `Path::new`. Should be `PathBuf` from config down.
- `playback` caps: `MAX_CLIP_SECONDS: usize` and `MAX_CLIP_SAMPLES: usize =
  1_920_000` (which is 10 s at 192 kHz, a relationship stated nowhere). Either
  one cap in time or derive the sample cap.
- `AudioPlayer::limit` is computed as `clip seconds + SERVER_LIMIT`, then
  `set_deadline(limit)` - see 2.5.

---

## 2. Decisions made in more than one place

### 2.1 "Is this device a usable microphone?" (monitor exclusion)

Sites that each answer it:

1. `pulse::parse_devices` decides `monitor = Capture && related.is_some()`.
2. `pulse::matching` filters `!d.monitor` (both for exact and substring).
3. `audio::choose_device` filters `!d.monitor` again to build the "There are: .."
   list for `NotFound`.
4. `audio::list_devices` filters `!device.monitor` for the "Microphone:" lines.
5. `Connection::record` rejects `device.monitor` after the server picked.
6. `Connection::recorded` treats `RECORD_STREAM_MOVED` as fatal precisely so a
   move to a monitor is never heard (comment says so).

They agree today. Drift risk: someone allows monitors in `matching` (e.g. for a
"record what plays" test mode) and the error list and listing disagree. Single
owner: make the distinction a type at parse time - `parse_devices` returns
`Vec<Source>` where `Source` is `Microphone(Device) | Monitor { of: .. }`, or
`Device { kind: DeviceKind }` with `fn is_microphone()`. Sites 2-4 then consume
"microphones" only and cannot forget the filter. Site 5 stays as a deliberate
chokepoint check.

### 2.2 "Which device do we use when none is named, or several match?"

- `config::DeviceChoice::from` decides `"default"` means server default.
- `audio::choose_device` decides `ServerDefault -> None`, empty match ->
  `NotFound`, multiple -> first with a warning unless it is `previous`.
- `pulse::matching` decides exact name beats substring, and `previous` sorts
  first.
- `Connection::record` decides that a named source must be honoured
  (`ensure!(device.name == source)`) and also sends "don't move" on its own
  `source.is_some()`.
- `Connection::play` makes the same "don't move if named" choice on its own.

`choose_device` lives in `audio.rs` but is used by `playback.rs` too, so the
capture module owns a playback decision. Single owner: a `devices` module
(sibling of `pulse`, above it) that owns `DevicePattern -> Target` resolution
including the ambiguity warning, used by both capture and playback.

Also: `AudioPlayer::new` resolves the sink once at startup with
`previous = None` and stores the name. Capture re-resolves on every reopen
(with stickiness). Playback never does, so if the user plugs a headset later,
or the sink name changes after a server restart, the wake sound goes to the
stale name forever (with `fail rather than move` on). The two halves answer
"when do we resolve the device" differently.

### 2.3 Sample format (f32 LE mono)

Answered in `wire::FLOAT32_LE` / `mono_float` / `expect_mono_float`,
`pulse::BYTES_PER_SAMPLE`, `pulse::bytes_in`'s private `BYTES = 4`,
`pulse::take_samples`, `audio::read_audio`'s `size_of::<f32>()`, and
`playback::AudioPlayer::new`'s `to_le_bytes`. Single owner: `pulse` (the
stream handle), with callers handling `f32` only. See 1.2.

### 2.4 Chunk length, fragment length, channel depth (units)

- `audio::CHUNK_SAMPLES = 512` with comment "32ms" (true only at 16 kHz).
- `pulse::FRAGMENT_MS = 32` (asked of the server in ms).
- `audio::CHANNEL_CHUNKS = 256` with comment "8s" (true only with the two
  above).
- `AGENTS.md`-level claim of `bounded(256)` is the same number.

The 32 ms chunk and the 32 ms fragment are the same decision stated twice in
two units in two files. The capture rate itself comes from
`roest::wav::SAMPLE_RATE` (a WAV module deciding the microphone's rate), while
`lib.rs` has `crate::SAMPLE_RATE = roest::vad::SAMPLE_RATE` held equal to
`roest_whisper::SAMPLE_RATE` and `roest::wav::SAMPLE_RATE` by two compile-time
asserts - pairwise-agreement checks over three copies. Tests in `pulse/tests.rs`
and `wire.rs` hard-code `16_000` again. Single owner: the capture spec should
be one value (`CaptureSpec { rate, chunk: Duration }`) taken from the
consumer's requirement (`roest::vad::SAMPLE_RATE` is the one that genuinely
cannot vary), with chunk samples, fragment bytes and channel depth derived from
it. Whether the three `SAMPLE_RATE` constants should collapse to one exported
from the lowest crate is a cross-scope question for the roest/whisper hunters;
from this scope, capture should not read the rate from `wav`.

`pulse::bytes_in` also does `rate / 1000 * ms * 4`: integer division first, so
at 22050 Hz (the shipped tone files) the prebuffer is computed for 22 kHz and
at rates below 1000 it is zero. Harmless today, but wrong; multiply first in
u64.

### 2.5 Deadlines and clocks

In `audio::read_audio`, "has the microphone been silent too long?" is answered
twice per packet: by `socket_deadline` (an `Instant`, which stops during
suspend) and by `capture_deadline` (CLOCK_BOOTTIME, which does not). Both are
reset together in one `if`, and the comment explains why both exist. This is a
pair held in step by hand; a future edit that resets one and not the other
produces either a hang across suspend or a spurious timeout. Single owner: a
`Watchdog` type holding both clocks with `fn arm(timeout)`, `fn socket_deadline()`
and `fn expired(now)`.

Separately, `Connection` has one `deadline` field that means "the request
budget from `open`" for setup and is overwritten by `set_deadline` for
playback (where it means "the clip's duration plus 5 s"). `record()` and its
follow-up `device()` lookup run on the deadline set at `open`, so the handshake
time eats into stream setup. `play()` uses `self.deadline` for both sending
and waiting for drain. One field, two meanings; the per-operation budget should
be an argument or a property of the stream handle.

### 2.6 "Interrupt a connection from another thread"

Two mechanisms answer it:

- `Capture` clones the socket after open (`Connection::socket`) and shuts it
  down on drop.
- `AudioPlayer` uses `Connection::open_with(on_connect)` and a
  `Mutex<PlaybackStop { stopping, socket }>` so it can also interrupt the
  handshake.

Capture has the same exposure (the main thread blocks in `Capture::start` up
to `SERVER_LIMIT` on a hung server, and Ctrl+C does not interrupt it - the
first Ctrl+C only sets a flag; the second exits). Single owner: an
`Interrupt` handle minted by `pulse` before connect (wrapping the socket
clone plus a stopped flag), used by both.

### 2.7 "Server default" spelled in logs

`playback.rs` writes `sink.unwrap_or("server default")` twice; `lib.rs` logs
`microphone = ?audio_stream.device_name()` (so `None`). Same question, three
answers. Falls out of 1.1 (`Display for Target`).

---

## 3. Structure

### 3.1 `audio.rs` does four jobs

1. Device listing and selection (`list_devices`, `choose_device`) - used by
   capture, playback and the `devices` subcommand.
2. The capture thread, watchdog and chunker (`Capture`, `read_audio`,
   `capture_time`).
3. The reconnecting stream facade (`AudioStream`).
4. A crash-safe WAV writer (`WavDump`: temp file, persist, header rewrite,
   recovery after partial writes, RIFF limit).

Plus `audio::env`, a process-environment helper used by `lib.rs` (`RUST_LOG`,
`ROST_DUMP_WAV`), `enroll.rs` (`XDG_DATA_HOME`, `HOME`), `pulse.rs` and
`playback` tests. It is not audio; it lives here by accident and makes `pulse`
import from its own caller (`use crate::audio::{SharedError, env}`) - a
dependency edge pointing upward. `SharedError` likewise is a generic utility
that `pulse` borrows from `audio`.

Moves:

- `crate::env` (top level) for `env::var`.
- `WavDump` to `roest::wav` as a `Writer` (or `Dump`). The read half
  (`wav::parse`, `PCM_FULL_SCALE`, `wav_header`, `MAX_MONO_SAMPLES`) is already
  there; the f32->i16 rounding and clamping (the inverse of `parse`) is in the
  CLI. One module should own both directions of the PCM-16 mapping; today a
  change to `PCM_FULL_SCALE` semantics or rounding would only be caught by the
  CLI dump test. The bench crate would then also have a writer if it needs one.
- Device selection into its own module (see 2.2).
- What remains of `audio.rs` is capture: `AudioStream` + `Capture` + watchdog.

### 3.2 `pulse` is protocol plus policy plus OS discovery

`pulse.rs` mixes: server discovery from environment (`socket_paths`, `cookie`,
machine-id, the `SERVER` `LazyLock`), raw connect with `SO_PASSCRED`, the
request/reply engine, stream setup for record and play, device-list parsing,
and the refusal code table. Natural split:
`pulse/discover.rs` (paths, cookie), `pulse/connection.rs` (framing loop,
`request`, pending queue), `pulse/record.rs` and `pulse/play.rs` (stream
handles), with `wire.rs` as is.

`Connection` is "used for one stream at most" by comment only. `recorded()`
before `record()` fails with a misleading "wrong recording channel";
`play()` on a recording connection would be accepted. Typestate fixes it:
`Connection::record(self, ..) -> Recording` and `Connection::play(self, ..)`,
with `Recording::next(deadline) -> Result<Option<Vec<f32>>, Lost>` and
`Recording::interrupt() -> Interrupt`. `record_channel: Option<u32>` disappears
and the "drop audio before uncorking" special case in `request` becomes
structural.

`SERVER: LazyLock<Result<Server, SharedError>>` caches discovery for the
process lifetime, including the cookie bytes and failure. If `PULSE_COOKIE`
points at a file that does not exist yet at startup (server not started), the
error is cached and `reopen_until_shutdown` retries forever against a cached
failure. If no cookie file exists at startup, a zero cookie is cached even if
the server writes one later. Socket paths are cheap to recompute; discovery
should run per `open` (or cache only success).

### 3.3 `AudioStream<'a>` borrows the whole `AudioConfig`

It only needs `input_device`. The lifetime leaks into `live_test`, `detect`,
`enroll` and `lib` signatures. Own a `DevicePattern` (or `Target`) instead.

`AudioStream::drain` is implemented as `reopen`: closing and reopening the
device to discard old audio. For a Bluetooth headset that is the 5 s
`FIRST_AUDIO_TIMEOUT` path every time enrollment asks for a sample, and it
re-runs device selection (which may pick another device). A drain that empties
the channel and, only if the capture already ended (`TooSlow` because nobody
read for 8 s), reopens would keep the device. Note the 8 s channel means any
enrollment pause longer than that already ends the capture with `TooSlow`, so
drain-by-reopen is partly forced by 2.4's depth choice; worth deciding
deliberately.

### 3.4 `ydotool.rs`: state split from behaviour

`Reaper` is owned by the caller (`pipeline.rs` builds one in the worker
closure) and threaded through `type_text(text, &mut reaper)`, while all its
behaviour lives in `ydotool.rs`. It should be `struct Typist { reaper: .. }`
with `fn type_text(&mut self, ..) -> Result<(), TypeError>`, and the pipeline
should depend on a `trait Output` (it already takes `impl FnMut(&str)` in
`worker`, so the seam exists; `live_test` "shows instead of types" is a second
implementation of the same seam).

`Reaper::failed` is permanent: once spawning the reaper thread fails, every
later dictation fails with "Previous ydotool process could not be reaped
yet" - a message that says "yet" for a state that never clears. A typed
`TypeError::Stuck` with an honest message, or a retry of the reaper join,
would fix it.

Minor: the time budget is per byte while ydotool types per character, so
Norwegian text with `æøå` gets more budget than needed (safe side). The
10 ms `try_wait` poll could be a `pidfd` + `poll` with timeout, but that is a
micro-optimisation.

### 3.5 `playback.rs` mixes decoding and playing

`SoundClip`/`decode` (symphonia, mixdown, caps) is a file-format concern with
no sound-server dependency; `AudioPlayer` is a pulse concern. They share a file
and the tone fixtures in `playback/` serve only the decoder. Split
`clip.rs` (decode) from `player.rs`; the volume scaling and byte encoding in
`AudioPlayer::new` go away once `pulse` takes `&[f32]` (volume could be sent
as the stream volume instead of baked into samples, but the comment explains
why the server-remembered volume is preferred, so scaling stays, in f32).

### 3.6 Tests

- `audio/tests.rs` drives capture through `pulse::tests::FakeServer`, which is
  why `pulse` exposes `pub mod tests`. The fake server is test support, not
  pulse's own tests; move it to `pulse/fake.rs` behind `#[cfg(test)]` and keep
  `pulse/tests.rs` for pulse's tests. With the typestate API from 3.2, capture
  tests could instead use a `trait Source { fn next(..) }` fake that needs no
  socket at all, and the wire-level fake stays only for `pulse`.
- String-matched error assertions (`ydotool`, `playback::oversized_wake_sound_is_refused`,
  `audio::tests::error` returning `String`) become variant matches once 1.5
  and 1.6 land.
- `ydotool::tests::a_hanging_command_is_stopped` sleeps 2 s and writes into
  `target/`; fine, but it is the slowest unit test in scope.

---

## Proposed layout (big move, recommended)

```
roest-cli/src/
  env.rs                 process environment (was audio/env.rs)
  sound/
    mod.rs               Target, DeviceName, DevicePattern, Refusal, OpenError
    devices.rs           listing + resolution (was audio::list_devices, choose_device)
    capture.rs           AudioStream, Capture thread, Watchdog, CaptureSpec
    player.rs            AudioPlayer over pulse::Playing
    clip.rs              SoundClip decode (symphonia)
  pulse/
    discover.rs          socket paths, cookie (no process-lifetime cache of failure)
    connection.rs        framing loop, request, Interrupt
    record.rs, play.rs   typestate stream handles taking/yielding f32
    wire.rs              Command enum, Sequence, Channel, SampleSpec
    fake.rs              cfg(test) server
  output/
    ydotool.rs           Typist + TypeError
roest/src/wav/           + Writer (was audio::WavDump)
```

Order that keeps each step small: (1) move `env` and `SharedError` out of
`audio` (fixes the upward edge); (2) `WavDump` into `roest::wav`; (3) typed
`AudioError`/`OpenError` returned from `AudioStream`, delete `reopen_cause`,
fix the duplicated message; (4) `Target`/`DeviceName` and the `devices`
module; (5) pulse typestate with f32 API; (6) `Typist` + `TypeError`.

## Other flags

- `pulse::Connection::request` recomputes the pending byte total with an
  iterator sum on every queued message (O(n^2) in the worst case, bounded by
  256 messages); keep a running total.
- `Connection::receive` reads into a 16 KiB stack buffer then copies into
  `self.buffer`; `wire::take_frame` then copies the payload out again and
  `drain`s the front of the buffer. Three copies per audio packet on the audio
  thread; a `BytesMut`-style read-in-place would remove two. Small at 16 kHz.
- `read_audio` on a gap sends the leftover partial chunk (< 512 samples), so
  downstream must accept short chunks; it does today, but chunk length is not
  part of any contract.
- `Capture::recv` maps a closed channel with no stored reason to `Ended`; the
  ordering (reason set before the sender drops) is correct but relies on the
  closure's drop order, stated only in a field comment.
- `RECORD_STREAM_SUSPENDED` with `false` (resumed) is silently accepted; a
  suspend that the server reports and then un-reports before we read is not
  treated as a gap. Probably right, but it is a continuity decision made
  implicitly.
