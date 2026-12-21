# Hygiene hunt: vad-onnx (crates/rost-vad, crates/rost-onnx)

Read-only hunt. Scope is the two crates; neighbours (src/vad.rs, src/config.rs,
src/dictation.rs, src/stt.rs, rost-wake/src/file.rs, rost-live, rost-bench) were
followed where a value or rule crosses into them. Findings are not ranked.
Each ends with how the fix could be enforced.

Existing enforcement read first: `brokkr.toml` dependency rules (rost-onnx
depends on nothing, rost-vad only on rost-onnx, rost-live only on
whisper/vad/onnx), the workspace clippy deny list (casts, `unwrap_in_result`,
`float_cmp`, `clone_on_ref_ptr` ...), the "no C" comment in both manifests, and
the gremlin check. Nothing there touches panics in library APIs, duplicated
constants, or ambient clock/env use.

## 1. One value, one owner

### 1.1 The sample rate is defined three times
`rost_vad::SAMPLE_RATE` (usize 16_000), `rost_whisper::SAMPLE_RATE` (usize
16_000), and `src/audio.rs` `const SAMPLE_RATE: u32 = 16_000`. `src/vad.rs`
`synthetic_probe` spells a fourth copy as the literal `16_000.0`. rost-live
imports the rost-vad one, rost-bench `wav.rs` the rost-whisper one, so the
same 16 kHz WAV path reads two different owners. Not diverged yet.
The duplication between the two library crates is forced: rost-vad and
rost-whisper may not depend on each other (dependency rules) and both are
shipped separately. What should keep them in step is a compile-time assertion
in each consumer that sees both (`const _: () = assert!(rost_vad::SAMPLE_RATE
== rost_whisper::SAMPLE_RATE)` in rost-live and the app), and the app's
`audio.rs` copy should be deleted in favour of one of them. Enforcement: const
assert (structural, in the build); the literal in `synthetic_probe` by a text
rule grepping `16_000` / `16000` outside the defining files.

### 1.2 FRAME_MS is not derived from FRAME_SAMPLES and SAMPLE_RATE
`lib.rs` defines `SAMPLE_RATE`, `FRAME_SAMPLES = 512` and `FRAME_MS = 32` as
three independent literals. `FRAME_MS` is exactly `FRAME_SAMPLES * 1000 /
SAMPLE_RATE`; nothing checks it. Downstream, docs restate the frame length in
other units: `attempt.rs` `MAX_GAP` says "0.32 s", `cut.rs` `MIN_PAUSE` says
"96 ms", `clip.rs` `speech_ranges` doc says "each frame of 512 samples",
`lib.rs` crate doc says "32 ms". Enforcement: derive the const (or a
`const _: () = assert!`); the doc restatements cannot be enforced, so reword
them in frames.

### 1.3 The Whisper clip limit (28 s) has three owners
- `ClipOptions::default().max_ms = 28_000` in `rost-vad/src/clip.rs`, with a doc
  explaining it as "30 s, less what Whisper needs after the audio".
- `rost-live/src/boundary.rs` `PIECE_FRAMES = (28 * SAMPLE_RATE) / FRAME_SAMPLES`.
- `src/stt.rs` `LONGEST_CLIP = (FULL_CONTEXT - CONTEXT_MARGIN) *
  SAMPLES_PER_POSITION`, with a test asserting it equals `28 * SAMPLE_RATE`.
Only the app's copy is derived from the Whisper margin; the recent commit
"Keep two seconds of Whisper margin after testing shorter contexts" shows this
margin is a tuned value. Changing `CONTEXT_MARGIN` would make the app test fail
but would leave rost-vad's default and rost-live's pieces silently at 28 s.
rost-vad cannot depend on rost-whisper, which is why the clip default restates
it; rost-live can, and should take the margin from rost-whisper (which should
export a `LONGEST_CLIP`-like constant; today the margin lives in the app, a
consumer). Then `ClipOptions::default` should arguably not encode a Whisper
fact at all: the caller hands `max_ms`. Enforcement: structural (export from
rost-whisper, derive in rost-live), plus a const assert in rost-live tying
`PIECE_FRAMES * FRAME_SAMPLES` to it, as `src/dictation.rs` already does with
`const _: () = assert!(PIECE_FRAMES * FRAME_SAMPLES == LONGEST_CLIP)`.

### 1.4 The model path is spelled three ways
`src/config.rs` `default_vad_model` = `"./models/vad/silero_vad.onnx"`,
`rost-bench/src/live.rs` clap default `"models/vad/silero_vad.onnx"`,
`rost-vad/src/silero.rs` test `MODEL` =
`CARGO_MANIFEST_DIR/../../models/vad/silero_vad.onnx`. The first two are
cwd-relative (see 11.1). Enforcement: one exported default (app-side, e.g. a
`paths` module the bench also reads); the test copy is a fixture locator and
should come from an env var with that as fallback. Text rule on
`silero_vad.onnx`.

### 1.5 FNV-1a fingerprint implemented three times, with two blanking policies
- `rost-vad/src/file.rs` `fingerprint`: blanks raw FLOAT tensors whose name ends
  with one of `WEIGHTS`, across all graphs (`graph.all()`).
- `rost-wake/src/file.rs` `fixed`: blanks raw FLOAT tensors with any dim > 1,
  only in the top graph (`graph.tensors()`), and its doc says "As in rost-vad".
- `rost-bench/src/digest.rs`: plain FNV-1a over bytes.
Same constants (`0xcbf2_9ce4_8422_2325`, `0x100_0000_01b3`) in all three. The
"as in rost-vad" comment is already false in two ways (selection rule and
graph depth). Both blanking loops rely on the same pointer-arithmetic trick
(`values.as_ptr().addr() - file.as_ptr().addr()`), which is correct only if
the `Data::Raw` slice borrows from the very `file` slice passed in (see 7.1).
Both also skip weights stored as `Data::Floats` (packed `float_data`): a
retrained export that stores weights that way would get a fingerprint that
includes the weights and be refused as unknown, contradicting the doc "With
another training of the same network it stays the same". Fix: rost-onnx
exposes `Tensor::raw_range()` (byte offset into the file, recorded at parse
time) and a `fingerprint(file, |name, tensor| blank?) -> u64` helper; both
crates call it with their own predicate. Enforcement: structural (one
function); a text rule banning `cbf2_9ce4` outside rost-onnx.

### 1.6 Silero version knowledge in three places
`KNOWN` comments (5.0, 5.1 to 6.2.1, 6.3, 6.3 op15), the refusal message
("Version 6.2.1 is one, and version 4 cannot be"), `Silero::load` doc
("version 5 or 6"), `network.rs` module doc ("versions 5 and 6"), and the
golden test doc (6.2.1, 6.3 notes). The test
`other_weights_load_but_another_network_does_not` pins "6.2.1" in the message,
which keeps one pair in step. A table `KNOWN: [(u64, &str)]` with version
labels would let the message list what is accepted from data. Enforcement:
structural (message built from the table).

### 1.7 The 3-second diagnostic window, and its stats reset, are app-local
`src/vad.rs` `Duration::from_secs(3)` and the `"VAD diag (3s window)"` message
string restate the window; the wake word diag in the main loop uses its own
3 s (per AGENTS.md). Two owners of one "diag period" knob; the message text
restates the number and will lie if it changes. Enforcement: one const, put the
value in a field rather than the message.

### 1.8 Tolerance stated twice
`silero.rs` `TOLERANCE = 1e-4` and the `Silero` doc "within 0.0001". Doc
cannot be enforced; reword to point at the test.

## 2. Values nobody can find, change, or trust

### 2.1 No answer to "what are the VAD tunables"
Tunables are scattered by first use: `Threshold::default` 0.5 and the
`is_quiet` rule (0.15 below, or half) in `threshold.rs`; `MAX_GAP = 10` frames in
`attempt.rs`; `MIN_PAUSE = 3` frames in `cut.rs`; `MAX_SAMPLE = 100.0` in
`silero.rs`; the `ClipOptions` defaults in `clip.rs`; the app's defaults
(silence 3000, min speech 250, no-speech 5000) in `src/config.rs`; enrollment
overrides (600, 200) in `VadConfig::for_enrollment`; rost-live's own frame
constants (`MIN_PIECE_FRAMES`, `MAX_WORD_FRAMES`, preview `PREFER/ROLL/LIMIT`,
`8 * FRAME_SAMPLES`, `4 * FRAME_SAMPLES` inline). `MAX_GAP`, `MIN_PAUSE` and the
quiet offset have no injection point: `Attempt` is used by both `Endpointer` and
`speech_ranges`, so tuning click rejection means editing the library, and tests
that want another gap must accept 10. Units are mixed: options are in ms,
these are in frames. Fix: a `Tuning` (or fold into the options structs) with the
frame-level knobs, defaulted in one place, documented together.
Enforcement: partly structural (private consts become fields); "is there a list"
cannot be enforced.

### 2.2 Options validated at different times by different rules
`Threshold` validates at construction (good, a type). `ClipOptions` is
validated on every `speech_ranges` call (only `max_ms / 32 / 3 > 0`).
`EndpointOptions` is never validated: `Endpointer::new` is infallible, accepts
`max_ms < no_speech_timeout_ms`, `silence_ms` of 0 (silently becomes one frame
via `frames()`'s `max(1)`), and the app's `max_seconds * 1000` can overflow u32.
The app config (`VadConfig`) validates only the threshold during
deserialisation; silence/min-speech/timeout reach the library unchecked.
Rounding also differs: `frames()` rounds down with a floor of 1, but
`speech_ranges` computes `padding` as `padding_ms / FRAME_MS` with no floor (so
0 is allowed there, by design, but by a second rule). Fix: `ClipOptions::new`
and `EndpointOptions::new` returning `Result`, holding frame counts, so a
validated value is a type; config validated once at startup. Enforcement: type.

### 2.3 Ignored tests depend on an uncommitted model at a fixed path
`silero_gives_what_onnx_runtime_gave` and
`streams_do_not_affect_each_other_and_forget_bad_audio` read
`../../models/vad/silero_vad.onnx` with no override. `golden.txt` is from
6.2.1 specifically; if a different known file (6.3) sits at that path, the test
fails at 1e-4 even though the file is accepted (the doc says 6.3 differs up to
7e-4 at -60 dB). Nothing records which file the golden data needs, other than
prose. Fix: check the fingerprint at the start of the test and say which one
is needed. Enforcement: the test itself.

## 3. One channel, one implementation

### 3.1 The crates themselves log nothing (correct) but return opaque strings
Both crates have no logging, which suits libraries. But see 4.1: their
operator-facing text is assembled ad hoc in each `format!`.

### 3.2 Neighbour: `src/vad.rs`
- `synthetic_probe` puts the label and value into the message string
  (`"synthetic {label}: prob after 30 frames = {last:.4}"`) rather than fields,
  unlike `VAD diag`, which uses fields. Two styles in one file.
- `VAD diag` logs at info every 3 s forever, `min_prob`/`max_prob` reset to
  1.0/0.0 so a window with zero frames logs `min_prob=1, max_prob=0`
  (possible only if no frames, since it is checked per frame; harmless, but the
  sentinel values are not "no data").
- `load` logs "Loading ... from {path}" and "loaded" but not which known
  fingerprint/version was found. The fingerprint is the single most useful fact
  when a user swaps model files; it is only reported on refusal. Fix: return the
  matched version from `Silero::load` (or `Silero::version()`), log it.
- rost-bench `score.rs` prints with `println!` ("Missing clip"); that is the
  bench's output channel, acceptable.

## 4. Errors

### 4.1 rost-onnx `Error(pub String)` and rost-vad `Error::Model(String)` lose structure
rost-onnx errors are free-form strings with no byte offset and, for wire
errors, no hint of which message/field was being read ("a field has the wrong
type", "the file ends in the middle of a number"). rost-vad flattens them with
`map_err(|e| Error::Model(e.to_string()))` in two places, losing the type (no
`source()`). `Error::Model` and `Error::Options` are strings, so a caller
cannot distinguish "unknown fingerprint" (operator chose the wrong file) from
"damaged" (re-download) from "non-finite weights" without matching text. The
fingerprint is only in the text. Fix: `Error::UnknownNetwork { fingerprint }`,
`Error::Damaged(rost_onnx::Error)` with source, and rost-onnx errors carrying an
offset/field path. Enforcement: type.

### 4.2 `Silero::load` drops the path on model errors, and callers each re-add it
`Error::Io` carries the path; `Error::Model` does not. The app (`src/vad.rs`,
`with_context("Cannot use {model_path} ...")`) and the bench (`score.rs`,
`"cannot load {}"`) each wrap with the path. For an Io error the app's message
therefore names the path twice ("Cannot use X ...: cannot read X: ..."). Fact,
not prediction. Fix: one owner, either always in the error or never.
Enforcement: type (path in all load errors) plus no wrapping at callers, which
cannot be linted.

### 4.3 `Error::Audio` is used for two different failures
`Stream::push` returns `Error::Audio` for samples outside +-100 or NaN, and
`Network::run` returns the same variant when the network's state becomes
non-finite on in-range input. The Display text says "the audio has samples that
are not finite or far too large", which is false in the second case. The
endpointer counts both as `None` -> `End::Fault`, so an operator seeing Fault
cannot tell which. Fix: separate variant (`Error::Diverged`). Enforcement:
type.

### 4.4 Panics on caller-controlled input in public APIs
- `speech_ranges` does `assert_eq!(probabilities.len(),
  samples.div_ceil(FRAME_SAMPLES))`. It is public and already returns
  `Result`; a mismatched pair should be `Error::Options`, not a panic.
- `cut_point` does `assert!(earliest < probabilities.len())`. Public, used by
  rost-live with computed windows (`ROLL / FRAME_SAMPLES` against a slice of
  `LIMIT / FRAME_SAMPLES`); correctness rests on rost-live's constant
  arithmetic. A library shared with another program should refuse, or clamp.
- `speech_ranges` arithmetic `stretch.start - stretches[last].end` and
  `next.start - stretch.end` rely on stretches being ordered and disjoint; true
  by construction, fine, but unchecked.
Enforcement: clippy `missing_panics_doc` (pedantic) on the library crates
would at least force them to be documented; a `panic`/`assert!` text rule
outside `#[cfg(test)]` for rost-vad and rost-onnx would forbid them.

### 4.5 `Stream::push` resets on error, silently
The reset is documented and deliberate, but nothing tells the caller that
state was lost besides the Err; the app's `SileroVad::process` repeats the
doc ("On error it forgets"). Fine, noted as a duplicated doc claim.

## 5. Policy invented per call site

### 5.1 "Is this a weight of a known network" (fingerprint + shape/finiteness check)
Implemented in rost-vad `file.rs` (`read` + `weight` + finiteness) and in
rost-wake `file.rs` (`fixed` + `weights` + finiteness), with different
lookup rules: rost-vad matches by name suffix and errors on two matches;
rost-wake uses exact `graph.tensor(name)`. Error texts differ ("{name} is
missing" vs "missing tensor {name}"; "not finite" vs "non-finite weight").
This is the "value off storage is validated" policy, owned twice. Fix: one
`rost_onnx::Weights` helper (`get(name, shape) -> Result<Vec<f32>>` with
finiteness), and the fingerprint helper of 1.5. rost-onnx's crate doc says
programs use it "to check that a file holds the network they know", so it is
the natural owner. Enforcement: structural.

### 5.2 Frame-chunking of a sample buffer
`Silero::probabilities` pads the tail with zeros; `src/listener.rs`
(`as_chunks::<FRAME_SAMPLES>()` keeping a remainder), `src/enroll.rs`
(`split_first_chunk`), `rost-live/src/lib.rs` and `rost-bench/src/live.rs`
(`(pushed + FRAME_SAMPLES).min(len)`) each chunk audio into frames themselves.
Each decides what to do with the remainder. A `Stream::feed(&[f32]) ->
impl Iterator<Item = Result<f32>>` holding the partial frame would own it once.
Enforcement: structural.

### 5.3 The `is_quiet` rule is wrapped again
`rost-live/src/boundary.rs` wraps `threshold.is_quiet` as `Option<f32> ->
bool` (`None` is not quiet), and `cut.rs` `longest_pause` has the identical
closure. Same rule, two copies; belongs on `Threshold` (`is_quiet_frame`).

## 6. Ambient dependencies

- `src/vad.rs` `SileroVad` reads `Instant::now()` directly for its diag window;
  no clock injected. Minor, neighbour.
- The crates themselves are clean: no clock, randomness, env or cwd. The test
  `signal()` uses its own xorshift with fixed seed, deterministic by design.
- `Silero::load(&Path)` does the filesystem read itself; a `Silero::from_bytes`
  is missing, so a consumer that has the bytes (embedded, or the second
  program's own packaging) must write a file first. `file::read` takes bytes but
  is private. Fix: public `from_bytes`, `load` is a thin wrapper.

## 7. Shared state and locking

### 7.1 Fingerprint correctness rests on borrowing, not on structure
`fingerprint(file, graphs)` takes `file` and `graphs` separately; the offset
computation `values.as_ptr().addr() - file.as_ptr().addr()` is only right if
the graphs were parsed from that same slice. Call it with a copy and it
underflows or indexes out of bounds (panic). Today the single caller does it
right. Same in rost-wake. Fix: rost-onnx records the offset at parse time (or
`Model` keeps `file` and offers `fingerprint`). Enforcement: type.

### 7.2 `Silero` shares weights through `Arc<Network>`; `Stream` owns state
Structural and sound. No locks.

## 8. Unbounded growth

- `Silero::probabilities` / `speech` allocate one f32 per 512 samples of the
  whole clip; bounded by the clip, fine.
- rost-onnx: memory "follows from the bytes", true: packed lists grow only with
  bytes present, `MAX_DEPTH = 32` bounds recursion, `checked_mul` guards shape
  products. `fingerprint` copies the whole file (Silero ~2 MB) once at load.
  No findings.
- `Endpointer.frames` is a usize counter capped by `max_frames`, fine.

## 9. Secrets or personal data

None. The only data in errors are file paths and tensor names. The app logs
model paths at info, which may include the user's home directory; acceptable.

## 10. Not load-bearing

### 10.1 `speech_ranges`, `ClipOptions`, `Silero::speech` have no caller in the workspace
grep across `src/`, rost-live, rost-wake, rost-bench: nothing calls them. They
are presumably for the second program (crate doc: "For a whole clip,
`Silero::speech` gives the ranges"). If so, nothing in this repo exercises them
beyond unit tests, and their default (1.3) encodes a Whisper limit this repo
no longer uses for whole clips (rost-live does its own cutting). Either the
second program is the owner and should say so in the crate doc, or they are
dead here. Cannot be told from this tree; worth asking.

### 10.2 `file::read`'s `known` parameter
Production passes only `&file::KNOWN`; the parameter exists so tests can inject
fingerprints. That is a legitimate injection point (keep), but `KNOWN` is
`pub const` inside a private module, so it is not reachable from outside;
`pub` there is noise.

### 10.3 rost-onnx surface only partially used
`Model::opsets`, `Graph::inputs/outputs`, `Node::name/domain`,
`Value::Floats/Strings/String/Float`, `Data::Ints`, `Tensor::ints` are read by
the parser. rost-wake uses `Node`/`Value`/attributes; rost-vad uses only
tensors and `all()`. `opsets` and `domain` are read by nobody (grep: no use
outside the crate's tests). Since the fingerprint covers them in bytes, that is
fine, but the doc's warning ("functions of its own that change what a node
means. Who depends on that must look at the bytes") is the only guard; opset
domain checking is nobody's job. Flag, not necessarily dead.

### 10.4 `Threshold::is_quiet` used only by cut logic
Not dead, but the 0.15 rule ("Silero's own code also ends speech 0.15 below")
is a hysteresis that `Endpointer` does not use: the endpointer treats
everything below threshold as silence (documented choice). Two definitions of
silence in one crate: one for cutting, one for ending. Documented, deliberate;
listed so it is a known pair.

## 11. Host assumptions and writes

### 11.1 Model paths are relative to the working directory
`src/config.rs` default `./models/vad/silero_vad.onnx` (and
`./models/wake_word`), bench default `models/vad/silero_vad.onnx`. Run from any
other directory (a systemd unit, `brokkr install`ed binary) and loading fails
with a refusal: "Cannot use ./models/vad/silero_vad.onnx for VAD; README.md has
the download command" - which points the user to re-download a file they
have. Fix: resolve relative to the config file's directory or an XDG data dir,
once at startup, and log the absolute path. Enforcement: a startup check
(canonicalise and report) and a text rule against `"./models` literals.

### 11.2 Tests reach into a sibling of the crate
`CARGO_MANIFEST_DIR/../../models/...` assumes the crate lives two levels under
the workspace root with models beside it. The crates are "shared with a second
program"; in that program's checkout the path is wrong and the ignored tests
fail with "the model" panic. Fix: `ROST_VAD_MODEL` env var, skip with message
when unset. Enforcement: test.

### 11.3 CPU and numeric assumptions
`network.rs` says "plain loops without instructions for particular CPUs", and
`dot` uses 8 running sums that the compiler may vectorise. The golden test
tolerance absorbs summation-order differences, so a non-AVX2 host gives
slightly different probabilities, by design. Probabilities exactly at the
threshold can flip between hosts; harmless. No core-count or topology
assumptions; single thread by design.

### 11.4 Writes
Neither crate writes anything. No findings.

## Lateral findings

- `Endpointer` uses `silence_limit` for both "silence after speech" and
  "consecutive failed frames" (`unknown >= silence_limit` -> Fault). A user who
  raises `silence_duration_ms` to 10 s also makes the detector tolerate 10 s of
  failures. Two meanings, one knob.
- `Endpointer::push` doc: after an end, "what it returns for later frames means
  nothing". A type that is consumed by the end (returning `Result<Self, End>` or
  a `Finished` state) would make the misuse unrepresentable.
- `speech_ranges` builds `scored: Vec<Option<f32>>` by copying all
  probabilities just to call `cut_point`, which wants `Option`. Fine for size,
  but it is the impedance of 5.3.
- rost-onnx `Tensor::read`: a FLOAT tensor with no data at all gets
  `Data::Floats(vec![])`, so it is reported later as "has 0 elements, which does
  not fit its shape", rather than "has no data". Message is misleading for an
  external-data tensor whose `data_location` field (14) is absent but whose
  `external_data` (13) is present - that case is caught; a truly empty one is
  not distinguished.
- rost-onnx `wire::varint`: at shift 63 a byte of exactly 1 with the
  continuation bit clear is accepted, and a byte `0x81` (continuation set,
  value 1) passes the `byte > 1` check? No: `0x81 > 1`, so it breaks to "too
  long". Correct; noted because the test covers only `0x02`.
- `fingerprint` hashes `WEIGHTS` matches with `ends_with`, so a tensor named
  e.g. `foo_stft.forward_basis_buffer` is also blanked. Harmless (fingerprint
  still covers names).
