# Hunt: vad, segmentation, onnx

Scope: `crates/roest/src/vad/`, `crates/roest/src/segmentation.rs`, `crates/roest/src/onnx/`,
`crates/roest/src/lib.rs`, `crates/roest/src/error.rs`, and how `listen`, `live`, `roest-cli` and
`rost-bench` consume them. Read from code only.

Short version: the Silero network and the ONNX reader are in good shape. The weak part is the
layer above the network. Frame, sample, millisecond and second counts all travel as bare
integers, and each site converts between them by its own rule. A speech score is a bare
`f32` or `Option<f32>`, and several modules each decide for themselves what a run of scores
means: quiet, audible, finished or worth keeping. `End` is a good typed answer, but the listener
turns it into prose straight away. `segmentation.rs` is a VAD-feature module that knows Whisper's
window. Through a wide `pub(crate)` surface it lets `live` re-decide questions that the
segmentation should own.

---

## 1. Axes that should be types

### 1.1 Frames, samples, milliseconds: one `usize` for all of them (high)

The same integer type carries at least four units:

- frames: `Cut::at`, `Spoken::frames`, `Boundary::frames()`, `last_word_start()`, `PIECE_FRAMES`,
  `MIN_PIECE_FRAMES`, `MAX_WORD_FRAMES`, `MIN_WORD_GAP`, `attempt::MAX_GAP`, `cut::MIN_PAUSE`,
  `endpoint::FAULT_LIMIT`
- samples: `Sealed::range`, `speech_ranges` output, `live::Event::*::range`/`at`,
  `Snapshot::*_range`, `received`, `Boundary::open()`, `preview::{PREFER, ROLL, LIMIT}`
- `u64` samples: `Listener::position`, the observer's `at`
- `u32` milliseconds: every field of `EndpointOptions` and `ClipOptions`
- `f32` seconds: `roest_cli::seconds`

At the borders the conversion is written out by hand each time: `* FRAME_SAMPLES` or
`/ FRAME_SAMPLES` in `segmentation.rs`, `live/text.rs`, `live/preview.rs`, `clip.rs`,
`rost-bench/live.rs` and `roest-cli/lib.rs`, plus `N * SAMPLE_RATE / FRAME_SAMPLES` for
durations. `preview.rs` mixes the two in a single expression:
`frames[(start - open) / FRAME_SAMPLES..(through - open) / FRAME_SAMPLES]` takes sample offsets
in and indexes frames. One missing `/ FRAME_SAMPLES` would still compile.

Proposal: add `Frames(usize)` and `Samples(usize)` in `vad`, with `Frames::to_samples()` and
`Samples::whole_frames()` / `Samples::frames_ceil()`. Store durations as one `Duration`-like type
that is converted to `Frames` only through the rounding rules in 2.1. Return `Range<Samples>`
from `speech_ranges` and `Sealed`. `Cut::at: Frames`. This is the biggest single gain in scope.
The change touches every `live` test, which also index by hand.

### 1.2 Speech score: bare `f32` / `Option<f32>` (high)

- `Stream::push -> Result<f32>`. The network guarantees a finite value in 0..=1, and the type
  forgets that.
- `cut_point(&[Option<f32>])` and `speech_ranges(&[f32])` accept any float. NaN gives "neither
  speech nor quiet". A negative value sorts lowest in `least_speechlike`. Nothing stops a
  caller from passing raw audio samples or wake-word confidences. They are `f32` too, and the
  `Probe*` commands sit right next to them.
- `cut_scored<P: Into<Option<f32>>>` is generic only to bridge the clip (`f32`) and live
  (`Option<f32>`) ways of writing one fact.
- `Threshold::is_known_quiet(Option<f32>)` and `Boundary::is_speech(Option<f32>)` each re-encode
  "a failed frame is unknown".

Proposal: `pub struct Probability(f32)` (minted by `Stream` and by test helpers), and
`pub enum Score { Heard(Probability), Failed }` (or `Option<Probability>` under its own name).
`Threshold` would then classify a `Score` into `enum Verdict { Speech, Unsure, Quiet, Unknown }`
once. See 2.2. `roest-cli/src/config.rs` already has its own `Probability(f32)` newtype for wake
thresholds, so the crate should own one and both domains can use it.

### 1.3 Why a dictation ended: `End` becomes `&'static str` (high)

`vad::End` is typed. `listen::listener::record` maps it to the strings `"silence"`,
`"it reached the maximum length"`, `"the VAD keeps failing"` and `"no speech"`, and adds
`"submit word"` and `"cancel word"`. `audio_lost` takes the reason from its caller as a string
too. Downstream:

- `roest-cli/pipeline.rs`, `lib.rs` (`probe-dictation`) and `live_test.rs` only print it.
- `live::listener::{ListenerEvent, Finished}` copy the `&'static str` through.
- The tests in `roest-cli/pipeline.rs` and `live/listener/tests.rs` assert on the literal strings
  `"cancel word"`, `"submit word"` and `"lost"`.

So a machine caller cannot branch on the reason. Anyone who wants to (for example a bell for
silence but not for the limit, or metrics in `rost-bench`) would have to match prose. Proposal:
`enum Ending { Silence, Limit, Submit { word_removed: bool }, AudioLost(LossCause), VadFault }`
and `enum Abandon { Cancel, NoSpeech, VadFault, AudioLost(..) }`, with `Display` for the log.
`Observation::SubmitWithoutPause` then becomes redundant with `Submit { word_removed: false }`.

### 1.4 `vad::Error`: one enum for three different moments (medium)

`Error` mixes load failures (`Io`, `UnknownNetwork`, `Damaged`, `NonFiniteWeight`, `Model`),
option failures (`Options`) and per-frame failures (`Audio`, `Diverged`). `Stream::push` can only
return `Audio` or `Diverged`, but its signature says any of the eight. `Threshold::new` returns
the whole `Error` and not `OptionError`. `rost-bench/{live,score}.rs` match `Error::Io { .. }` to
decide whether a missing VAD is fatal, which works only because the caller knows which variants
are possible.

Proposal: `LoadError`, `OptionError` (already exists, make it the return type of
`Threshold::new` and `speech_ranges`) and `FrameError { Audio, Diverged }`. Then
`Stream::push -> Result<Probability, FrameError>`, and `listen::Observation::VadFailed` /
`live::Event::DetectorFailed` carry a `FrameError`. Three smaller defects in the same area:

- `Error::Model(String)` is prose for four distinct facts: no 16 kHz graph, weight missing,
  weight duplicated, fails the silence self-test. Make them variants.
- `Silero::from_bytes` maps whatever the self-test returns to
  `Model("it cannot even tell silence")`. That throws away whether it diverged.
- `onnx::Tensor::finite_floats` reports a **shape mismatch** as `ErrorKind::Invalid`, and
  `vad/file.rs` turns that into `Error::Damaged`. A well-formed file of a different shape is
  not damaged. Unreachable today, because the fingerprint covers the shapes, but the
  classification is wrong.

### 1.5 The crate's other error throws away onnx's types (medium)

`crate::error::Error` (wake, wav) is a message plus a source. `From<onnx::Error>` turns the
error into a string and sets `source: None`. That loses `kind`, `offset` and `field_path`, which
`onnx::Error` keeps on purpose. Wake therefore cannot tell `NonFinite` from `Invalid`, while
`vad` can. Two error philosophies over one reader, in one crate. Either give `wake` a typed
`LoadError` like vad's (preferred, and shared, see 3.4), or at least keep the onnx error as
`source`.

### 1.6 Known-network tables (low)

`KNOWN: [(u64, &str); 4]` and `wake::file::fixed(file, expected: u64, name: &str)` use a bare
`u64` plus a label. `Error::UnknownNetwork { supported: String }` is a pre-joined list. A
`struct KnownNetwork { fingerprint: Fingerprint, label: &'static str }` and
`supported: &'static [KnownNetwork]` keep the list structured for a caller. It would also stop
`roest::fnv1a` from being public only so that `roest-cli/vad.rs` can log a second, different
fingerprint of the same file (`file_fingerprint` next to `network_fingerprint`).

### 1.7 `Recording::new(threshold, Option<&EndpointOptions>)` (low)

`EndpointOptions` already has a `threshold`. The listener passes
`Recording::new(self.endpoint.threshold, Some(&self.endpoint))`, and nothing stops a caller from
passing two different thresholds. One for cutting and another for endpointing is not a
meaningful configuration. Use `Recording::endpointed(EndpointOptions)` and
`Recording::open_ended(Threshold)`.

---

## 2. Decisions made in more than one place

### 2.1 How a duration becomes frames

Question: how many frames is N ms or N s, and with what rounding?

- `vad::frames(ms)`: floor, at least 1 (endpoint and clip options)
- `vad::whole_frames(ms)`: floor, 0 allowed (clip padding)
- `segmentation.rs`: `28 * SAMPLE_RATE / FRAME_SAMPLES`, `10 * ...`, `2 * ...` (floor in samples)
- `live/text.rs`: `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES`
- `live/preview.rs`: `ROLL / FRAME_SAMPLES`, `LIMIT / FRAME_SAMPLES`, `8 * FRAME_SAMPLES`,
  `4 * FRAME_SAMPLES`
- `roest-cli/pipeline.rs`: `MAX_SECONDS * SAMPLE_RATE / FRAME_SAMPLES`
- frame counts written directly as integers with the duration only in a comment: `MAX_GAP = 10`,
  `MIN_WORD_GAP = 10`, `MIN_PAUSE = 3` (about 320 ms and 96 ms)

They agree today because 512 divides 16 000 times 1000 cleanly in milliseconds. Durations in
seconds are not multiples of a frame (28 s is 875 frames exactly, but 2 s is 62.5), so each
site's floor is its own decision. `MAX_GAP` and `MIN_WORD_GAP` are both 10, and the `attempt.rs`
comment says "use the same gap for clip grouping and live speech qualification". That only
covers two of the three uses. `MIN_WORD_GAP` is an independent 10, and nothing ties it to the
others. Owner: one `Duration -> Frames` conversion in `vad` (see 1.1), and every constant
written as a duration.

### 2.2 What a frame's score means: speech, quiet, silence

Question: is this frame speech, silence, or unclear?

- `Threshold::is_speech` / `is_quiet` (with hysteresis) / `is_known_quiet`
- `Endpointer::push`: anything below the threshold counts as silence (`quiet += 1`), on purpose.
  Unknown is counted separately.
- `cut::longest_pause`: `is_known_quiet`
- `clip::attempts`: `is_speech` only
- `Boundary::is_quiet` / `is_speech`: wrap the threshold, adding `Option` handling a second time
- `live/text.rs` and `live/preview.rs`: `!boundary.is_quiet(p)` and `boundary.is_speech(p)`

"Silence" therefore means "below the threshold" in `End::Silence` and "clearly quiet" in cuts
and in `Sealed::quiet`. Both are deliberate, but they share one word and nothing in the types
separates them. A frame of 0.4 counts toward ending the recording, yet it is not quiet enough to
cut in and keeps a piece "audible". Owner: `Threshold::verdict(Score) -> Verdict` with four
cases, and each consumer matches on the case it means.

### 2.3 Is this span of frames audible (worth transcribing)?

- `Boundary::cut`: `quiet_before == cut.at` (all quiet before the cut)
- `Boundary::finish`: `probabilities.iter().all(is_quiet)`
- `live/text.rs::prepare`: `frames[..at].iter().any(|p| !is_quiet(p))` and
  `frames[cut.at..].iter().any(...)`
- `live/preview.rs`: `.all(|p| boundary.is_quiet(p))` and `.any(|p| boundary.is_speech(p))`.
  The second uses a different criterion, speech and not merely not-quiet.

Four sites, two criteria, all reached through `Boundary`'s accessors. The listener discards a
piece only when every frame is known quiet. Preview shows text only for a span with speech in
it. Those can disagree on a span of 0.4s, which is kept for the final and never previewed. That
may be fine, but it is undocumented and unowned. Owner: `Boundary` (or a `Frames` view)
exposing `audible(range) -> bool` and `has_speech(range) -> bool`, with live calling those.

### 2.4 Finished or abandoned: which ends keep the audio

- `listen::listener::record`: `Silence`/`Limit` keep. `Fault` keeps if `has_speech()`, otherwise
  abandons. `NoSpeech` abandons.
- `listen::listener::lose`: keep if `has_speech()`
- `roest-cli/enroll.rs::record`: `Some(End::Silence | End::Limit) if endpointer.qualified()`
  keeps, everything else is `None`

They **already disagree**. A `Fault` after qualified speech keeps the dictation but discards
the enrollment sample. Enrollment also aborts the whole enrollment on the first VAD frame error
(`speech_probability(frame)?` inside `endpointer.push(Some(...))`). The listener treats the same
error as an unknown frame that `Endpointer` was designed to tolerate (`FAULT_LIMIT`). One NaN or
clipped frame (above `MAX_SAMPLE`) from the mic kills enrollment, where in dictation it is a
non-event. Owner: `Endpointer` should return a decided outcome,
`enum Outcome { Keep(EndKind), Discard(EndKind) }`, so that callers stop combining `End` with
`qualified()` themselves. Enrollment should feed `None` on a frame error, like the listener.

### 2.5 Pushing a frame into a `Stream` and handling failure

The same five lines appear three times: `listen::listener::frame` (Err gives `None` plus
`Observation::VadFailed`), `live::Live::frame` (Err gives `None` plus `Event::DetectorFailed`)
and `roest-cli/vad.rs::SileroVad::process` (passes the `Result` on, and the diag records only
`Ok`). Enrollment is a fourth that differs (2.4). Owner: `Stream::score(frame) -> Score`, with the
error reported via a callback or returned alongside, so that "a failure is an unknown frame"
lives with the stream.

### 2.6 When a full piece is sealed

`segmentation.rs` says outright that the listener cuts on the frame that filled the piece, and
standalone `Live` cuts when the next frame arrives (`judged` calls `boundary.cut()` before
`push_frame`). `Boundary::push_frame` asserts that the caller cut first. Two policies for one
question, chosen by call order and enforced by a panic. This is why
`Live::push`'s doc says "ending at exactly `PIECE_FRAMES` still gives one piece". Owner:
`Boundary`, with an explicit `SealPolicy` or, better, one policy. The only reason for the second
policy is to let a recording that ends on the piece boundary stay one piece. `finish` could
handle that case.

### 2.7 Four sample-rate constants held together by `const` asserts

`vad::SAMPLE_RATE: usize`, `wake::SAMPLE_RATE: usize`, `wav::SAMPLE_RATE: u32` and
`roest_whisper::SAMPLE_RATE: usize`, all 16 000. They agree because of pairwise `const _:
assert!` in `roest-cli/lib.rs` (vad=whisper, vad=wav), `live/mod.rs` (vad=whisper) and
`rost-bench/live.rs` (vad=whisper). Nothing asserts `wake` against the rest. Within `roest` the
crate could own one `SAMPLE_RATE`, re-exported by each module. Across crates, `roest` already
depends on `roest-whisper` for `live` and could use whisper's value, or the pairwise assert could
live once in `roest`. The same pattern holds `PIECE_FRAMES * FRAME_SAMPLES ==
policy::LONGEST_CLIP` together. Derive `PIECE_FRAMES` from `LONGEST_CLIP` (floor division)
instead of writing 28 twice. `roest-cli/audio.rs::CHUNK_SAMPLES = 512` matches `FRAME_SAMPLES`,
and it is unclear whether that is on purpose. If it is, say so in the code.

### 2.8 Weight names: `file::WEIGHTS` vs `Network::load`

`vad/file.rs` lists the 15 weight-name suffixes so that the fingerprint can blank them.
`Network::load` asks for the same names, partly built with `format!("encoder.{i}...")`. The test
`other_weights_load_but_another_network_does_not` asserts that the two lists are equal. This is
the "two copies held in step by a test" pattern. Owner: `network.rs` declares
`const WEIGHTS: [(&str, Shape); 15]` (the convolution shapes are already constant), `load`
iterates it, and `file.rs` reads it.

### 2.9 Trusting a model file: vad vs wake

Both answer "is this the network I implement?" with an onnx fingerprint, under different blanking
rules: vad blanks raw FLOAT payloads by name suffix in nested graphs, and wake blanks raw FLOAT
payloads with any dimension above 1 at the top level. They look weights up differently too
(suffix match with a uniqueness check, against `graph.tensor(exact)`), and they report differently
(typed vs prose). The difference in rule is legitimate. The mechanism should be one
`onnx::Recognize { nested, blank, known }` returning a typed `Unknown { found, supported }`, so
that the two loaders do not drift in how they fail.

---

## 3. Structure

### 3.1 `segmentation.rs` is in the wrong place, and its API is mostly `pub(crate)` accessors

- It sits at the crate root behind the `vad` feature, with
  `allow(dead_code)` unless both `live` and `listen` are on. It knows Whisper's 30 s window
  (`PIECE_FRAMES`) and submit-word rules (`MIN_WORD_GAP`, `MAX_WORD_FRAMES`, `remove_last_word`).
  Neither belongs to "find speech in audio". The VAD module doc says it "knows nothing about ...
  speech to text", and segmentation does.
- `Boundary` exposes `audio()`, `open()`, `ended()`, `probabilities()`, `threshold()`,
  `is_quiet()`, `is_speech()`, `proposed_cut()`, `last_word_start()` and `cut()` as `pub(crate)`.
  `live/text.rs` and `live/preview.rs` use them to re-derive the cut stability rule (2.3,
  `prepare`), the audibility rules and their own cut windows (`preview.rs` calls `cut_point` on
  `boundary.probabilities()` with `boundary.threshold()`). The state is in `Boundary` and the
  behaviour on it is spread over three files.
- `Boundary` has two modes picked by `RecordingHook::RETAIN`: `take_piece` drains the audio and
  `cut` keeps it, so that ranges stay absolute. `Sealed.range` therefore means different things
  depending on which was called. A `Boundary` whose ranges are always absolute (a `u64`/`Samples`
  offset from the recording start, with `released: Samples` for the drained prefix) would have
  one meaning.

Proposal: a `roest::recording` module (its own feature, needed by both `listen` and `live`) that
owns `Boundary`, `Recording`, the piece constants derived from `live::policy::LONGEST_CLIP` (or
the reverse), the submit-word rule, and every "is this span audible / is this cut stable" query
that `live` asks today. `live/text.rs` should ask `boundary.candidate_end()` and not recompute it.
`vad` then really knows nothing about pieces.

### 3.2 `vad` has two layers sharing a namespace

`network.rs`, `file.rs` and `silero.rs` are the detector. `threshold.rs`, `attempt.rs`, `cut.rs`,
`endpoint.rs` and `clip.rs` are the policy on scores. The policy half does not need the network
at all and is pure functions of `&[Score]`. Splitting them (`vad::silero` and `vad::decide`, or a
`policy` submodule) makes it obvious that the decisions in section 2 belong in `decide`, and it
lets `cut_point`, `Endpointer` and `speech_ranges` be tested and benched without a model. Most of
them already are, so the split is about ownership, not testability.

### 3.3 `Endpointer` and `Attempt` own half of "qualified speech"

`Attempt` (with `MAX_GAP`) is used by `Endpointer` (live) and `clip::attempts` (whole clip), but
the qualifying rule ("`speech >= min_speech`") is applied separately in each:
`self.qualified |= self.attempt.speech() >= self.min_speech` in one, and
`attempt.speech >= min_speech` twice in `clip::stretches`. Move `min_speech` into `Attempt`
(`Attempt::new(min_speech)`, `qualifies()`).

### 3.4 Errors: one per module, three styles

`vad::Error` (typed enum), `crate::error::Error` (prose with an optional source) for wake and wav,
`onnx::Error` (prose plus kind, offset and path) and `roest_whisper::Error` for live. In
`lib.rs`, `error.rs` is compiled only for `wake` or `wav`. Since both model loaders go through
onnx, a shared typed `ModelError` (io, damaged, unknown network, non-finite weight, shape, missing
or duplicate weight) would serve both. `crate::error` would then shrink to wav plus wake runtime.

### 3.5 `onnx::Tensor::finite_floats` is policy in a reader

The onnx module doc says it "reads what is in an ONNX file ... nothing is interpreted". Even so,
`finite_floats(name, shape)` checks shape and finiteness, and `ErrorKind::NonFinite` exists only
for it. It is a loader policy shared by vad and wake, and it belongs with the shared loader (3.4,
2.9), leaving onnx purely structural.

### 3.6 `roest-cli/vad.rs` bypasses `Silero::load`

`roest-cli` reads the bytes itself so that it can log `fnv1a(bytes)`, then calls `from_bytes`.
That makes `roest::fnv1a` public API purely for a log line, and gives two "fingerprints" in the
log for the same model. If the file hash matters, `Silero` should expose it, or
`network_fingerprint` should be enough.

---

## 4. Lateral findings

- **Bug (behavioural divergence):** enrollment aborts on any single VAD frame error, and dictation
  tolerates up to `FAULT_LIMIT`. See 2.4. `roest-cli/src/enroll.rs::record`.
- **Bug-shaped:** `Endpointer::push` documents that "what it returns for later frames means
  nothing" after an end, but `Recording::push` keeps calling it if a caller ignores an end. The
  listener does not, but nothing enforces it. A `Recording` that latches the end (or consumes
  itself) would make it impossible.
- `speech_ranges` refuses `max_ms` below 3 frames with `RangeTooShort`, but the
  `ClipOptions` doc says the cut "requires a maximum of at least three frames". The check is
  `longest / 3 == 0`, so 96 ms passes and the parts come out one frame long. That is correct but
  wasteful for any recognizer, so the error could reasonably demand more.
- `cut_point` is public with `earliest: usize` in frames, while `speech_ranges` takes ms. One
  public module, two unit conventions in its API.
- `Silero::probabilities` pads the last partial frame with zeros. `live` and `listen` instead hand
  the partial tail to `finish` unscored. Both are deliberate. There are still two answers to "is
  the last partial frame judged", and the clip path can turn a ragged ending into an extra
  "quiet" frame that gives padding.
- `Network::run` allocates three `Vec`s per frame (`magnitudes`, each convolution, `gates`). With
  const shapes these could be fixed arrays or scratch buffers in `State`, for zero allocation in
  the audio path. AGENTS.md asks for that in audio paths. This is an optimization, not a design
  issue.
- `Threshold` is `PartialEq` over `f32` without `Eq`. That is fine, but a `Threshold` built
  through serde in `roest-cli/config.rs` and one from `Threshold::default()` compare by float.
  Harmless.
- The `wake` sample rate is never asserted against the others (2.7).
