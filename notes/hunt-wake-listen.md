# Hunt: wake-listen

Scope: `crates/roest/src/wake/`, `crates/roest/src/listen/`, followed into
`crates/roest/src/segmentation.rs`, `crates/roest/src/live/listener.rs` and the
program side (`roest-cli/src/listener.rs`, `wakeword.rs`, `embedding.rs`,
`detect.rs`, `enroll.rs`, `lib.rs` probes) where a decision crosses over.

Headline: the networks in `wake` are in good shape. The trouble is in the
seams around them. The openWakeWord streaming front end is split across `wake`
and `listen`. The three roles are spelled out by hand in about eight places. The
way a dictation ends travels as English prose. The listener carries a second
mode, used only by `live`, through every path it has.

---

## 1. Axes that should be types

### 1.1 How a dictation ends is a `&'static str`

`listen::Event::Finished { reason: &'static str, .. }` and
`Event::Abandoned { reason }` carry `"silence"`, `"submit word"`,
`"it reached the maximum length"`, `"the VAD keeps failing"`, `"no speech"`,
`"cancel word"`. `Listener::audio_lost(reason: &'static str)` lets the caller
add its own (`"the file ended"`, `"the audio was interrupted"`,
`"the audio stopped"`, `"lost"`). `live::ListenerEvent` copies the same field.
Callers already branch on the prose. `roest-cli/src/pipeline.rs` tests build
`Event::Abandoned { reason: "cancel word" }`, and `live/listener/tests.rs`
asserts `reason: "submit word"`. A typo in `record()` would still compile and
would only surface as a test failure.

Proposed: one `enum End` (or `Ending`) in `listen`, split into kept and
dropped:

```rust
enum Kept { Silence, Limit, SubmitWord { removed: bool }, VadFault, AudioLost(Lost) }
enum Dropped { CancelWord, NoSpeech, VadFault, AudioLost(Lost) }
enum Lost { Interrupted, SourceEnded }
```

with `Display` for the log. That also folds in a second copy of one fact.
Whether the submit word was removed reaches the hook as
`RecordingHook::finished(.., word_removed: bool)` and reaches the observer as
`Observation::SubmitWithoutPause`. Those are two channels for one answer,
decided once in `record()` but carried twice. `SubmitWord { removed }` on the
event would give it a single channel.

`vad::End` already exists and overlaps (`Silence`, `Limit`, `Fault`,
`NoSpeech`). Right now `record()` turns it into strings by hand. The listener's
ending should wrap or extend `vad::End`, not translate it into prose.

### 1.2 Roles are an enum in one place and three named fields everywhere else

`listen::Role { Wake, Submit, Cancel }` exists, yet every collection keyed by
role is written out by hand:

- `Heard { wake, submit, cancel: bool }` (`listen/words.rs`)
- `WakeWords { wake: Detector, submit: Option<Detector>, cancel: Option<Detector> }`,
  and `WakeWords::word(role)` matches by hand back into those fields
- `WakeWords::hear` builds `Heard` with three hand-written `hear(Role::X, ..)` calls
- `WakeWords::new(extractor, wake, submit: Option<Word>, cancel: Option<Word>)`, a
  positional list of three values of the same type that can be swapped
- `roest-cli/src/wakeword.rs`: `const ROLES: [Role; 3]`, `words: [Option<WordDiag>; 3]`
  "in the order of `ROLES`", a linear `position` lookup, then
  `WakeFaults { front_end, wake, submit, cancel }` destructured from `[u32; 3]`
- `wakeword::load(wake, submit: Option<..>, cancel: Option<..>)` and
  `listener::new(.., wake, submit, cancel)`, both positional
- `run_probe_wakeword` in `roest-cli/src/lib.rs` keys its stats by
  `("wake" | "submit" | "cancel")` strings and finds them with
  `*name == role.as_str()`. That is a loosely keyed map that goes back to strings.

Proposed: a `Roles<T>` (an array indexed by `Role`, with `Roles::get(Role)`,
`iter()`, `map()`) owned by `listen`. `Heard = Roles<bool>`,
`WakeWords { detectors: Roles<Option<Detector>> }` (wake required, made true by
the constructor), `WakeFaults = Roles<u32>` plus front end, and the probe stats
become `Roles<Option<Stats>>`. With that in place, adding a role, or making wake
optional for a probe, has one place to change. The order "cancel wins over
submit" stays explicit in `record()`, which is the right single owner of the
precedence.

### 1.3 Thresholds and probabilities are bare `f32`, checked in three places

- `Word::new` checks that `threshold` is in `0.0..=1.0` (prose error).
- `classifier/read.rs` checks the verifier cutoff in `0.0..=1.0` (prose error).
- `roest-cli/src/config.rs` has a `Probability` newtype, and `wakeword.rs` says
  "The threshold is a Probability, so always in range" before calling
  `Word::new`, which then checks again and can fail.
- `vad::Threshold` is a separate type for the VAD's threshold.
- `Score { confidence: f32, rose }`, `Classifier::score -> f32`.

So "a probability in [0, 1]" is checked in three places and given a type only
in the program. Proposed: `roest` owns a `Probability` (or `wake::Threshold`)
type. `Word::new` takes it and becomes infallible, `Classifier` stores its
verifier cutoff as one, and the CLI config deserializes straight into the
library type. `RisingEdge::update(score, threshold)` then cannot get its two
`f32`s swapped.

### 1.4 Where a word's threshold comes from is decided in the program

`wakeword.rs::ClassifierManifest::threshold` decides:
`probability_cutoff` from the sidecar `.json` wins over the config, and the
default is `0.5`. That is openWakeWord file semantics: the sidecar belongs to
the classifier file, like the verifier cutoff that `read.rs` gets from inside
the ONNX. A second program using `roest::listen` would have to re-implement
both the precedence and the 0.5. Proposed: `roest::wake` (or `listen::Word`)
owns a `ThresholdSource { Manifest, Configured, Default }` resolution, and the
CLI only logs the override warning from a typed result.

### 1.5 Sample positions, sample counts and embedding offsets are bare integers

- `Listener.position: u64`, the observer's `at: u64`, `WakeWords.fed: u64`,
  `Observation::Fed { samples: usize }`, `process_timed -> Vec<(usize, Embedding)>`
  where the `usize` means "samples of `audio` after the last one this covers",
  and `hear` turns it into `at - after as u64`.
- `Event::Started { dictation_id: u64 }` and `Observation::RecordingStarted { dictation_id: u64 }`.

The `(usize, Embedding)` tuple counts backwards from the end of the chunk. The
`u64` counts forwards from the start of the stream. Both are "samples", and the
conversion is a single subtraction that nothing checks. Proposed:
`SamplePos(u64)` for positions in the stream (a point) and a sample count for
lengths, with `SamplePos - count`. `DictationId(NonZeroU64)` minted only by the
listener.

### 1.6 Two clocks in `WakeWords`

`WakeWords::process` keeps its own `fed` counter. `WakeWords::hear` (used by
`Listener`) takes the listener's `at` and ignores `fed`. A caller that mixes the
two gets positions that do not agree, and `fed` is silently stale inside a
listener. Either `WakeWords` owns the clock and the listener reads it, or the
clock is always passed in. The current split is two owners of one counter.

### 1.7 Classifier windows are flat `&[f32]`

`Classifier::score(&[f32])` checks `input.len() == window * DIM` at run time,
and `Detector` keeps a flat `Vec<f32>` that it drains. `&[Embedding]` (with
`as_flattened` inside) makes a window of the wrong width impossible to pass. Only
the count is left to check.

### 1.8 Enrollment embeddings are `Vec<Vec<Vec<f32>>>`

`enroll.rs` stores `samples: Vec<Vec<Vec<f32>>>` "for serde compatibility" and
re-checks every width at load, then `to_arrays` copies again. A
`serde_with`-style `[f32; 96]` or a custom (de)serializer on `Embedding` would
make the wrong width impossible to load and remove the converter.

### 1.9 `ModelIdentity` is mirrored for serde

`roest::listen::ModelIdentity { mel, encoder }` and
`roest_cli::enroll::ModelIdentity { mel, encoder }` are the same struct with a
`From`. They agree only because someone keeps the fields in step. An optional
`serde` feature on `roest` (derive on the one type) removes the copy.

### 1.10 Load failures are prose

`wake::file::fixed` reports an unsupported mel or embedding export as a
formatted string with both fingerprints. `Classifier::read` reports structural
mismatches the same way. Nothing above can tell "wrong file version" from
"corrupt file" from "not ONNX". This matters less than the end reason (no caller
branches today), but an `UnsupportedExport { found, expected }` variant would
let the CLI give the fix ("use the v0.5.1 file") itself, and let tests assert on
the kind.

---

## 2. Decisions made in more than one place

### 2.1 The sample rate: four constants, one partial check

`wake::SAMPLE_RATE`, `vad::SAMPLE_RATE`, `roest_whisper::SAMPLE_RATE` and
`wav::SAMPLE_RATE` (as `u32`) each say 16 000. `roest-cli/src/lib.rs` has
`const _` checks that vad == whisper == wav, **but not wake**. Inside `roest`,
`Listener` feeds the same frames to `WakeWords` and to the VAD `Stream`, and
nothing in the crate checks that the two agree. `listen` is where the two
requirements meet, so it should own the rate (or assert
`wake::SAMPLE_RATE == vad::SAMPLE_RATE` at compile time). Better still, a single
`roest::SAMPLE_RATE` that `wake` and `vad` re-export, checked once against
`roest_whisper`.

### 2.2 "A frame is too short for a word to score twice"

The `Listener` doc relies on it: words are heard in order, and `Heard` has one
bool per role because a VAD frame (`vad::FRAME_SAMPLES = 512`) yields at most
one embedding (`wake::HOP = 1280`). That is a cross-module invariant between
two constants, stated in prose. If `FRAME_SAMPLES` ever exceeded `HOP`, `Heard`
would merge two rises and "cancel wins over submit" would reorder words that
were spoken in order. Put `const _: () = assert!(FRAME_SAMPLES <= HOP);` in
`listen/listener.rs`.

### 2.3 Hop framing and the encoder's skip: one stream, two owners

How 16 kHz audio becomes embeddings is decided in two files:

- `listen/embedding.rs`: `HISTORY = SAMPLES - HOP`, `consume_hops`, the PCM-16
  scale and rounding, the buffered `audio`, and the hop-end arithmetic.
- `wake/embedding.rs`: `INITIAL_MEL_FRAMES_TO_SKIP`, `first_hop`, the mel
  normalization, and the encoder's row history.
- `wake/mel.rs` documents a precondition ("already rounded to the PCM16 range")
  that only `listen` enforces.

`EmbeddingExtractor::reset` has to clear its own buffer and call
`Encoder::reset`. That is state for one stream split from the behaviour acting
on it. The module docs call the extractor "stages 1-2 of openWakeWord", which is
`wake`'s subject. See 3.1.

### 2.4 How many hops before the first embedding

The number is never named, but several places depend on it: the `Encoder`
docs ("76 rows", "frames 4 through 79"), `EmbeddingExtractor` docs ("after
0.83 s"), `wake/tests.rs` (`hop >= 9`), and `listen/embedding.rs` tests
(`.saturating_sub(9)`). The 9 is a fact derived from the network that the
encoder could compute at `read` time (`Encoder::warm_up_hops()`). The tests
should assert against it, not restate it.

### 2.5 The model file names and the test-model lookup

`"melspectrogram.onnx"` and `"embedding_model.onnx"` appear in
`roest-cli/src/embedding.rs`, `wake/tests.rs` (twice: loaded, and excluded by
stem from the classifier sweep) and `listen/embedding.rs` tests. The
`ROST_TEST_WAKE_MODEL_DIR` fallback logic is copied between `wake/tests.rs` and
`listen/embedding.rs` ("mirrors the wake module tests"). Proposed:
`wake::MEL_FILE` and `wake::ENCODER_FILE` constants, plus a single test-support
`model_dir()`.

### 2.6 Two loaders for the extractor

`EmbeddingExtractor::from_bytes` (lib) and `roest_cli::embedding::load` (CLI)
each read Mel and Encoder, attach error context and compute `ModelIdentity`.
The CLI path does not use `from_bytes`, only because it wants the file path in
the message. Only one of them is exercised by the library tests. If the library
took a source label (or returned a typed error naming which file failed), the
CLI could call one loader.

### 2.7 Which directory the shared models come from

`wakeword::load` reads mel and embedding from `wake.models_dir`, and each word's
classifier from its own `models_dir`. A submit or cancel word configured with a
different `models_dir` silently gets the wake word's front end. Enrollment
decides the same question separately: `wake_models_dir()` in `lib.rs` falls back
to `config::DEFAULT_MODELS_DIR`. The question "where are the shared front-end
files" is answered by two pieces of code and could be a config field of its
own.

### 2.8 Rising edge, reset by errors

`RisingEdge` is the single owner of "was this word heard", which is good. But
three other sites reset it: `Detector::reset` on a classifier error,
`WakeWords::reset_classifiers` on a front-end error, and `WakeWords::reset` on
lost audio. Since "a high first score counts as a rise", a transient inference
error in the middle of a held, above-threshold score produces a **second rise**
for the same utterance. During a dictation that could be a second submit or
cancel. Today the error resets the window too, so the next score only arrives
after it refills (about 1.3 s), which hides this most of the time. But nothing
states the policy. Decide it once: after an error-reset, does the first score
count as a rise? (Probably not for submit and cancel during a recording.)

### 2.9 What the observer may assume about order

`WakeDiag` relies on `Fed` coming after every other observation for the same
audio (`front_end_failed_now`). `Observation::Fed`'s doc states the order, and
`WakeWords::hear` produces it. The listener interleaves its own observations
(`Vad`, `RecordingStarted`) after `hear` returns. That is a protocol that lives
in prose on both sides. A per-chunk summary struct handed over once (scores,
failures, peak, samples) would make the order structural.

### 2.10 The endpoint threshold given twice

`Listener::frame` calls `Recording::new(self.endpoint.threshold, Some(&self.endpoint))`.
The threshold is passed alone and also inside the options. `Recording::new`
gives the first to `Boundary` and the second to `Endpointer`, so two copies of
one value reach two consumers that could in principle disagree (the
`live`/segmentation callers pass `Threshold::default()` with an endpoint of
their own). Make `Recording::new` take a single source: endpoint options, or a
threshold when there is no endpoint.

### 2.11 Enrollment compatibility vs supported-export check

`wake::file::fixed` decides "is this a supported mel/embedding export" from a
structural fingerprint that ignores large weight payloads. `ModelIdentity::of`
decides "were these embeddings made by the same files" from a full-file FNV.
These answer different questions, so it is not a duplicate. Still, the
enrollment format version comment in `enroll.rs` says it must be bumped when
`EmbeddingExtractor` output changes, and nothing ties the two. A
`wake::FRONT_END_VERSION` constant that `roest` bumps, saved with each
enrollment, would move that duty to the crate that can know it.

---

## 3. Structure

### 3.1 Move `EmbeddingExtractor` into `wake`, as `wake::FrontEnd`

`listen/embedding.rs` is the streaming openWakeWord front end. It has no
listener logic. It lives in `listen` only because `listen` was its first user,
while the DTW enrollment in the CLI uses it without any listener at all. Move
it, with `HISTORY`, `consume_hops`, the PCM-16 scaling and `ModelIdentity`,
into `wake`, and let `Mel` and `Encoder` become `pub(crate)`. The public surface
of `wake` then becomes "bytes in, embeddings with positions out" plus
`Classifier`. The preconditions that today cross modules (rounded PCM, the first
hop's skip, reset in step) become private to one module, and `listen` depends on
`wake` through one type. Also drop the `EMBEDDING_DIM` alias: one name for one
constant.

Consider also moving `Detector` and `RisingEdge` into `wake` as
`wake::Detector` (classifier + window + edge). `listen::WakeWords` would keep only
the role mapping and the observer protocol.

### 3.2 The listener has two modes in every path: split them or unify them

`RecordingHook` with `const RETAIN: bool` makes `record()` and `finish()` branch
on whether `live` is reading. With `RETAIN`, pieces and the final audio are
empty and their contents are reached by ranges through `Boundary`/`Sealed`.
Without it, audio is moved out. Add to that:

- `Ears::Scripted` is a test-only variant inside the production enum,
  `#[cfg(all(test, feature = "live"))]`, with `irrefutable_let_patterns` allows
  on the production paths.
- `recording()`, `waiting_samples()` and `has_submit_word()` are `pub(crate)`
  with `allow(dead_code)` outside `live`.
- `record` and `lose` are `pub(crate)` free functions re-exported for the live
  tests.

So `listen` carries `live`'s needs as conditional code, and the dependency
points backwards: `listen` is shaped by its one downstream user. Two cleaner
shapes:

- **Unify** (preferred): the listener always keeps the recording and cuts by
  range. `Event::Piece` and `Finished` carry ranges, or a borrowed slice that is
  valid during the callback. The plain caller copies what it needs. One mode,
  no `RETAIN`, no hook trait. The copy saved by the current split is one copy
  per piece, which is negligible next to Whisper.
- **Split**: a pure state machine `ListenState::step(heard, probability) -> Transition`
  that knows neither audio ownership nor models, driven by two thin drivers
  (plain and live). This also gives a seam for tests without `Ears::Scripted`:
  feed `Heard` and probabilities straight in.

Either way the `Ears` enum goes. A trait (or plain generic) for "hears words
and speech" lets tests supply a fake without a variant behind `cfg`.

### 3.3 `WakeWords` mixes three jobs

It is the role table, the clock (1.6), and the observer protocol
(`was_reset` / `reset_reported`, which lets the listener report the reset
itself, a two-flag handshake between two types). With `Roles<T>` (1.2), the
front end moved to `wake` (3.1), and the clock owned in one place, what remains
is small and honest. `observe_scores` is a convenience that duplicates the
probe's filtering; check if anything still needs it.

### 3.4 The program re-implements library diagnostics shape

`roest-cli/src/wakeword.rs` `WakeDiag` keeps per-role arrays aligned with
`ROLES` by index, and `run_probe_wakeword` keeps another per-role table by
string. Both are folds over `Observation::Score`. With `Roles<T>` in the
library, both become `Roles<Stats>`. The aggregation (max confidence, count,
rises per window) could even be a small library type, since any embedder of
`listen` wants it.

### 3.5 `segmentation` is top level, but it is the listener's recording

`segmentation.rs` (`Recording`, `Boundary`, `Sealed`, `AudioPiece`) sits at the
crate root under the `vad` feature, with `allow(dead_code)` unless both `live`
and `listen` are on. Its public `Recording` API exists for the listener, and its
`pub(crate)` half exists for `live`. That is a module whose boundary follows the
feature matrix, not a seam. If 3.2 unifies to ranges, `Recording` becomes the
listener's private recording and `Boundary` the part `live` shares. Name that
split in the module tree (for example `listen::recording` plus a shared
`segment` module) rather than gating dead code.

### 3.6 Tests

- `wake/tests.rs` golden tests are good and well targeted. The classifier sweep
  decides what a classifier file is by excluding two stems (2.5).
- `listen/embedding.rs` tests should move with the extractor (3.1).
- The listener's state machine has no tests in `listen` itself. Its behaviour is
  exercised from `live/listener/tests.rs` through `Ears::Scripted`, which is only
  compiled with `live`. Building `roest` with `listen` and without `live` runs
  no listener test at all. That test layout is an accident of where the scripted
  seam was wanted first. After 3.2, put state-machine tests in `listen`.

---

## Other things noticed

- `Classifier` verifier: `score >= threshold` runs the verifier and returns
  **its** score, which the user's threshold then judges. A verifier score
  slightly above the user threshold but below the first network's cutoff, or
  the reverse, is fine by design. The `RisingEdge` though sees a score that
  jumps between two networks as the first one crosses its cutoff, so a rise can
  come from the switch alone. Worth a test with a verifier at the edge.
- `Detector::score` error context computes `frames_seen - classifier_window`.
  It is safe because the buffer is full there, but it depends on `frames_seen`
  and the buffer being reset together in `reset`. That is another pair of state
  values kept in step by hand. Store the window start instead.
- `Detector` keeps `classifier_window` copied from `word.window()`, a cached
  derived value. It cannot drift (the classifier cannot change), but it is
  unnecessary.
- `Hidden::run` checks `variance.is_finite()`, but an input of all-equal values
  with epsilon > 0 is fine. NaN input is caught. There is no gap here, it is
  just noted as checked.
- `wake/embedding.rs` `MaxPool`: `pair` is read from `strides[0] == 2` with
  `v[0]` indexing an `Ints` that could be empty (panic on a malformed file that
  passed the fingerprint). The fingerprint makes it unreachable today. If the
  fingerprint is ever relaxed, use `v.first()`.
- `Encoder::read` ignores every op it does not know (`_ => {}`), which is safe
  only because `file::fixed` pins the exact export. The fingerprint is the real
  validation, so the comment should say that.
- `detect.rs` `REFRACTORY_EMBEDDINGS` derives from `crate::SAMPLE_RATE` and
  `wake::HOP`. That is one more consumer of "embeddings per second", which
  `wake` could export as a single constant (`EMBEDDINGS_PER_SECOND` or
  `EMBEDDING_STRIDE_MS`).
- `detect.rs` uses `window.remove(0)` on a `Vec` per embedding. It is tiny, but
  `VecDeque` (or the classifier's drain approach) fits better.
- `Listener::audio_lost_with` resets the wake words but not the VAD. That is
  harmless today because the VAD resets at each wake. It is not stated, and it
  is a third place deciding what a gap clears.
