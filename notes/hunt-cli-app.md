# Hunt: cli-app (crates/roest-cli/src, minus the OS edges)

Read: lib.rs, pipeline.rs, listener.rs, wakeword.rs, stt.rs, vad.rs, config.rs,
enroll.rs, dtw.rs, detect.rs, embedding.rs, live_test.rs, plus the parts of
roest::listen::listener, roest::live (Snapshot::committed_with) and
roest::segmentation they lean on.

The short version: the program crate holds three things that are not program
wiring. (a) The "what text does a dictation type" decision, made twice with
different answers (pipeline.rs vs live_test.rs via roest::live). (b) A whole
custom-word subsystem (enroll, dtw, detect) that is library logic, and that
is not connected to the listener at all. (c) The config-to-model assembly
(words, thresholds, decoders) done in several places. The listener's outcome
vocabulary (reasons as `&'static str`, ids only on `Started`) forces the
program to re-derive state the library already has.

---

## 1. Axes that should be types

### 1.1 Dictation end and abandon reasons are prose
`roest::listen::Event::{Finished, Abandoned}` and `roest::live::ListenerEvent`
carry `reason: &'static str` ("silence", "submit word", "cancel word",
"no speech", "the VAD keeps failing", "it reached the maximum length"), and
`Listener::audio_lost(reason: &'static str)` lets the caller mint new ones
("the audio was interrupted", "the file ended", "the audio stopped"). Every
consumer here (pipeline logging, probe-dictation, live-test's `end`) can only
print them. Nobody can branch on "ended by submit word" vs "silence", and a
test of the reason is a string compare. The same reason ("the VAD keeps
failing") is both a Finished and an Abandoned depending on `has_speech`, which
a caller cannot tell from the text.

Move: `enum EndReason { Silence, SubmitWord, Limit, VadFault, AudioLost(LossCause) }`
and `enum AbandonReason { CancelWord, NoSpeech, VadFault }` in roest::listen,
with `Display` for the log. `audio_lost` takes a typed cause (or nothing: the
program logs its own cause; the library only needs "audio lost").

### 1.2 Dictation identity: u64 on one event, an Arc pointer elsewhere
Only `Event::Started` carries `dictation_id`. `Piece`, `Finished` and
`Abandoned` do not, so `pipeline::Pipeline` stores `dictation_id` and
`recording: Option<Arc<AtomicBool>>` to remember which dictation the next
event belongs to, and the worker's `Pending` identifies a dictation by
`Arc::ptr_eq` on the abandonment flag (with a comment explaining that a strong
ref keeps the pointer unique). Three identities for one thing: the listener's
counter, the pipeline's copy of it, and a pointer. `live::ListenerEvent::Finished`
does carry `dictation_id`, so the two event enums already disagree on shape.

Move: every listener event carries a `DictationId` newtype (not a bare u64,
which today is also swappable with sample positions `at: u64` in the observer
signature `FnMut(u64, Observation)`). The pipeline keys `Pending` on it and
the flag becomes only a flag.

### 1.3 Probabilities and thresholds: four range types for one idea
- `config::Probability` (cli, 0..=1, used for word thresholds and volume).
- `roest::vad::Threshold` (library, validated in `Threshold::new`).
- `roest::listen::Word::new(.., threshold: f32) -> Result` validates again,
  hence the comment in wakeword.rs "The threshold is a Probability, so always
  in range" next to a `?` that can never fire.
- DTW distance: bare `f32`, range checked by `dtw::valid_threshold` from two
  sites (`detect::parse_threshold`, `EnrollmentData::parse`), and computed
  unchecked in `from_arrays` (`min(MAX_DISTANCE)` but no lower bound).
`sound_volume` is a `Probability` stripped to `f32` by a `volume` deserializer:
a volume is not a probability, it just shares the range.

Move: one `roest::Probability` (or make `vad::Threshold` the general one and
have `Word::new` take it, infallibly). A `DtwDistance` newtype owned with the
matcher, with `FromStr`/`Deserialize` that do the range check, so clap, the
JSON loader and calibration all go through it. A `Volume` type in the cli.

### 1.4 Time units travel as u32 ms, u32 seconds, usize samples
`VadConfig` has `*_ms: u32` (positivity checked by a deserializer, then the
`NonZeroU32` is thrown away), `listener::MAX_SECONDS: u32`,
`enroll::MAX_SAMPLE_SECONDS: u32`, `config.endpoint(max_seconds)` multiplies
by 1000 with `saturating_mul`, while `roest::segmentation` (around its
endpoint options builder) does `max_seconds * 1000` unsaturated: the
seconds-to-ms conversion is decided twice. `detect::REFRACTORY_EMBEDDINGS`
converts 1500 ms via `SAMPLE_RATE` and `wake::HOP`; `dtw::LENGTH_SLACK` says
"three embeddings (240 ms)", hard-coding the 80 ms hop in a comment, not in
code. `DiagWindow::SAMPLES` is samples; `VadDiag` advances it by
`FRAME_SAMPLES` per frame. `crate::seconds(samples)` is used for display.

Move: `EndpointOptions` takes `Duration` (or a `Millis(NonZeroU32)`), config
deserializes straight into it, and the frame conversion lives only in
roest::vad. Embedding counts are derived from durations via one function
next to `wake::HOP` (`embeddings_in(Duration)`), so `LENGTH_SLACK` and the
refractory period are written as durations.

### 1.5 Paths and model names as String
`WakeWordConfig::{model, models_dir}`, `VadConfig::model_path`,
`SttConfig::model_path`, `AudioConfig::wake_sound` are `String`; the classifier
path is assembled by `format!("{}.onnx", model)` in wakeword.rs and the mel
and encoder file names are literals in embedding.rs. `config::DEFAULT_MODELS_DIR`
is a `&str` and `wake_models_dir` does a `.as_ref()` dance to get a `Path`.
`SttConfig::language: String` is parsed into a whisper language only in
`stt::options`, so a bad language is found after config parse. Use `PathBuf`
and deserialize `language` into the whisper language type.

### 1.6 Per-role data as parallel arrays and string keys
`wakeword::WakeDiag` keeps `words: [Option<WordDiag>; 3]` indexed by
`ROLES.iter().position(...)`; `WakeFaults` has one field per role;
`run_probe_wakeword` builds `stats` as `[("wake", ..), ("submit", ..), ("cancel", ..)]`
and finds a row with `*name == role.as_str()`. Three hand-made role tables,
each of which silently breaks if a role is added or renamed. Move: a
`PerRole<T>` (indexable by `Role`, iterable) in roest::listen, which
`WakeWords` itself presumably also wants.

### 1.7 Job: `last: bool` plus "empty audio means nothing"
`pipeline::Job` has `audio: Vec<f32>` and `last: bool`; the worker treats
empty audio as "no text, but still a slot only if not empty"
(`Pending::record` pushes only for non-empty audio). An enum
`Job::{Piece(audio), Finish(Option<audio>)}` says the same without the two
implicit rules.

### 1.8 Enrollment data shape
`EnrollmentData` has `pub samples: Vec<Vec<Vec<f32>>>`, `pub name: String`,
`pub threshold: f32`, and `to_arrays` slices `[..EMBEDDING_DIM]` relying on
`parse` having checked lengths: the invariant is held by construction order,
not the type. `name` is a `String` while the caller holds a `WordName`. Use a
serde-with adapter for `[f32; EMBEDDING_DIM]` (or serialize as flat `Vec<f32>`
with a length check in `Deserialize`) and keep the in-memory type as
`Vec<Vec<Embedding>>`. `enroll::ModelIdentity` is a field-for-field serde
mirror of `roest::listen::ModelIdentity`, compared via `From` in detect.rs;
give the library type an optional `serde` feature, or keep the mirror but make
it the only thing detect compares.

### 1.9 Reopen failure classification by downcast
`lib.rs::reopen_cause` downcasts through an anyhow chain to find
`AudioError::NotFound`, `pulse::ServerRefused` or an io kind, just to decide
log level. The audio layer should return a typed reopen error; this is the OS
hunter's edge, flagged because the decision lives in lib.rs.

---

## 2. Decisions made in more than one place

### 2.1 "What text does a finished dictation produce" - two owners, they disagree
- `pipeline::join` + `pipeline::GAP_MARK` ("[...]"): per-piece texts joined
  with spaces, failed pieces marked, and **if no piece produced text, nothing
  is typed** (`texts.iter().flatten().all(String::is_empty)` returns "").
- `live_test::print_finished` uses `Snapshot::committed_with(GAP_MARK)` with
  its own copy of `GAP_MARK` ("[...]") in live_test.rs. `committed_with` puts
  a mark in every gap even when the committed text is empty (the library test
  asserts `snapshot("", &[0, 0]).committed_with("_") == "_ _"`).
- Disagreement today: a dictation whose every piece failed types nothing in
  røst, and shows "[...]" (or "[...] [...]") as "the text røst types" in
  live-test. Also the transcription path differs: røst runs
  `Cleaner::transcribe` per piece audio; live-test runs `Cleaner::final_text`
  on a `live::Job`. Whether those yield identical text for the same piece is
  held in step by nothing.
- Owner: roest::live (or a small `roest::dictation` module) should own
  "pieces' texts to typed text" including the gap mark and the all-failed
  rule, and both the pipeline worker and the live listener should call it.
  The two `GAP_MARK` constants collapse into one library constant.

### 2.2 "Is a recording open / which dictation is current"
The listener knows (its `dictation: Option<Recording>` and `dictation_id`).
`pipeline::Pipeline` re-derives it from the event sequence
(`recording: Option<Arc<AtomicBool>>`, `dictation_id`) and has an error path
"Received dictation audio without a wake word" for a sequence the listener
cannot produce. `live::LiveListener` tracks its own per-dictation state too.
With ids on every event (1.2), the pipeline would not need to model the
listener's state machine.

### 2.3 "Did someone actually speak" - two criteria
`roest::listen::listener::lose` keeps a recording iff `dictation.has_speech()`;
the listener's VAD-fault path also uses `has_speech`. `enroll::record` keeps a
take iff `End::Silence | End::Limit` and `endpointer.qualified()`. Whether
`qualified()` and `has_speech()` mean the same thing is not enforced.
Enrollment also hand-rolls a frame loop over `Endpointer` + `FrameBuffer` that
the library's `Recording` already owns. Owner: one predicate in roest::vad
(Endpointer), used by both.

### 2.4 Word threshold precedence
`wakeword::ClassifierManifest::threshold` decides: manifest cutoff beats
config, config beats 0.5. The default 0.5 and the precedence are program code,
but which threshold a classifier uses is a property of the classifier file.
`roest::wake::Classifier::read` already reads the ONNX file; the sidecar
reader and the rule belong next to it, so bench and any second program get the
same answer.

### 2.5 Setting up whisper from `[stt]`
`stt::Transcriber::new`: `options(config)`, `Engine::load`, `Cleaner::new`,
`prepare_options`, a warm-up decode, compute log.
`live_test::run`: `stt::options`, `Engine::load`, `Job::prepare_preview`,
`Cleaner::new`, `prepare_options`, no warm-up, no compute log.
Two assemblies of the same decoders that must stay in step (any new option or
second prepared pass has to be added in both). Owner: one `Decoders` builder
(in stt.rs, or in roest::live if the preview belongs there), with live-test
asking for the preview pass in addition.

### 2.6 Ctrl+C semantics
`lib::set_ctrlc_handler` (first sets flag and unparks, second exits with
`EXIT_INTERRUPTED = 130` and a message) and a second inline handler in
`live_test::run` (no unpark, literal 130, no message). One helper with the
exit code once.

### 2.7 Audio loss policy
Main loop: lose the dictation via `audio_lost`, then reopen until shutdown.
live-test: lose the dictation, drain finals, return (no reopen). enroll and
detect: `?` out of the command. That live-test is advertised as "listens like
røst" but stops on the first interruption is a divergence; the
receive/reopen loop (`receive_until_shutdown`, `reopen_until_shutdown`) should
be a reusable driver that live-test also uses.

### 2.8 Listener construction from config
`listener::new(vad, wake, submit, cancel)` is called with the same four
fields from three places (main, probe-dictation, live-test), and
`wakeword::load` from probe-wakeword. `Config`, `WakeConfig` and
`DictationProbeConfig` each repeat the three word fields. A `ListenConfig {
vad, words: WakeConfig }` sub-struct with `listener::new(&ListenConfig)` makes
it one decision.

### 2.9 Default model paths
`default_vad_model` feeds both `VadConfig` and `EnrollmentVadConfig`;
`default_models_dir` feeds `WakeWordConfig` and `EmbeddingConfig`. Same
functions, so agreeing today, but there are two serde shapes of the same TOML
section (`[wake_word]` as `WakeWordConfig` and as `EmbeddingConfig`, `[vad]`
as `VadConfig` and `EnrollmentVadConfig`). The main `Config` is
`deny_unknown_fields`; the per-subcommand structs are not, so a typo in
`[vad]` is rejected by `rost` but accepted by `rost enroll`. A
`VadConfig::for_enrollment` that overwrites the user's endpoint values while
keeping only `model_path` is a third shape.

### 2.10 Vocabulary validity
`config::vocabulary` rejects entries that are empty after trim or have edge
commas; `stt::prompt` trims and filters empties again. The second check is
dead given the first, or the first is redundant; pick the deserializer and
make the type say it (`VocabularyWord`).

### 2.11 Queue bound vs listener limits
`pipeline::QUEUE_LEN` is asserted against `listener::MAX_SECONDS`,
`SAMPLE_RATE`, `FRAME_SAMPLES` and `live::MIN_PIECE_FRAMES`. That is a real
pairwise coupling: the pipeline encodes the library's piece-count bound. Have
roest::listen expose `max_pieces(endpoint)` and size the queue from it at
runtime (the channel is built at runtime anyway). `MAX_SECONDS` itself is
listener policy and should be a default in roest::listen, not a cli const.

### 2.12 Sample rate
`lib.rs` asserts `vad::SAMPLE_RATE == roest_whisper::SAMPLE_RATE ==
wav::SAMPLE_RATE`. Compile-time asserts are fine as a chokepoint; the finding
is that `roest` has three rates (vad, wav, and the u32 vs usize mismatch of
`wav::SAMPLE_RATE as usize`). One `roest::SAMPLE_RATE` re-exported by vad and
wav would remove the assertion's reason to exist.

---

## 3. Structure

### 3.1 Custom words: library logic in the program, and not wired to anything
`enroll.rs` (calibration, on-disk format, versioning, atomic save),
`dtw.rs` (cosine DTW, `Matcher`) and `detect.rs` (sliding window, refractory)
are a word detector. The `enroll` subcommand help says "enroll a custom
wake/submit/cancel word", but nothing in `listen` or `config` can use an
enrollment: `WakeWordConfig` only names an ONNX classifier, and `detect` is a
standalone loop that prints `>>> DETECTED`. Surprising, and worth deciding
either way:
- If custom words are a product feature: move `dtw` + `Matcher` + calibration +
  `EnrollmentData` (format, not file location) into `roest::listen` (or a
  `roest::custom` feature), make a DTW word a `Word` kind that `WakeWords` can
  score alongside classifiers (it already gets the same embeddings), and let
  config name `enrollment = "submit"`. detect.rs's loop then is just
  `WakeWords` + an observer, and `REFRACTORY_EMBEDDINGS` becomes the same
  rise-across-threshold rule the classifiers use (today detect has its own
  "detected" decision: below threshold and cooldown zero, a second definition
  of "a word was heard").
- If not: drop the "wake/submit/cancel" wording and treat it as a tool.
The cli keeps only XDG path resolution, the prompt loop and printing.

### 3.2 pipeline.rs mixes three jobs
Typing-order/cancellation state machine (`Pipeline::handle`), the worker
(transcribe, join, type), and user-facing log narration ("Listening for wake
word...", "Wake word detected!") that belongs with the other observation-to-log
code in listener.rs. The join rule (2.1) is library material. After 1.2 and
2.1 what remains is small: a queue keyed by `DictationId`, plus a worker.

### 3.3 Two listening front-ends that should be one with two sinks
Main (`Session` + `Pipeline` + ydotool + wake sound), probe-dictation
(`pipeline::probe` + prints), live-test (`LiveListener` + display). live-test
uses `roest::live::LiveListener` and its own worker thread; røst uses the plain
listener and pipeline worker. If røst itself ran on `LiveListener` (final
texts only, previews off), the "text røst types" and "text live-test shows"
would be one code path by construction, `pipeline.rs` would shrink to typing
order, and 2.1/2.5 disappear. This is the big rewrite I would argue for: the
program has one listening driver (receive, reopen, shutdown) feeding a
`LiveListener`, and sinks (ydotool, terminal display, probe printer).

### 3.4 lib.rs is dispatch plus four subcommand bodies plus the main loop
`run_probe_vad`, `run_probe_wakeword`, `run_transcribe`, `run_probe_dictation`,
the reopen loop, `Session`, config section structs, tracing init. Split into
`commands/{probe, transcribe, run}.rs` with lib.rs as dispatch; the config
section structs belong in config.rs next to `Config`.

### 3.5 vad.rs: a wrapper that exists for enrollment only
`SileroVad` (stream + diag) is used only by enrollment; the listener builds
its own `Stream` and gets `VadDiag` via observations. `vad::load` is shared.
After 2.3 (enrollment on the library's recording machinery), `SileroVad`
goes away and vad.rs is `load` + `VadDiag` + the synthetic probe.

### 3.6 Observation handling silently drops new variants
`WakeDiag::observe` ends with `_ => {}` and `ListenerDiag::observe` forwards
everything it does not match to it. A new `Observation` variant compiles and
is never logged. Match exhaustively in one place (ListenerDiag) and forward
only the word-related variants.

### 3.7 embedding.rs and wakeword::word are file loaders for library types
Both read files, fingerprint them, and wrap parse errors with paths.
`roest::wake::{Mel, Encoder, Classifier}::read` take bytes; a
`load(path)` in roest (where `ModelIdentity::of` already lives) would serve the
bench and the second program as well. Low value alone, but it pairs with 2.4.

### 3.8 Tests
Pipeline tests are good and drive the real state machine. Config tests check
parse/reject per struct, but nothing checks that the subcommand structs and
`Config` agree on a section (2.9). `enrollment_commands_default_to_configured_models`
reads the shipped config.toml, which ties a unit test to a user-editable file.

---

## Lateral findings

- **Bug (behavioural divergence)**: all-pieces-failed dictation types nothing
  in røst but shows "[...]" in live-test (2.1).
- **Bug**: `run_probe_vad` on an empty WAV computes `global_rms` as 0/0 = NaN
  (avg is guarded, rms is not).
- **Smell**: `Word::new(..)?` in wakeword.rs is unreachable by the comment's
  own argument (1.3).
- **Smell**: `segmentation` computes `max_seconds * 1000` without saturation
  while config uses `saturating_mul` (1.4).
- **Smell**: subcommand config structs lack `deny_unknown_fields` (2.9).
- **live-test** does not warm up whisper, so its first final is slower than
  røst's and its timings ("final in Xs") are not representative of the first
  dictation.
- **detect**: `window.remove(0)` per embedding is O(n), trivial at this size;
  a `VecDeque` or ring is cleaner. The verbose phase counts embeddings, not
  time.
- **enroll::from_arrays** clamps the threshold to `MAX_DISTANCE` but a
  threshold at the cap accepts everything; worth refusing calibration whose
  worst held-out distance is already near 2.
- **probe-wakeword** comment "The probe never logged the failure totals of a
  window" discards `WakeFaults`; the probe therefore hides inference failures
  that the main loop warns about.
