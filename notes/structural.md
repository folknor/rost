# Structural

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

Filed from the design hunt (scopes whisper-kernels, whisper-model, vad,
wake-listen, live, cli-io, cli-app, bench). Shape and placement: the axes that
should be types, and the moves, splits and rewrites, each with the payoff it
buys. Decisions answered in more than one place are in
`notes/consolidations.md`, defects in `notes/bugs.md`, and accounts added to
existing hygiene entries are listed at the top of `notes/consolidations.md`.
Each entry names the scope reports it came from, in parentheses. Unverified:
hunters read the code and did not run it.

## Whisper kernels

### STR-003 - Positions, lanes, lines, chunks, floats and blocks are all `usize` in the kernels

`window::Inputs::blocks(len)` takes a float count and divides by `BLOCK`, while
`buffer::with_inputs(len)` takes a block count. The cache layout mixes positions,
chunks (`position / lanes`), lines (`/ LINE`), floats (`shape.chunk()`) and
`Bf16` values. `width` means per-head width (`Shape::width`, `Gemm::audio`,
`Batch::width`), row width (`Rows::width`), output width (`Gemm::write`) and a
pool tile width; `stride` means blocks per row in `gemm.rs`, values between rows
in `Rows`, and lines between segments in `vector::Panel`; `per_row` is
`gemm.rs`'s `stride`. `Compute::text_cache(heads, state, capacity)`,
`Rows::new(data, count, width, stride)` and `vector::integer_products(inputs,
stride, skip, groups, sums)` take three or four swappable `usize`. Proposal:
kernel-internal newtypes `Positions`, `Blocks` (q5_0 blocks of 32) and `Lines`
(16-float lines) carrying the conversions, a `CacheShape` builder with named
fields, and `Rows::strided { count, width, stride }`. (whisper-kernels 1.4)

### STR-006 - Matrix construction failures are prose

`Matrix::from_f32` and `from_q5_0` return `Error::Model(String)` for wrong
sizes, non-whole blocks and non-finite scales; the loader could branch on these
(a corrupt file against an unsupported shape). A `MatrixError { Shape { rows,
cols, len }, PartialBlock { cols }, NonFiniteScale { block } }` costs little and
says which block.
(whisper-kernels 1.7)

### STR-007 - `kernels` depends on `model`

`window.rs` imports `crate::model::{FeedForward, SelfAttention,
AudioProjection}`, and `mod.rs` has `feed_forward`, `add_attention`, `project`
and `convolve`, model-shaped compositions. Keep `kernels` to products,
attention, norms, activations, caches and the pool, and move `Window`, `Inputs`,
`feed_forward`, `add_attention`, `project`, `convolve` and `decoder_step` into a
`layers` module between `model` and `kernels` that `encoder.rs` and `decoder.rs`
both use. Rename `kernels::Window` (encoder scratch, colliding with
`decoding::Window`, an audio window) to something like `EncoderScratch` on the
way. (whisper-kernels 3.1, headline)

### STR-008 - `Compute` is both the engine handle and the scalar/vector router, and decoding reaches into kernel internals

Consider a trait for the operations dispatched by `Compute` and the slice
operations on `Isa`. In `decoding/head.rs`, the caller of `VectorProduct::logits`
still coordinates `VectorIsa::relative`, `VectorIsa::accumulate` and the
thread-local scratch from `with_floats`. Consider one operation for tiled
logits with a consumer that keeps those details inside the kernels.
(whisper-kernels 3.3)

### STR-009 - Lay the kernels out by algorithm, not by instruction level

There are two product schedulers (`gemm.rs` encoder, `products.rs` decoder) and
two attention schedulers (`window::heads` plus `vector::flash` encoder,
`attention.rs` plus `vector::decoder` decoder). Schedulers sit at `kernels/`
level and attention bodies under `vector/`, so `flash.rs`, a whole online-softmax
algorithm, looks like an instruction helper, and `vector.rs` (731 lines) is the
bag of every SIMD body. Proposal: `kernels/simd/` (`Simd`, the x86 impls,
`entry!`), `kernels/micro/` (`float_tile`, `integer_tile`, `quads`, `exp`,
`gelu_of`), `kernels/gemm/{encoder,decoder}.rs`,
`kernels/attention/{encoder, decoder, scalar}.rs`, and `kernels/scalar.rs` as the
reference, so each algorithm owns its scheduling and its body. (whisper-kernels
3.4)

### STR-010 - Test the thread-independence invariant once, as a property

`kernels/tests.rs` (about 1100 lines) holds three families: scalar-reference
agreement, bitwise driver agreement (CON-043) and thread independence. The
crate's strongest invariant ("for any `Isa` the result must not depend on the
number of threads", stated in `mod.rs`) is tested piecemeal
(`multiple_tiles_..._across_threads`, `flash_..._thread_independent`). One
harness running every public `Compute` op at 1, 2, 3, 5 and 7 threads, in and out
of a region, comparing bits, would replace the per-driver pairwise tests with a
check of the actual invariant, and cover the thread-dependent packed/scratch
switch. Split the file along STR-009. Also `nested_scratch_is_separate_and_aligned`
passes trivially if the inner buffer is a fresh allocation; it never exercises
reuse across two sequential calls. (whisper-kernels 3.5, 4.7)

## Whisper model

### STR-011 - Samples, frames, positions and time are bare integers across every crate

The same `usize` carries samples, clip frames, window frames, positions and
timestamp steps, converted by hand at each border.

- roest-whisper: `Window { start, encoded, remaining }` mixes clip-relative
  frames (`start`) and window-relative frames; `encoded` is always
  `FRAMES_PER_POSITION * positions` and tests build `Window { encoded: 2600, ..
  }` directly, so an odd `encoded` is constructible and silently truncated by
  `positions()`. `Progress::time` and `finished` are window frames, `Rules::time`
  turns a timestamp into frames, `Rules::latest_step` is in steps,
  `merge_endings` and `mask_suffix` convert back. `AudioContext::positions(frames,
  full)` takes and returns `usize` (its test is named
  `audio_context_counts_positions_not_frames`). `Engine::transcribe_mel` takes a
  sample range, `Mel::section(first, frames)` frames, and `encode(..,
  first_frame, positions, ..)` one of each, adjacent and swappable.
  `Error::Scores { window_start }` and `Work::*_frames` are frames,
  `WindowReport::start` is `Duration`.
- roest::vad and live: frames in `Cut::at`, `Spoken::frames`,
  `Boundary::frames()`, `last_word_start()` and the piece constants; samples in
  `Sealed::range`, `speech_ranges`, `live::Event::*::range`, `Snapshot::*_range`,
  `received` and `Boundary::open()`; `u64`
  samples in `Listener::position` and the observer's `at`; `u32` ms in
  `EndpointOptions` and `ClipOptions`; `f32` seconds in `roest_cli::seconds`.
  `Boundary::frame_of` and `sample_of` convert between absolute samples and
  frames in the open piece, still both `usize`. `cut_point` takes `earliest` in frames while
  `speech_ranges` takes ms: one public module, two unit conventions.
- roest::wake and listen: `Listener.position: u64`, `WakeWords.fed: u64`,
  `Observation::Fed { samples: usize }`, and `process_timed -> Vec<(usize,
  Embedding)>` where the `usize` counts samples backwards from the end of the
  chunk, turned into `at - after as u64` by `hear`.
- bench: in `live.rs`, `at`, `shown_to`, `length` and `done` are clock seconds and
  `busy` machine seconds, all `f64`, converted by `* slowdown` by hand, with
  `Replay.slowdown` copied into every replay only to be multiplied back; sample
  offsets become seconds via `RATE` at four sites; there are two `micros`.

Proposal: `Samples`, `Frames` and `Positions` (a timestamp token decodes to
`Positions`) with the conversions as the only methods, a `SamplePos(u64)` point
against a sample count, `Frame` relative to the open piece owned by `Boundary`
with `boundary.sample_of(Frame)` and `frame_of(Sample)` the only conversions,
`Range<Samples>` from `speech_ranges` and `Sealed`, seconds only at the edge
(`SampleRange::seconds()`), `Window` storing `positions` and `remaining` with
`encoded` derived, distinct window-relative and clip-relative clocks (CON-028),
and in the bench `ClockTime` against `MachineTime` or `Duration`s with a `Clock {
slowdown }`. The vad hunter calls it the biggest single gain in its scope; it
touches every `live` test, which index by hand too. The rounding rules are
CON-002. (whisper-model 1.1; vad 1.1; live T3; wake-listen 1.5; bench 3)

### STR-012 - Tokens are bare `u32`, and drafts cross the public API as ids

`draft: &[u32]` and `Transcript::preview_tokens: Vec<u32>` cross the public
API as bare ids, so a
caller can pass ids from another model, a timestamp or the end token, and
`decode_one` stops at the first non-text id. `Step::tokens`, `Text::tokens`
and `DecodedWindow::tokens` also hold bare ids. Consider a `Draft`
minted only by `Engine::preview_mel`, provably text tokens of this engine's
vocabulary. (whisper-model 1.2)

### STR-013 - Make invalid transcription options unconstructible, and give previews their own options type

`TranscribeOptions::validate` rejects what types could rule out:
`Search::Beam { width }` (see CON-035); `max_tokens: Option<usize>` with
`Some(0)` (`Option<NonZeroUsize>`); `AudioContext::Positions(0)` and `Fit {
margin, minimum }`, a swappable `usize` pair (`NonZero` positions, named
fields); `fallback_temperatures: Vec<f32>` with non-finite or non-positive
entries (a `Temperature`, and a `TemperatureLadder` that also owns
`FALLBACK_BATCH_CAP`, today applied in `Pass::stream`; the bench hunter proposes
`Fallback::{Off, Ladder(Vec<Temperature>)}` in place of the bench's `Switch` plus
clearing the `Vec`); `Thresholds { avg_logprob, no_speech_prob, entropy }`,
three `f32`s of three units, swappable, NaN refused but `no_speech_prob = 1.5`
accepted, so "never drop" and "always fall back" are spelled as out-of-range
floats (the engine tests use `avg_logprob = INFINITY`, `no_speech_prob = 1.0`);
if wanted, those deserve names. `OptionError::Threshold(&'static str)` names a
field by string.

Modes: `timestamps`, `recover_missed_speech`, `max_tokens`,
`fallback_temperatures` and `search` combine under rules held in prose and run
time checks ("`recover_missed_speech` requires timestamps and no token limit"
is not refused, and silently ignored in `transcribe_in`). A preview needs width
1, no timestamps and no fallback (`Engine::check_preview`), expressed as a
`PreparedPreview(PreparedOptions)` wrapper built from the same open struct.
Proposal: a `Timing` enum (`Timed { recovery: Recovery | NoRecovery { max_tokens
} }` against `Untimed`), and `PreviewOptions { language, prompt, audio_context,
suppress_non_speech, max_tokens }` that cannot carry beam width, timestamps or
temperatures. This is what CON-026 and CON-027 collapse into. (whisper-model 1.3,
1.4, 4; bench 3)

### STR-015 - Bare tuples at internal seams carry counts that end up in `Work`

`Spectrogram::section -> Result<(Mel, usize, &[f32], bool)>` (reused frames and
"cache bypassed", patched into the report by `Engine::section`); `decode_one ->
Result<(DecodedWindow, usize)>` and `decode_batch -> Vec<(DecodedWindow, usize)>`
(fallback attempts started); `recovery::retry`'s closure returning
`(DecodedWindow, DecodedWindow, usize)`; `Pass::pair -> [(DecodedWindow, usize);
2]`. Put the counts in `DecodedWindow` or a per-window `Work`. (whisper-model
1.6)

### STR-016 - Prepared options are bound to their engine by a pointer check

`PreparedOptions { identity: Arc<()> }` and `Engine::checked_options` compare
`Arc::ptr_eq`, failing with `OptionError::WrongEngine`. A lifetime-branded
`PreparedOptions<'engine>` makes cross-engine use a compile error; the callers
(`roest::live::Cleaner`, `job.rs`) already hold engine and options together, and
the `Arc` can stay as an owned variant if a `'static` form is needed.
(whisper-model 1.7)

### STR-021 - Resolve the options once into a plan

`PreparedOptions` holds the raw `TranscribeOptions` and a tokenised prompt, and
everything derived is recomputed per window or per call: recovery eligibility
(CON-027), draft eligibility (CON-026), decoder capacity (`Pass::stream`:
`width.max(fallbacks.min(FALLBACK_BATCH_CAP))`), the temperature batch size
(`Session::next` uses `model.max_beams()`, the same capacity by another route),
and the token room (`Session::new` `context_limit - prompt`; `decode_one`'s
draft room `(context_limit - len).min(max_tokens)`; `Search::stop` checking both
separately). A resolved `Plan` built in `prepare_options` holding these is the
single owner, with `TranscribeOptions` only its input. (whisper-model 3.3)

### STR-022 - Assemble the transcription report once

`TranscriptionReport` is built in `transcribe_in`, then
`transcribe_mel_in_workspace` overwrites `work.computed_frames`, then
`Engine::section` overwrites `mel_cache_bypassed` and `reused_frames` and does
`computed_frames -= reused` (correct because `reused <= stable <= stored`, but
only by another module's arithmetic). `preview_tokens` is a `Transcript` field
empty for everything but previews. Proposal: the mel stage returns `MelWork {
computed, reused, bypassed }`, the window loop returns `Work`, the report is
assembled once, and previews return their own type carrying the draft
(STR-012). (whisper-model 3.4, 4)

### STR-024 - `engine.rs` mixes the window loop, recovery wiring, batching and the workspace pool

`Engine` (public API, workspace pool), `Pass` (encode and build the decoder, the
pair batch), `transcribe_windows` (the clip loop) and the recovery gate share one
file with about 470 lines of tests. `transcribe_windows` is a pure function with
its own tests and the natural window-loop module; `Pass` belongs beside
`decode_batch`; `recovery` receives its inputs through a closure built in the
engine, which is why the gate of CON-027 stays there. `Compute::new` runs in
`Engine::load` before the model is read, so a bad model path spawns and tears
down a thread pool first. (whisper-model 3.6, 4)

### STR-025 - Every roest-whisper module is public

`lib.rs` makes all modules `pub` "so that benchmarks and comparisons can run one
stage at a time", publishing `Window`'s fields, `EncoderState::positions`,
`Decoder::new`, `BeamCache`, `Dims`, `Model`'s weights, `SpecialTokens`'s fields
and `Mel::copy_window`. The crate is being prepared for crates.io and shared
with a second program, and STR-011 and STR-012 both affect these types.
Put the stage-by-stage API behind a `stages` (or `unstable`) feature used by
rost-bench, and keep the default surface to what `lib.rs` re-exports. `Pool` and
`Tile` are `pub` too and could be `pub(crate)` unless the bench needs them.
(whisper-model 3.7; whisper-kernels 3.6)

### STR-026 - roest-whisper's tests follow file length, and some go through test-only entry points

`decode_window` and `decode_window_with_draft` are `#[cfg(test)]`, building the
prompt from `model.context_limit()`, while production goes through `decode_one`
with a `Prepared` built from `dims.text_context` in `prepare_options`; they agree
because the loader ties the positional embedding length to `text_context`, and a
test model that differed would test another prompt limit. Tests should go through
`Prepared`. `decoding/tests.rs` and `engine/recovery/tests.rs` are separate files
while `engine.rs`, `decoder.rs` and `mel.rs` keep large inline modules.
`encoder/reference.rs` is a test-only reference model used by decoder tests too
(`crate::encoder::reference::Tiny`); a crate-level `#[cfg(test)] mod reference`
(the tiny model of both halves) follows the real dependency. (whisper-model 3.8,
3.9)

### STR-027 - Smaller roest-whisper notes

- `Random::for_attempt(i, context)` seeds by `INCREMENT * i * context`, so
  fallback draws depend on `context_limit`; a different text context gives
  different samples for the same ladder index. Probably intended, not documented
  on the option (WSP-010 has the attempt-0 seed).
- `Search::Beam`'s doc says candidates are the likeliest continuations, "not
  random draws as in whisper.cpp", so beam results are not comparable with
  whisper.cpp's beam mode, and rost-bench comparisons should say so.

(whisper-model 4)

### STR-068 - Loader tests detect quantization by formatting entire matrices

`crates/roest-whisper/src/loader/tests.rs` checks whether the debug output of
a `Matrix` contains `Q5_0`. The helper `is_quantized` depends on variant names
and formats all the weights, including the full token embedding in the three
ignored Norwegian model tests. A test-only query on `Matrix` could match the
weight format directly in both row and panel layouts.

### STR-132 - Whisper attribution points to old decoder locations

In `crates/roest-whisper/THIRD-PARTY-NOTICES.md`, the oxinfer selection code
is now `extend_best` in `src/token_model/scoring.rs` and its test lives in
`src/token_model/scoring/tests.rs`. The svod loop is `Attempt::pick` in
`src/decoding/search.rs`. The kjarni and OpenAI references to `SYMBOLS` belong
in `src/vocab.rs`. The blank and timestamp masks live in
`src/token_model/scoring/rules.rs`. Refresh the source pointers in those notices.

## VAD, wake and listen

### STR-028 - A speech score is a bare `f32` that forgets the network's guarantee

`Stream::push -> Result<f32>`, though the network guarantees a finite value in
0..=1. `cut_point(&[Option<f32>])` and `speech_ranges(&[f32])` accept any float:
NaN gives "neither speech nor quiet", a negative value sorts lowest in
`least_speechlike`, and raw samples or wake confidences (also `f32`, with the
`Probe*` commands right beside) would be accepted. `cut_scored<P:
Into<Option<f32>>>` is generic only to bridge the clip and live spellings of one
fact. Proposal: `Probability(f32)` minted by `Stream` and test helpers, and
`Score { Heard(Probability), Failed }`, classified once by the `Verdict` of
CON-004. The crate should own the one `Probability` (CON-013). (vad 1.2)

### STR-029 - Why a dictation ended travels as `&'static str`

`vad::End` is typed (`Silence`, `Limit`, `Fault`, `NoSpeech`), but
`listen::listener::record` maps it to `"silence"`, `"it reached the maximum
length"`, `"the VAD keeps failing"` and `"no speech"`, adds `"submit word"` and
`"cancel word"`, and `Dictation::lost(reason: &'static str)` lets the caller
mint more (`"the audio was interrupted"`, `"the audio stopped"`), beside the
library's own `"the input ended"`, `OVERFLOW`, `CONSUMER_LAG`, `SHUTDOWN` and
`"cancelled"`. `listen::Event`, `live::ListenerEvent` and `live::Update` copy it
through; `rost`'s output thread, `probe-dictation` and `live_test.rs` can only
print it; `live/listener/tests.rs` asserts `reason: "submit word"`, so a typo in
`record()` compiles. "The VAD keeps
failing" is a `Finished` or an `Abandoned` depending on `has_speech`, which the
text does not tell. Whether the submit word was removed reaches the hook as
`RecordingHook::finished(.., word_removed: bool)` and the observer as
`Observation::SubmitWithoutPause`: two channels for one answer. Nobody can
branch on the reason (a bell for silence but not the limit, metrics in the
bench).

Proposal, in `listen` and wrapping or extending `vad::End` rather than
translating it: `Kept { Silence, Limit, SubmitWord { removed: bool }, VadFault,
AudioLost(Lost) }` and `Dropped { CancelWord, NoSpeech, VadFault,
AudioLost(Lost) }`, `Lost { Interrupted, SourceEnded }`, with `Display` for the
log; `audio_lost` takes a typed cause, or nothing and the program logs its own;
`SubmitWithoutPause` becomes `SubmitWord { removed: false }`. The cancel over
submit precedence stays explicit in `record()`. (vad 1.3; wake-listen 1.1; live
T5; cli-app 1.1)

### STR-030 - `vad::Error` is one enum for three moments

It mixes path and model load failures, option failures and per-frame failures.
`Stream::push` can return only `Audio` and `Diverged`, and `Threshold::new`
returns the whole `Error`. Proposal: expose the load error separately from
`OptionError` (for `Threshold::new` and `speech_ranges`) and
`FrameError { Audio, Diverged }` (for `Stream::push` and the listener events).
See CON-058 for the bench callers that match the path error. (vad 1.4)

### STR-031 - Known networks are bare tuples, and `fnv1a` is public for a log line

The fixed ONNX loaders and `ModelError::UnknownNetwork` represent supported
exports as tuples of a bare `u64` and a label. Consider
`KnownNetwork { fingerprint: Fingerprint, label: &'static str }`. `roest-cli/vad.rs` reads the bytes itself to log
`fnv1a(bytes)` and then calls `from_bytes`, bypassing `Silero::load`, so
`roest::fnv1a` is public from the private `onnx` module only for that log line
(and for the bench's digests), and the log shows two fingerprints of one model.
If the file hash matters `Silero` should expose it, or `network_fingerprint`
should be enough; and a `roest::digest` (or a `Digest` type at the bottom of the
graph, in roest-whisper) is the honest home for the bench's use. (vad 1.6, 3.6;
bench 4.4)

### STR-033 - `vad` is a detector and a policy sharing one namespace

`network.rs`, `file.rs` and `silero.rs` are the detector; `threshold.rs`,
`attempt.rs`, `cut.rs`, `endpoint.rs` and `clip.rs` are policy on scores, pure
functions of `&[Score]` that need no network. Split them (`vad::silero` and
`vad::decide`, or a `policy` submodule) so the decisions of CON-004 to CON-010
have an obvious home and `cut_point`, `Endpointer` and `speech_ranges` are
testable and benchable without a model; most already are, so the split is about
ownership. (vad 3.2)

### STR-034 - Smaller VAD notes

- `Endpointer::push` documents that "what it returns for later frames means
  nothing" after an end, but `Recording::push` keeps calling it if a caller
  ignores an end; the listener does not, nothing enforces it. A `Recording` that
  latches the end, or consumes itself, would make it impossible.
- `speech_ranges` refuses `max_ms` below 3 frames with `RangeTooShort`, but the
  check is `longest / 3 == 0`, so 96 ms passes and parts come out one frame
  long: correct, wasteful for any recognizer, and the error could demand more.
- `Network::run` allocates three `Vec`s per frame (`magnitudes`, each
  convolution, `gates`); with const shapes they could be fixed arrays or scratch
  in `State`, for zero allocation in the audio path.

(vad lateral)

### STR-035 - Roles are an enum in one place and three named fields everywhere else

`listen::Role { Wake, Submit, Cancel }` exists, yet `Heard { wake, submit,
cancel: bool }`, `Detectors { wake: Detector, submit: Option<Detector>, cancel:
Option<Detector> }` (with `Detectors::word(role)` matching back into the
fields), `Detectors::hear` (three hand-written `hear(Role::X, ..)` calls),
`WakeWords::new(front_end, wake, submit: Option<Word>, cancel: Option<Word>)`,
`wakeword::load(wake, submit, cancel)` and `listener::new(.., wake, submit,
cancel)` (positional, swappable) spell the roles by hand. The program has three
more role tables: `wakeword.rs` `const ROLES: [Role; 3]` with `words:
[Option<WordDiag>; 3]` "in the order of `ROLES`" found by a linear `position`,
`WakeFaults { front_end, wake, submit, cancel }` destructured from `[u32; 3]`,
and `run_probe_wakeword`'s stats keyed by `("wake" | "submit" | "cancel")` and
found by `*name == role.as_str()`. Each breaks silently if a role is added or
renamed. Proposal: a `Roles<T>` (indexed by `Role`, `get`, `iter`, `map`) owned
by `listen`: `Heard = Roles<bool>`, `WakeWords { detectors:
Roles<Option<Detector>> }` with wake required by the constructor, `WakeFaults =
Roles<u32>` plus front end, the probe stats `Roles<Option<Stats>>`. The
aggregation both `WakeDiag` and the probe do over `Observation::Score` (max
confidence, count, rises per window) could be a small library type any embedder
of `listen` wants. (wake-listen 1.2, 3.4; cli-app 1.6)

### STR-037 - Classifier inputs are flat and encoder parsing assumes a fixed export

`Classifier::score(&[f32])` checks the value count at run time. Its caller in
`wake/detector.rs` flattens a window of embeddings. Accepting `&[Embedding]`
would leave only the number of embeddings to check. In `wake/embedding.rs`,
`MaxPool` reads `pair` from `strides[0] == 2` with `v[0]` on an `Ints` that could
be empty, and `Encoder::read` ignores every unknown op (`_ => {}`); both are safe
only because `file::fixed` pins the exact export, so the fingerprint is the real
validation and the comments should say so (`v.first()` if it is ever relaxed).
(wake-listen 1.7, other)

### STR-039 - The listener's state machine has no seam of its own

`listen/listener.rs` builds only with `live`. `Ears::Scripted` is a test-only
variant in the production enum. `record` and `lose` are `pub(crate)` free
functions re-exported for the live tests. The state machine is exercised
only from `live/listener/tests.rs` through `Ears::Scripted`. Proposal: a pure
`ListenState::step(heard, probability) -> Transition`, or a trait for "hears
words and speech" that lets tests supply a fake, with the state-machine tests in
`listen`. (wake-listen 3.2, 3.6)

## Live

### STR-045 - WAV reading takes any header and fails in prose

`wav::parse` ignores `block_align` and `byte_rate`, fine for its 16 kHz mono
contract, but a wrong header is accepted silently. Errors (`"not a WAV file"`,
`"not 16 kHz mono 16-bit PCM"`) go through `crate::error` strings, so a probe
caller cannot tell "wrong format, resample it" from "truncated"; a `WavError`
costs little. `MAX_MONO_SAMPLES` also caps `pcm16_header`'s multi-channel total,
so the name is wrong for `playback/clip.rs`'s stereo use. The rate is CON-001, the
writer CON-052. (live T11, T12, lateral)

## The program's OS edges

### STR-050 - Playback's caps and paths are untyped

`AudioConfig::wake_sound: Option<String>` goes through `SoundClip::load(&str)`
to `Path::new`, and should be `PathBuf` from config down (with the other paths
of APP-001). `MAX_CLIP_SECONDS: usize` and `MAX_CLIP_SAMPLES: usize = 1_920_000`
are 10 s at 192 kHz, a relationship stated nowhere: one cap in time, or derive
the sample cap. (cli-io 1.7)

### STR-056 - The OS-edge tests and smaller flags

- `audio/tests.rs` drives capture through `pulse::tests::FakeServer`, which is
  why `pulse` exposes `pub mod tests`. Move the fake to `pulse/fake.rs` behind
  `#[cfg(test)]`; with a dedicated recording handle, capture tests could use a `trait
  Source` fake with no socket, the wire-level fake staying for `pulse`.
- Error assertions in `playback::clip::tests::oversized_wake_sound_is_refused` and
  `audio::tests::error` still match strings.
- `ydotool::tests::a_hanging_command_is_stopped` sleeps 2 s and writes into
  `target/`, the slowest unit test in scope.
- `Connection::wait_reply` recomputes the pending byte total with an iterator sum
  on every queued message (quadratic, bounded by 256 messages); keep a running
  total.
- `Connection::receive` reads into a 16 KiB stack buffer, copies into
  `self.buffer`, and `wire::take_frame` copies the payload out and `drain`s the
  front: three copies per audio packet on the audio thread, where reading in
  place would remove two. Small at 16 kHz.
- `read_audio` on a gap sends the leftover partial chunk (under 512 samples), so
  downstream must accept short chunks; it does, but chunk length is in no
  contract.
- `Capture::recv` maps a closed channel with no stored reason to `Ended`; the
  ordering (reason set before the sender drops) is correct but rests on the
  closure's drop order, stated only in a field comment.
- `RECORD_STREAM_SUSPENDED` with `false` (resumed) is silently accepted, so a
  suspend reported and un-reported before it is read is not treated as a gap:
  probably right, but a continuity decision made implicitly.

(cli-io 3.6, other)

## The program's wiring

### STR-058 - `lib.rs` is dispatch plus subcommand bodies plus the main loop

`run_probe_vad`, `run_probe_wakeword`, `run_transcribe`, `run_probe_dictation`,
the reopen loop, `Session`, config section structs and tracing init share
`lib.rs`. Split into `commands/{probe, transcribe, run}.rs` with `lib.rs` as
dispatch, and move the config section structs next to `Config` in `config.rs`.
(cli-app 3.4)

### STR-059 - New observation variants are silently never logged

`WakeDiag::observe` ends with `_ => {}` and `ListenerDiag::observe` forwards
everything it does not match to it, so a new `Observation` variant compiles and
is never logged. Match exhaustively in one place (`ListenerDiag`) and forward
only the word-related variants. (cli-app 3.6)

## The bench

### STR-062 - The bench should drive the product's types, not rebuild them

The repeated theme: the bench constructs what the product constructs (options in
CON-008, text joining in CON-034) and gets a slightly different answer each
time. The live replay and `score --live` now run the product's `Dictation`.
Rule worth adopting: the bench may choose inputs, clocks and outputs, but every
transformation of audio to text goes through a library entry point røst itself
calls. Its tests mirror the
accident: `report.rs` string-parses Lua and `cli.rs` parses `bench.toml`,
pairwise tests between copies (CON-035, CON-054) that miss the Lua `FIELDS`
lists and the kernel names. Once the binary is the source of the schema and
limits, they become "the binary's manifest is well formed" and the copies go.
(bench 4.3, 4.5)

### STR-063 - The bench's primitives

- `digest()` returns `String`, and fasit's `digest: String` is compared by
  string equality, so uppercase hex or a stray space gives a confusing mismatch:
  `Digest(u64)` with hex `Display` and a strict `Deserialize`.
- A prompt is a `String` where empty means none, a convention shared by
  `TranscribeOptions`, the CLI's vocabulary join, the `whisper_cpp` guard and
  Lua's `"none"` key: `Option<Prompt>`, non-blank by construction, lets
  `whisper_cpp` refuse `Some`.
- `Reference = Vec<Vec<Vec<String>>>` with its meaning in a comment:
  `Reference(Vec<Group>)`, `Group(Vec<Form>)`, `Form(Vec<Word>)`;
  `Counts::rank() -> (usize, usize)` is a lexicographic cost, an `Ord` `Cost`.
- `fasit.json`'s language is a `String` parsed later, and `SttConfig::language`
  in the CLI likewise is parsed only in `stt::options`, so a bad language is found
  after config parse: deserialize straight into `Language`.
- The clip file name is a `PathBuf` checked at load to have one `Normal`
  component: a `FileName` that deserializes only a bare name.
- `transcribe::ContextMode::{Fit, Full, FitThenFull}` is a `Window` plus a bool
  that `.window()` loses.
- Thread counts are `NonZeroU16` in transcribe, encode and kernel and
  `NonZeroUsize` in live: pick one.
- `cli::positions` gives every window one `Positions(n)` for parity with
  whisper.cpp, while `score` fits each window, a difference held only in
  comments: a named `AudioContext::fixed_for_clip(samples, full)` makes it
  visible at the call site.
- `median` returns the upper median for even counts, undocumented in a field
  called `*_median_us`; `transcribe.rs --show-text` returns before the JSON yet
  still runs every pass.

(bench 3, 1.6; cli-app 1.5)
