# Hunt: whisper-model (roest-whisper outside kernels/ and pool/)

Read from code only: everything in the scope, plus where the neighbours (roest::live, roest-cli,
rost-bench) use it. Nothing was changed.

The short version: the numbers are handled with care, but the crate's internal vocabulary is a
handful of bare `usize`s (samples, clip frames, window frames, positions, timestamp steps) and bare
`u32`s (text tokens, special tokens, timestamps). Most of the duplicated decisions below exist
because there is nothing to hang one answer on. The largest structural finding is that the
"which tokens may follow and how are they ranked" rule exists twice, once on a full score row and
once tiled inside the decoder's output product. A pairwise test keeps the two in step.

---

## 1. Axes that should be types

### 1.1 Time units: samples, clip frames, window frames, positions, timestamp steps, Duration

All of them are `usize` (or `Duration`), and the code converts between them by hand:

- `Window { start, encoded, remaining }` (decoding.rs): `start` is clip-relative frames,
  `encoded` and `remaining` are window-relative frames. `encoded` is always
  `FRAMES_PER_POSITION * positions`, and `Window::positions()` divides back. Tests construct
  `Window { encoded: 2600, .. }` and `encoded: 2 * FIT.positions(..)` directly
  (engine.rs `paired_windows_match_standalone...`, head.rs tests), so an odd `encoded` is
  constructible and silently truncated by `positions()`.
- `Progress::time` and `Progress::finished` (rules.rs) are window-relative frames, `Rules::time`
  turns a timestamp token into frames via `step * FRAMES_PER_POSITION`, `Rules::latest_step` is in
  timestamp steps (which happen to equal positions), `merge_endings` converts `remaining` frames
  back into steps with `div_ceil(FRAMES_PER_POSITION)`, `mask_suffix` converts `progress.time` back
  into steps with `/ FRAMES_PER_POSITION`.
- `AudioContext::positions(frames, full)` takes frames and returns positions, both `usize`; the
  unit test is literally named `audio_context_counts_positions_not_frames`, which is the tell that
  the type system does not.
- `recovery::retry` works in samples (`samples.len() / SAMPLES_PER_FRAME`), clip frames
  (`cut`, `GAP`), and `Duration` (`time_frame(last.end)`, `frame_time(cut)`).
- `Engine::transcribe_in` builds a sample range from frames by hand
  (`first * SAMPLES_PER_FRAME .. start + decoded.advance * SAMPLES_PER_FRAME`).
- `Engine::transcribe_mel` takes `range: Range<usize>` in samples, `Mel::section(first, frames)`
  takes frames, `encode(.., first_frame, positions, ..)` takes one of each, adjacent, same type.
  Swapping them compiles.
- `Error::Scores { window_start, .. }` is frames; `Work::{overlap,reused,computed}_frames` are
  frames; `WindowReport::start` is `Duration`.

Proposal: newtypes `Samples`, `Frames`, `Positions` (timestamp steps are positions, so a
`Timestamp` token decodes to `Positions`), with the conversions as the only `From`/methods.
`Window` should store `positions: Positions` and `remaining: Frames`; `encoded` becomes derived and
can no longer be odd. `Segment` times stay `Duration` at the public edge, but internally the
window-relative and clip-relative clocks deserve distinct types (see 2.4).

### 1.2 Tokens as bare `u32`

Text tokens, special tokens and timestamps are all `u32`, and "what kind of token is this" is
decided by comparing against `SpecialTokens` fields at each site (see 2.5). `draft: &[u32]` and
`Transcript::preview_tokens: Vec<u32>` cross the public API as bare ids: a caller can pass ids from
another model, a timestamp, or the end token, and `decode_one` filters them with a
`take_while(id < end_of_text)` because the type cannot. `Step::tokens`, `Text::tokens`,
`DecodedWindow::tokens` likewise.

Proposal: `SpecialTokens::classify(u32) -> Token { Text(TextId), EndOfText, Timestamp(Positions),
Other(Special) }`, done once where a token is chosen, and a `Draft` type minted only by
`Engine::preview_mel` (so a draft is provably text tokens of this engine's vocabulary).

### 1.3 Option fields whose invalid values are refused at run time

`TranscribeOptions::validate` exists to reject values a type could rule out:

- `Search::Beam { width: usize }`: 0 and > `MAX_BEAM_WIDTH` refused; `Beam { width: 1 }` is a
  second spelling of `Greedy`. A `BeamWidth` newtype (2..=8, or 1..=8 with `Greedy` dropped) makes
  it unconstructible.
- `max_tokens: Option<usize>` with `Some(0)` refused: `Option<NonZeroUsize>`.
- `AudioContext::Positions(usize)` with 0 refused, `Fit { margin, minimum }` bare `usize` pair
  (swappable): `NonZero` positions and named `Positions` fields.
- `fallback_temperatures: Vec<f32>` refused if any is not finite and positive: a `Temperature`
  newtype, and the ladder a `TemperatureLadder` that also owns the batch cap (`FALLBACK_BATCH_CAP`
  is currently applied in `Pass::stream`, separate from the list).
- `Thresholds { avg_logprob, no_speech_prob, entropy }`: three `f32`s of three different units
  (log-probability, probability, nats), NaN refused; `no_speech_prob` is a probability but 1.5 is
  accepted. Swapping `avg_logprob` and `entropy` compiles.
- `OptionError::Threshold(&'static str)` names the field by string.

### 1.4 Booleans that are really a mode

`timestamps`, `recover_missed_speech`, `max_tokens`, `fallback_temperatures` and `search` combine
into modes with rules between them, expressed as prose and run-time checks:

- "`recover_missed_speech` requires timestamps and no token limit" (options.rs doc) is not
  refused by `validate`; the combination is accepted and silently ignored in `transcribe_in`.
- A preview needs width 1, no timestamps and no fallback (`Engine::check_preview`), expressed as a
  wrapper `PreparedPreview(PreparedOptions)` built after the fact from the same open struct.

Proposal: `TranscribeOptions` holds a `Timing` enum, `Timed { recover_missed_speech: bool }` vs
`Untimed`, and `max_tokens` lives where it disables recovery (or recovery is
`Timed { recovery: Recovery | NoRecovery { max_tokens } }`). A preview becomes its own options type
(`PreviewOptions { language, prompt, audio_context, suppress_non_speech, max_tokens }`) that cannot
carry beam width, timestamps or temperatures, instead of a validated subset of the full struct.

### 1.5 `Selection::width == 0` means "sampling"

`head.rs`: `Selection { width: usize }`, `sampling()` is `width == 0`, `count()` is
`if width == 1 { 1 } else { width + 1 }`. `search.rs` `Attempt::selections` maps `Choice::Draw` to
`width: 0`. A sentinel integer standing for a variant that `Choice` already has. Carry the
enum (or a derived `Ranking` value, see 2.1).

### 1.6 Bare tuples at internal seams

- `Spectrogram::section -> Result<(Mel, usize, &[f32], bool)>`: the mel, reused frames, the sample
  slice, and "cache bypassed". The `bool` and `usize` are then patched into the report by
  `Engine::section`.
- `decode_one -> Result<(DecodedWindow, usize)>` and `decode_batch -> Vec<(DecodedWindow, usize)>`:
  the `usize` is the number of fallback attempts started.
- `recovery::retry`'s closure returns `(DecodedWindow, DecodedWindow, usize)`.
- `Pass::pair -> [(DecodedWindow, usize); 2]`.

Each `usize` is a count that ends up in `Work`. Put it in `DecodedWindow` (or a per-window `Work`)
and the tuples go.

### 1.7 Engine binding by a run-time pointer check

`PreparedOptions { identity: Arc<()> }` and `Engine::checked_options` compare `Arc::ptr_eq`, failing
with `OptionError::WrongEngine`. A lifetime-branded `PreparedOptions<'engine>` (borrowing the
engine, or `PhantomData<&'engine Engine>`) makes cross-engine use a compile error. The callers
(`roest::live::Cleaner`, `job.rs`) hold engine and options together already, so the borrow is
affordable; if a `'static` form is needed, the `Arc` can stay as the owned variant.

### 1.8 Failures that reach callers as prose

- `Error::Model(String)`: every model-file failure (wrong magic, GGUF, unsupported tensor type,
  wrong shape, missing tensor, extra tensor, non-finite values, wrong vocabulary size, wrong audio
  context, vocabulary that cannot encode) is a formatted string. `loader::read` then rewrites the
  string to prepend the path. `Vocab::encode` also returns `Error::Model` at transcription time,
  for a fault that is a property of the loaded model and should have been refused at load (or at
  `prepare_options`, which is where it fires through `prompt`). A caller cannot tell "this is a
  GGUF file, convert it" from "this file is truncated" except by parsing English.
  Proposal: `ModelError` enum with `path` carried once on the outer variant
  (`Error::Model { path, kind: ModelError }`), so the path is not glued on by string formatting.
- `roest::vad` has its own `Error::Model(String)` with the same shape; worth one convention.

### 1.9 Lateral: a non-cancellation reported as `Cancelled`

`roest::live::filter::Cleaner::final_text` returns `Err(Error::Cancelled)` when the job is a
preview ("A preview has no final text and gives `Error::Cancelled`"). `roest-cli/src/pipeline.rs`
maps `Error::Cancelled` to `None`, and `rost-bench/src/live.rs` only treats it as a cancel when
`job.cancelled()`. So one variant means two things and callers disambiguate by side channels.
Either the type should make "final text of a preview" unrepresentable (a `FinalJob` type), or it
needs its own outcome.

---

## 2. Decisions made in more than one place

### 2.1 Which tokens may follow, and which are the candidates (two implementations)

Question: given a score row, a `Progress` and a choice of search, what is the normaliser
(log-sum-exp of allowed tokens), do timestamps as a group beat words, and which top-k tokens are
candidates?

Sites:
- `Rules::restrict` (rules.rs) on a full row: `mask_suffix`, `log_sum_exp` of words and times,
  `if all_times > likeliest { words.fill(-inf) }`.
- `search.rs` `Attempt::pick`: candidate count `likeliest(scores, 1)` for width 1,
  `merge_endings` then `likeliest(scores, width + 1)` otherwise.
- `head.rs` `Tiles::score` + `Selection::finish`: the same rule re-derived over 1024-token tiles,
  with `stamps_only = row.times > row.max`, the normaliser rebuilt from per-tile exponentiated
  lanes, `count()` as `width == 1 ? 1 : width + 1`, and `merge_endings` gated on `width > 1`.
- `Tiles::score` also skips every word tile when all requests are `Last::Closing`, which is a
  third restatement of `mask_words`' "after a closing timestamp no word may follow".
- `Decoder::forward` decides per call whether the fused path applies at all
  (`fused = level != Scalar && all requests share the isa && any is not sampling`).

They agree today, held by `tiles_match_raw_probabilities_and_ties_including_mixed_draws`, which
exercises one vocabulary size, one `Window`, `time: 10`, `finished: None` and a few widths. It
cannot catch drift in states it does not build (for instance `finished: Some(..)`, which changes
`merge_endings`, or `suppress_non_speech: true`, which changes `mask_words`).

Owner: one ranking function over "a row presented as tiles", where the slow path is the one-tile
case. `Rules` should own the whole answer (mask, group rule, normaliser, candidate count from a
`Ranking { count, merge_endings }` derived once from `Choice`), and the fused path should only
supply tiles. Then `search.rs` never re-decides the count, and `head.rs` contains product tiling
only. If bit-exactness between the two summation orders is the reason for two paths, make the
slow path use the tiled summation too, so there is one order.

### 2.2 Whether a draft may be used (preview eligibility)

Question: may this decode verify draft tokens from an earlier preview?

Sites:
- `Engine::check_preview`: width 1, timestamps off, no fallback.
- `decode_one`: `!draft.is_empty() && width == 1 && fallback_temperatures.is_empty()`. Does not
  check timestamps: already disagrees with `check_preview`. Unreachable today only because the
  public entry point is `preview_mel`.
- `transcribe_in`: `draft.filter(|_| first == 0)`, only the first window.
- `decode_window_with_draft` doc: "Wider beams and searches with fallback ignore the draft."

Owner: the preview options type of 1.4. If the type cannot express width, timestamps or fallback,
`decode_one` has nothing to re-check.

### 2.3 Whether a window is eligible for missed-speech recovery

Question: should the engine try to split this window?

Sites:
- `transcribe_in`: `recover_missed_speech && timestamps && max_tokens.is_none() &&
  advance == longest_advance() && last token == end_of_text`.
- `TranscribeOptions::recover_missed_speech` doc and `Engine::transcribe` doc each restate the
  option half of it in prose.
- `recovery::retry`: a second gate (`frames < 3 * GAP`, gap after last segment `< GAP`, `pause`).

The option half (`recover && timestamps && no max_tokens`) is a property of the prepared options,
recomputed per window. Owner: `PreparedOptions` resolves it once (or the `Timing` type of 1.4
makes it structural), and `recovery` owns the per-window half, including the
"ended at the end token with the longest advance" test that currently sits in the engine.

### 2.4 Moving segments from a window's clock to the clip's clock

Question: how does a window-relative segment become clip-relative?

Sites:
- `transcribe_windows`: `segment.start += frame_time(first)` for each window.
- `recovery::retry`: `segment.start += frame_time(cut)` for the right half.
- `transcribe_in`: `decoded.report.start = frame_time(first)`.
- `segments::cut`: clamps window-relative times to `longest_advance`.

Both offset sites mutate the same `Segment` type, which is window-relative in `DecodedWindow` and
clip-relative in `Transcript` (doc comments say which). Owner: a `WindowSegments` type with one
`fn at(self, offset: Frames) -> Vec<Segment>`; better, keep segments in frames until
`Transcript` is built.

### 2.5 What kind of token an id is

Question: is this id text, the end token, a timestamp, or another special token?

Sites: `Rules::time` (`checked_sub(timestamp_begin)`), `Vocab::piece` (`id >= end_of_text` gives
no bytes), `Vocab::find` and `Vocab::new` (`0..end_of_text`), `decode_one` draft filter
(`id < end_of_text`), `Rules::mask_suffix` and `merge_endings` (index arithmetic around
`end_of_text` and `timestamps()`), `Text::counted` (`last == end_of_text`), `transcribe_in`
(`tokens.last() == Some(&end_of_text)`), `Tiles::score` (`end_of_text / WORDS` picks the suffix
tile on the assumption that the end token and all timestamps share the last tile). That last one
is an unchecked layout assumption: it holds for 51864..51866 vocabularies and 1024-wide tiles,
nothing asserts it. Owner: `SpecialTokens::classify` (1.2), plus a const or load-time assert for
the tile assumption.

### 2.6 "What is left is too short to hold speech"

Question: does the remaining audio after a frame count as the end of the clip?

Sites: `transcribe_windows` (`frames - first > TOO_SHORT` starts a window),
`Rules::is_clip_end` (`time + TOO_SHORT >= remaining`), `Rules::merge_endings`
(`remaining.saturating_sub(TOO_SHORT).div_ceil(FRAMES_PER_POSITION)` as the first clip-ending
timestamp step), `search.rs` `Search::stop` and `segments::cut` both call `is_clip_end`. Three
formulas in two units for one predicate; they agree (checked by hand: all reduce to
`remaining - t <= 10` frames). Owner: `Window::is_clip_end(Frames)` and
`Window::first_clip_end_step() -> Positions`, derived from each other.

### 2.7 The full audio context: constant and model field

Question: how many positions does a full window have?

Sites: `WINDOW_POSITIONS` (lib.rs), `Dims::audio_context` (from the file), `check_contexts` in
loader/file.rs which refuses any file where they differ, then every call site threads
`full = model.dims.audio_context` through `AudioContext::positions(frames, full)`,
`Window::for_remaining(.., full)`, `Pass::pair`, rost-bench, while `roest::live::policy` and
`mel::BATCH_FRAMES` use the constant. `OptionError::ZeroFullAudioContext` exists for a value the
loader makes impossible. Also implied but not checked: `SpecialTokens::for_vocab_size` produces
exactly `WINDOW_POSITIONS + 1` timestamps (only the vocab unit test asserts `+ 1501`); `Rules`
relies on it via `latest_step = window.positions()`.

Owner: pick one. Since the loader already guarantees it, delete the `full` parameter and
`ZeroFullAudioContext`, keep the constant, and make `check_contexts` also assert the timestamp
count from `SpecialTokens` equals `WINDOW_POSITIONS + 1`. (The alternative, making the model
the owner, means `roest::live` must size pieces from a loaded engine, which the loader comment
says is deliberately avoided.)

### 2.8 Whether an audio context is valid

Sites: `TranscribeOptions::validate` (`Positions(0)`), `AudioContext::positions`
(`Positions(n)` outside `1..=full`, `full == 0`), `Engine::prepare_options`
(calls `positions(0, full)` purely to trigger the second check). Three places, of which the
middle one is the real one. With 1.3's `NonZero` and 2.7's fixed full context, it collapses to a
const range check at construction.

### 2.9 The plausible speech rate: same question, two crates, two units

Question: is this text too long to have been said in this much audio?

Sites:
- `roest_whisper::engine::recovery::credible`: `letters * FRAMES_PER_SECOND <= frames *
  MAX_LETTERS_PER_SECOND`, letters by `char::is_alphanumeric`.
- `roest::live::filter::is_impossibly_long`: `letters(text) * SAMPLE_RATE >
  MAX_LETTERS_PER_SECOND * n_samples`, with its own `letters` (same `is_alphanumeric` count).

They share the constant but each re-implements the count and the comparison, in frames vs samples.
They agree on the boundary today (`<=` vs `>` of the same ratio). Owner: one public function in
roest-whisper, `fn is_plausible_speech(text: &str, duration: Duration) -> bool` (or taking
`Samples`), used by both.

### 2.10 The sample rate

`SAMPLE_RATE` is defined four times: `roest_whisper` (`usize`), `roest::vad` (`usize`),
`roest::wake` (`usize`), `roest::wav` (`u32`). They must agree for the pipeline to work and
nothing links them. roest-whisper is the one dependency all of `roest` may use (only via `live`,
though); a tiny shared constant (or `roest::vad` and `roest::wake` asserting equality where
`live` joins them) closes it. The `u32` in `wav` is the file format's width and can be a cast of
the shared one.

### 2.11 The prompt's shape, counted twice

`loader::file::check_contexts` hard-codes the prompt length (4 multilingual, 2 English) to refuse
models with no room for text; `decoding::prompt` builds the actual prompt (start, language,
transcribe, no-timestamps, optionally the caller's text) and checks it against the context again
(`OptionError::TextContext`). If the prompt gains a token (say a translate task), the loader's
count drifts silently. Owner: `decoding::prompt`'s shape, exposed as
`SpecialTokens::minimal_prompt_len(timestamps)` used by both.

### 2.12 Things that look duplicated but are deliberate chokepoints

- Beam width is checked in `validate` (against `MAX_BEAM_WIDTH`) and in `Session::new` (against
  `model.max_beams()`): the second guards `TokenModel` implementors, fine.
- `MelFilters::validate` is called on every `log_mel` and on every cache reset, after the loader
  has checked them: a chokepoint only because the fields are `pub`. Make the fields private and
  construct validated, and the per-call check (and the per-call `PartialEq` of the full weight
  vector in `Spectrogram::section`) goes away.

---

## 3. Structure

### 3.1 The scoring head is in the wrong module, and makes a cycle

`decoding/head.rs` holds `Tiles` (which lives in `decoder::Storage` and is driven from
`Decoder::forward` inside the output product) and `Selection` (which `TokenModel::step_search`
takes). So `decoder` depends on `decoding`, `decoding` depends on `token_model`, and `token_model`
names `decoding::Selection`. The trait that exists to separate search from network carries a
search type into the network. Combined with 2.1, the real seam is a third component, "rank a row
under `Rules`", that both the product-fused path and the plain path call. Move `Rules`, `Progress`,
`Ranking` and the tiled ranking into a `scoring` module below both `decoder` and `decoding`;
`TokenModel::step` then returns per-row `Scored::{Ranked(Ranked), Raw}` rather than leaving
`logits(row)` to panic for rows the fused path answered (`scored = 0` in `forward`). The positional
coupling `requests[offset].sampling()` in `forward` (requests indexed by row offset across streams)
becomes a property of the returned value.

### 3.2 `WeightFormat` is owned by `engine`, used by `loader`

`loader.rs` imports `crate::engine::WeightFormat`: the lower layer depends on the top one. It is a
loader/model concept. Move it to `model` (or `loader`) and re-export.

### 3.3 Options are resolved per call instead of once

`PreparedOptions` holds the raw `TranscribeOptions` and a tokenised prompt; everything derived is
recomputed per window or per call: recovery eligibility (2.3), draft eligibility (2.2), decoder
capacity (`Pass::stream`: `width.max(fallbacks.min(FALLBACK_BATCH_CAP))`), the temperature batch
size (`Session::next` uses `model.max_beams()`, which is that capacity, by a different route), and
the token room (`Session::new` `context_limit - prompt`; `decode_one` draft room
`(context_limit - len).min(max_tokens)`; `Search::stop` checks both separately). A resolved
`Plan` built in `prepare_options` with these as fields would be the single owner, and the open
`TranscribeOptions` would only be the input to it.

### 3.4 Report assembly is spread over four functions

`TranscriptionReport` is built in `transcribe_in`, then `transcribe_mel_in_workspace` overwrites
`work.computed_frames`, then `Engine::section` overwrites `mel_cache_bypassed`, `reused_frames`
and does `computed_frames -= reused`. `preview_tokens` is a `Transcript` field that is empty for
everything except previews, and `Transcript` is also what ordinary callers get. Proposal: the
mel stage returns a `MelWork { computed, reused, bypassed }` value, the window loop returns
`Work`, and the report is assembled once. Previews return their own type carrying the draft
(1.2), so `Transcript` loses `preview_tokens`.

### 3.5 mel.rs does four jobs

Filter bank validation, the `Mel` value, the streaming `Spectrogram` cache (a mutex with
`try_lock`, a prefix, running peaks), and a hand-written Stockham FFT. The cache is the only part
with concurrency and the only part with subtle correctness (stable-frame arithmetic, peaks
prefix). Split into `mel/fft.rs`, `mel/filters.rs`, `mel/spectrogram.rs`. Also `Spectrogram` is
owned by roest-whisper but its only production user is `roest::live`; it is right here because it
must share `transform` and `scaled`, but its API (`append`, sample ranges) is the live layer's.

### 3.6 engine.rs mixes the window loop, recovery wiring, batching and the workspace pool

`Engine` (public API, workspace pool), `Pass` (encode-and-build-decoder, the pair batch),
`transcribe_windows` (the clip loop), and the recovery gate are in one file with about 470 lines of
tests. `transcribe_windows` is a pure function with its own tests and is the natural `window loop`
module; `Pass` belongs beside `decode_batch`. `recovery` is already split out, but receives its
inputs through a closure built in the engine, which is why the gate (2.3) stays in the engine.

### 3.7 The public surface is every module

`lib.rs` makes all modules `pub` "so that benchmarks and comparisons can run one stage at a time".
That publishes `Window`'s fields, `EncoderState::positions`, `Decoder::new`, `BeamCache`, `Dims`,
`Model`'s weights, `SpecialTokens`'s fields, `Mel::copy_window`. The crate is being prepared for
crates.io and is shared with a second program; anything public becomes something that cannot be
tightened (1.1, 1.2 and 3.1 all change these types). Put the stage-by-stage API behind a
`stages` (or `unstable`) feature used by rost-bench, and keep the default surface to what lib.rs
re-exports.

### 3.8 Two decoding entry points that exist only for tests

`decode_window` and `decode_window_with_draft` are `#[cfg(test)]`; production goes through
`decode_one` with a `Prepared`. The tests therefore exercise a path that builds the prompt itself
from `model.context_limit()`, while production builds it from `dims.text_context` in
`prepare_options`. They agree because the decoder's capacity comes from the positional embedding
length, which the loader ties to `text_context`; if a test model differed, the tests would cover a
different prompt limit. Tests should go through `Prepared` too.

### 3.9 Test layout

`decoding/tests.rs` and `engine/recovery/tests.rs` are separate files while `engine.rs`,
`decoder.rs` and `mel.rs` keep large inline test modules; the split follows file length, not
design. `encoder/reference.rs` is a test-only reference model used by decoder tests too
(`crate::encoder::reference::Tiny`), so the decoder's tests depend on the encoder module's test
code. A crate-level `#[cfg(test)] mod reference` (the tiny model of both halves) would follow the
real dependency.

---

## 4. Smaller things noticed on the way

- `recovery::GAP = 300` is "three seconds in mel frames" as a literal, while its neighbours are
  derived from `FRAMES_PER_SECOND`.
- `Spectrogram::section` compares `MelFilters` by value (`&p.filters == filters`, about 16k floats
  for 80 bins) on every call, and clones them into the cache. An identity (the engine's filters
  never change) would do.
- `Prefix::start` keys the cache on the range start, so a caller alternating between two starts
  recomputes everything each time; fine for the live use, worth a doc line on the type.
- `Engine::section` does `computed_frames -= reused` on a `usize`; correct because
  `reused <= stable <= stored`, but only by the arithmetic in another module.
- `Random::for_attempt(i, context)` seeds by `INCREMENT * i * context`, so the reproducibility of
  fallback draws depends on `context_limit`; a different text context gives different samples for
  the same ladder index. Probably intended, not documented on the option.
- `TranscribeOptions::validate` accepts `no_speech_prob` outside `0..=1` and any `avg_logprob`
  sign, so "never drop" or "always fall back" are spelled as out-of-range floats (the engine tests
  use `avg_logprob = INFINITY`, `no_speech_prob = 1.0` exactly that way). If those are wanted
  behaviours, they deserve names.
- `Search::Beam { width }` doc says candidates are the likeliest continuations, "not random draws
  as in whisper.cpp", so beam results are not comparable with whisper.cpp's beam mode; rost-bench
  comparisons should say so.
- `Error::Threads` is the pool's failure in the crate's top-level error, fine, but `Compute::new`
  is called in `Engine::load` before the model is read, so a bad model path still spawns and tears
  down a thread pool first.
