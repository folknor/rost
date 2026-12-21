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

### STR-001 - Split `KeyValues` by role, so each role holds only the storage it can have

`key_values.rs` (about 960 lines) is one type for four jobs: the encoder window
cache (`store_window`, parallel scatter, f32), the cross-attention audio cache
(`audio_heads` / `AudioHead`, bf16 or f32, written once per window by
`Gemm::audio`, `with_format`), the decoder text prefix (`parts` / `finish` /
`Part`, `copy_from`), and the beam machinery (`panel`, `step_table`,
`append_row`, `Branches`). Each role's limits are enforced at run time:
`Format::{F32, Bf16}` is a runtime field of `Shape`, and `append_row` ("text
caches use f32"), `flash_body` ("encoder self-attention uses f32"),
`score_panels` and `sum_panels` (`let Lines::Floats(data) = panel.lines() else
unreachable!()`), `KeyValues::row` and `copy_from` all `unreachable!` on the
other format. Storage is picked by format and layout together in `with_format`
(`format == Bf16 && lanes == LINE`; bf16 in the scalar layout is rounded f32) and
re-read by `write_head`. Proposal: a shared `Layout` plus `Storage` core (see
CON-040) with thin role types `WindowCache`, `AudioCache<F>`, `TextCache` and
`StepTable`, or `KeyValues<S: Storage>` with `S = F32Lines | Bf16Lines |
F32Rows`, which turns the `unreachable!` arms into type errors and moves
`Branches` (beam-history knowledge) next to `beams.rs`, its only builder. The
`parts()`/`finish()` two-call contract is in WSP-013. (whisper-kernels 1.2, 3.2)

### STR-002 - Two 16-bit float formats share the word "half"

`buffer::Half`, `to_half` and `from_half` are bfloat16 (the upper 16 bits of an
f32); `q5_0::f16_to_f32` and `Simd::scales` are IEEE binary16; `Simd::load_half`
loads bf16. Rename to `Bf16`/`Bf16Line`/`to_bf16` and `F16`, or better give both
newtypes (`Bf16(u16)`, `F16(u16)`) so a q5_0 scale cannot be passed to
`from_half`. Likewise three enums named `Format` or close to it:
`kernels::Format` (cache f32/bf16, which should be `CacheFormat`),
`encoder::reference`'s test `Format` (F32/Q5_0) and `engine::WeightFormat`.
(whisper-kernels 1.3, 4.9)

### STR-003 - Positions, lanes, lines, chunks, floats and blocks are all `usize` in the kernels

`window::Inputs::blocks(len)` takes a float count and divides by `BLOCK`, while
`buffer::with_inputs(len)` takes a block count. `KeyValues` mixes positions,
chunks (`position / lanes`), lines (`/ LINE`), floats (`shape.chunk()`) and
`Half` words. `width` means per-head width (`KeyValues::width`, `Gemm::audio`,
`Batch::width`), row width (`Rows::width`), output width (`Gemm::write`) and a
pool tile width; `stride` means blocks per row in `gemm.rs`, values between rows
in `Rows`, and lines between segments in `vector::Panel`; `per_row` is
`gemm.rs`'s `stride`. `KeyValues::new(isa, heads, state, capacity)`,
`Rows::new(data, count, width, stride)` and `vector::integer_products(inputs,
stride, skip, groups, sums)` take three or four swappable `usize`. Proposal:
kernel-internal newtypes `Positions`, `Blocks` (q5_0 blocks of 32) and `Lines`
(16-float lines) carrying the conversions, a `CacheShape` builder with named
fields, and `Rows::strided { count, width, stride }`. (whisper-kernels 1.4)

### STR-004 - `Run` and `Seen` are public structs validated on every call

`Run { source, queries, seen }` has `pub` fields, and `Compute::check_runs`
validates heads, the `Isa`, `most_seen` and branch `check` on every `attention`
and `add_attention`; `Seen::Causal { before }` saturates on overflow "so that it
is refused", a validity check inside arithmetic. Build `Run`s through
constructors on the cache (`cache.all()`, `cache.causal(before, queries)`,
`branches.run(...)`) so `check_runs` shrinks to the cross-run invariant (equal
heads). Related: `Branches::len` adds `+ 1` for "the newest table, which the
projection is still writing", resolved by `past.get(i).unwrap_or(current)`, so
any position past `past.len()` silently reads `current`; an explicit `i ==
past.len()` check with an assert would catch misuse. (whisper-kernels 1.5, 4.8)

### STR-005 - A matrix's input format is a property of its weights, checked by hand

`gemm::Input::{Floats, Blocks}` and `takes_blocks(layer)` must agree:
`Gemm::new` asserts it both ways, `Gemm::write` `unreachable!`s on `Blocks`
under scalar, `Gemm::strip` has a `_ => unreachable!` arm. If `Matrix` exposed
`type Input` (`PanelMatrix<F32>` takes `Rows`, `PanelMatrix<Q5_0>` takes
`&[InputBlock]`), the pairing would be a type fact. `Epilogue::Gelu` for
`gelu_blocks` shows the epilogue and the output format are one axis ("what the
next consumer wants") split over two mechanisms. (whisper-kernels 1.6)

### STR-006 - Matrix construction failures are prose

`Matrix::from_f32` and `from_q5_0` return `Error::Model(String)` for wrong
sizes, non-whole blocks and non-finite scales; the loader could branch on these
(a corrupt file against an unsupported shape). A `MatrixError { Shape { rows,
cols, len }, PartialBlock { cols }, NonFiniteScale { block } }` costs little and
says which block. See STR-017 for the model errors around it.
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

With the backend split of WSP-008, the router becomes a trait and `mod.rs` keeps
`Rows`, `Linear`, `LayerNorm`, `Epilogue` and a thin `Compute`.
`Isa::gelu/softmax/log_sum_exp` as inherent methods on the proof type belong on
the backend. `products.rs` has `impl Compute { fn logits }` made for
`decoding/head.rs`, and together with `pub(crate) use vector::{accumulate,
relative}` and `with_floats` exported to `head.rs`, the decoding layer reaches
raw `vector::` entries and the thread-local scratch; that should be one named
kernel operation ("tiled logits with a consumer") on the backend.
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
  `received`, `Boundary::open()` and `preview::{PREFER, ROLL, LIMIT}`; `u64`
  samples in `Listener::position` and the observer's `at`; `u32` ms in
  `EndpointOptions` and `ClipOptions`; `f32` seconds in `roest_cli::seconds`.
  `preview.rs` writes `frames[(start - open) / FRAME_SAMPLES..(through - open) /
  FRAME_SAMPLES]`, sample offsets in, frames indexed; `text.rs` and `preview.rs`
  write `open + at * FRAME_SAMPLES`. `cut_point` takes `earliest` in frames while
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

Text tokens, special tokens and timestamps are all `u32`, classified by
comparing against `SpecialTokens` fields at each site (CON-029). `draft: &[u32]`
and `Transcript::preview_tokens: Vec<u32>` cross the public API as bare ids, so a
caller can pass ids from another model, a timestamp or the end token, and
`decode_one` filters them with `take_while(id < end_of_text)`. `Step::tokens`,
`Text::tokens` and `DecodedWindow::tokens` likewise. Proposal:
`SpecialTokens::classify` done once where a token is chosen, and a `Draft`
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

### STR-014 - `Selection::width == 0` means "sampling"

`head.rs` `Selection { width: usize }`, `sampling()` is `width == 0`, `count()`
is `if width == 1 { 1 } else { width + 1 }`, and `Attempt::selections` maps
`Choice::Draw` to `width: 0`: a sentinel integer for a variant `Choice` already
has. Carry the enum, or the `Ranking` of CON-025. (whisper-model 1.5)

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

### STR-017 - Whisper model failures are prose, with the path glued on by formatting

`Error::Model(String)` covers wrong magic, GGUF, unsupported tensor type, wrong
shape, missing or extra tensor, non-finite values, wrong vocabulary size, wrong
audio context, and a vocabulary that cannot encode; `loader::read` rewrites the
string to prepend the path. `Vocab::encode` returns `Error::Model` at
transcription time (through `prompt` in `prepare_options`) for a fault that is a
property of the loaded model and should be refused at load. A caller cannot tell
"this is a GGUF file, convert it" from "this file is truncated" except by
parsing English. Proposal: `Error::Model { path, kind: ModelError }`. One
convention with `roest`'s loaders is CON-012. (whisper-model 1.8)

### STR-018 - A job's kind is a `bool`, and one error variant means two things

`Job { preview: bool }`, and `TextState::apply`, `apply_preview`, `apply_final`,
`fail_final`, `Job::run`, `Job::run_final` (a `debug_assert`),
`Cleaner::final_text`, `live_test::worker`, `live_test::collect` (`Err(_) if
job.is_preview() => retry`) and the bench's `report_decode` all branch on
`is_preview()`, and the API has to define each wrong pairing ("a preview given to
`apply_final` is released"). `Cleaner::final_text` returns `Err(Error::Cancelled)`
for a preview, a type misuse reported as a cancellation, which
`roest-cli/src/pipeline.rs` maps to `None` while `rost-bench/src/live.rs` treats
it as a cancel only when `job.cancelled()`, so callers disambiguate by side
channels. Proposal: `Live::job()` returns `enum Job { Final(FinalJob),
Preview(PreviewJob) }`, with `PreviewJob::run(engine, &PreparedPreview)` and
`FinalJob::run(engine, &PreparedOptions)` replacing the pair of tuples that makes
every final caller build a preview engine too, and `final_text(&FinalJob, ..)`.
The six ways a job comes back are VL-010. (live T1, lateral; whisper-model 1.9)

### STR-019 - The scoring head is in the wrong module and makes a cycle

`decoding/head.rs` holds `Tiles` (living in `decoder::Storage` and driven from
`Decoder::forward` inside the output product) and `Selection` (taken by
`TokenModel::step_search`), so `decoder` depends on `decoding`, `decoding` on
`token_model`, and `token_model` names `decoding::Selection`: the trait meant to
separate search from network carries a search type into the network. With
CON-025 the seam is a third component, "rank a row under `Rules`". Move `Rules`,
`Progress`, `Ranking` and the tiled ranking into a `scoring` module below both
`decoder` and `decoding`; `TokenModel::step` returns per-row
`Scored::{Ranked(Ranked), Raw}` instead of leaving `logits(row)` to panic for
rows the fused path answered (`scored = 0` in `forward`), and the positional
coupling `requests[offset].sampling()` (requests indexed by row offset across
streams) becomes a property of the returned value. (whisper-model 3.1)

### STR-020 - `WeightFormat` is owned by `engine` and used by `loader`

`loader.rs` imports `crate::engine::WeightFormat`: the lower layer depends on the
top one. Move it to `model` or `loader` and re-export. (whisper-model 3.2)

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

### STR-023 - `mel.rs` does four jobs

Filter-bank validation, the `Mel` value, the streaming `Spectrogram` cache (a
mutex with `try_lock`, a prefix, running peaks) and a hand-written Stockham FFT.
The cache is the only part with concurrency and subtle correctness (stable-frame
arithmetic, the peaks prefix). Split into `mel/fft.rs`, `mel/filters.rs` and
`mel/spectrogram.rs`. `Spectrogram` is owned here because it must share
`transform` and `scaled`, but its API (`append`, sample ranges) is the live
layer's, its only production user. `MelFilters::validate` runs on every
`log_mel` and every cache reset after the loader checked them, a chokepoint only
because the fields are `pub`: make them private and validated at construction.
`Prefix::start` keys the cache on the range start, so a caller alternating two
starts recomputes everything; worth a doc line. The per-call filter comparison
and growth are in WSP-010 and WSP-011. (whisper-model 3.5, 2.12, 4)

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
with a second program, and STR-011, STR-012 and STR-019 all change these types.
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
`"cancel word"`, and `Listener::audio_lost(reason: &'static str)` lets the
caller mint more (`"the file ended"`, `"the audio was interrupted"`, `"the audio
stopped"`, `"lost"`). `listen::Event::{Finished, Abandoned}` and
`live::ListenerEvent::{Finished, Abandoned}` copy it through; `pipeline.rs`,
`probe-dictation` and `live_test.rs` can only print it; tests in `pipeline.rs`
build `Event::Abandoned { reason: "cancel word" }` and `live/listener/tests.rs`
asserts `reason: "submit word"`, so a typo in `record()` compiles. "The VAD keeps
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

It mixes load failures (`Io`, `UnknownNetwork`, `Damaged`, `NonFiniteWeight`,
`Model`), option failures (`Options`) and per-frame failures (`Audio`,
`Diverged`); `Stream::push` can return only the last two but its signature says
any of eight, and `Threshold::new` returns the whole `Error`, not `OptionError`.
Proposal: `LoadError`, `OptionError` (the return type of `Threshold::new` and
`speech_ranges`) and `FrameError { Audio, Diverged }`, so `Stream::push ->
Result<Probability, FrameError>` and `Observation::VadFailed` and
`Event::DetectorFailed` carry a `FrameError`. In the same area:
`Error::Model(String)` is prose for four facts (no 16 kHz graph, weight missing,
weight duplicated, fails the silence self-test); `Silero::from_bytes` maps
whatever the self-test returns to `Model("it cannot even tell silence")`,
dropping whether it diverged; and `onnx::Tensor::finite_floats` reports a shape
mismatch as `ErrorKind::Invalid`, which `vad/file.rs` turns into
`Error::Damaged`, though a well-formed file of another shape is not damaged
(unreachable today, the fingerprint covers shapes). The bench's dependence on
the variants is CON-058, the shared loader error CON-012. (vad 1.4)

### STR-031 - Known networks are bare tuples, and `fnv1a` is public for a log line

`KNOWN: [(u64, &str); 4]` and `wake::file::fixed(file, expected: u64, name:
&str)` use a bare `u64` plus a label, and `Error::UnknownNetwork { supported:
String }` is a pre-joined list. A `KnownNetwork { fingerprint: Fingerprint,
label: &'static str }` with `supported: &'static [KnownNetwork]` keeps it
structured for a caller. `roest-cli/vad.rs` reads the bytes itself to log
`fnv1a(bytes)` and then calls `from_bytes`, bypassing `Silero::load`, so
`roest::fnv1a` is public from the private `onnx` module only for that log line
(and for the bench's digests), and the log shows two fingerprints of one model.
If the file hash matters `Silero` should expose it, or `network_fingerprint`
should be enough; and a `roest::digest` (or a `Digest` type at the bottom of the
graph, in roest-whisper) is the honest home for the bench's use. (vad 1.6, 3.6;
bench 4.4)

### STR-032 - Give the recording its own module, and put the queries `live` asks on `Boundary`

`segmentation.rs` sits at the crate root behind the `vad` feature with
`allow(dead_code)` unless both `live` and `listen` are on: a boundary that
follows the feature matrix, not a seam. It knows Whisper's 30 s window
(`PIECE_FRAMES`) and submit-word rules (`MIN_WORD_GAP`, `MAX_WORD_FRAMES`,
`remove_last_word`), though the VAD module doc says it "knows nothing about ...
speech to text". `Boundary` exposes `audio()`, `open()`, `ended()`,
`probabilities()`, `threshold()`, `is_quiet()`, `is_speech()`,
`proposed_cut()`, `last_word_start()` and `cut()` as `pub(crate)` so
`live/text.rs` and `live/preview.rs` can re-derive the cut stability rule, the
audibility rules (CON-005) and their own cut windows (`preview.rs` calls
`cut_point` on `boundary.probabilities()` with `boundary.threshold()`): state in
`Boundary`, behaviour over three files. `Boundary` has two modes picked by
`RecordingHook::RETAIN` (`take_piece` drains, `cut` keeps so ranges stay
absolute), so `Sealed.range` means different things by which was called.

Proposal: a `roest::recording` module (its own feature, needed by `listen` and
`live`) owning `Boundary`, `Recording`, the piece constants derived from
`LONGEST_CLIP` (CON-008), the submit-word rule and every "is this span audible /
is this cut stable" query (`has_speech(Frame..Frame)`, `pause_before(Sample)`,
`candidate_end()`), with ranges always absolute (a `Samples` offset from the
recording start plus `released: Samples` for the drained prefix). If STR-039
unifies the listener on ranges, `Recording` becomes the listener's private
recording and `Boundary` the part `live` shares; name that split in the tree
(`listen::recording` plus a shared `segment`) rather than gating dead code.
`vad` then really knows nothing about pieces. (vad 3.1; wake-listen 3.5; live
S3)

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
cancel: bool }`, `WakeWords { wake: Detector, submit: Option<Detector>, cancel:
Option<Detector> }` (with `WakeWords::word(role)` matching back into the
fields), `WakeWords::hear` (three hand-written `hear(Role::X, ..)` calls),
`WakeWords::new(extractor, wake, submit: Option<Word>, cancel: Option<Word>)`,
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

### STR-036 - `WakeWords` keeps a clock the listener ignores

`WakeWords::process` keeps its own `fed` counter, while `WakeWords::hear` (used
by `Listener`) takes the listener's `at` and ignores `fed`, which is silently
stale inside a listener; a caller mixing the two gets positions that disagree.
Either `WakeWords` owns the clock and the listener reads it, or it is always
passed in. (wake-listen 1.6, 3.3)

### STR-037 - Classifier windows are flat slices, and `Detector` keeps state in step by hand

`Classifier::score(&[f32])` checks `input.len() == window * DIM` at run time and
`Detector` keeps a flat `Vec<f32>` it drains; `&[Embedding]` (with
`as_flattened` inside) leaves only the count to check. `Detector::score`'s error
context computes `frames_seen - classifier_window`, safe because the buffer is
full there, but resting on `frames_seen` and the buffer being reset together;
store the window start instead. `Detector` caches `classifier_window` from
`word.window()`, which cannot drift and is unnecessary. In `wake/embedding.rs`,
`MaxPool` reads `pair` from `strides[0] == 2` with `v[0]` on an `Ints` that could
be empty, and `Encoder::read` ignores every unknown op (`_ => {}`); both are safe
only because `file::fixed` pins the exact export, so the fingerprint is the real
validation and the comments should say so (`v.first()` if it is ever relaxed).
(wake-listen 1.7, other)

### STR-038 - Move the streaming openWakeWord front end into `wake`

How 16 kHz audio becomes embeddings is decided in two files:
`listen/embedding.rs` (`HISTORY = SAMPLES - HOP`, `consume_hops`, the PCM-16
scale and rounding, the buffered audio and the hop-end arithmetic) and
`wake/embedding.rs` (`INITIAL_MEL_FRAMES_TO_SKIP`, `first_hop`, mel
normalization, the encoder's row history); `wake/mel.rs` documents a
precondition ("already rounded to the PCM16 range") that only `listen`
enforces; `EmbeddingExtractor::reset` clears its buffer and calls
`Encoder::reset`. The extractor has no listener logic, is described as "stages
1-2 of openWakeWord", and the CLI's DTW enrollment uses it with no listener.
Move it, with `HISTORY`, `consume_hops`, the PCM-16 scaling and
`ModelIdentity`, into `wake` as `wake::FrontEnd`, and make `Mel` and `Encoder`
`pub(crate)`: `wake` becomes "bytes in, embeddings with positions out" plus
`Classifier`, the cross-module preconditions turn private, `listen` depends on
`wake` through one type, and the `EMBEDDING_DIM` alias goes. Consider moving
`Detector` and `RisingEdge` too, as `wake::Detector`, leaving
`listen::WakeWords` only the role mapping and the observer protocol. Its tests
move with it. (wake-listen 2.3, 3.1, 3.3, 3.6)

### STR-039 - The listener carries `live`'s needs as a second mode in every path

`RecordingHook` with `const RETAIN: bool` makes `record()` and `finish()` branch
on whether `live` is reading: with it, pieces and the final audio are empty and
reached by ranges through `Boundary`/`Sealed`; without it, audio is moved out.
`Ears::Scripted` is a test-only variant in the production enum
(`#[cfg(all(test, feature = "live"))]`, with `irrefutable_let_patterns` allows
on production paths); `recording()`, `waiting_samples()` and
`has_submit_word()` are `pub(crate)` with `allow(dead_code)` outside `live`;
`record` and `lose` are `pub(crate)` free functions re-exported for the live
tests. `listen` is shaped by its one downstream user, the dependency pointing
backwards. And the state machine has no tests in `listen`: it is exercised only
from `live/listener/tests.rs` through `Ears::Scripted`, so building `roest`
with `listen` and without `live` runs no listener test.

Two shapes: unify (preferred by the hunter) so the listener always keeps the
recording and cuts by range, `Event::Piece` and `Finished` carrying ranges or a
slice valid during the callback, with no `RETAIN` and no hook trait (the copy
saved today is one per piece, negligible next to Whisper); or split into a pure
`ListenState::step(heard, probability) -> Transition` driven by a plain and a
live driver, which also gives tests a seam without `Ears::Scripted`. Either way
`Ears` goes, a trait or generic for "hears words and speech" lets tests supply a
fake, and state-machine tests live in `listen`. STR-040 removes the
`RETAIN = false` mode from the other side. (wake-listen 3.2, 3.6)

## Live

### STR-040 - Run røst on `LiveListener`, so what is typed is what is measured

There are two dictation-to-typed-text pipelines, and the one that types is not
the one measured. `roest-cli/src/pipeline.rs` takes the listener's
`AudioPiece`s, transcribes each with `Cleaner::transcribe(engine.transcribe(audio))`
and joins `Vec<Option<String>>` with its own `GAP_MARK`; `roest::live`
(`LiveListener`, `Live`, `transcribe_clean`) does the same with `TextState`,
`Outcome`, `Snapshot::gaps`, `committed_with`, a retry budget, and
`transcribe_mel` over its incremental `Spectrogram`. The `live` docs say "That
is the rule røst types by" and `rost-bench score` says it scores "as røst types
it", but røst does not run this code. They already disagree (BUG-101), and the
audio path differs: if the incremental mel ever differs from the one-shot mel
(reflected edge, frame grid at a piece start), `score` measures something other
than what is typed and nothing would notice. Failure policy differs too:
`pipeline.rs` makes one attempt and any error is a gap, while `TextState` allows
`RETRIES = 2` interrupted retries.

The big move, argued by both the live and cli-app hunters: the program has one
listening driver (receive, reopen, shutdown; CON-049) feeding a `LiveListener`
that runs finals only with no previews scheduled, and sinks (ydotool, terminal
display, probe printer). `pipeline.rs` loses `Pending`, `join`, `GAP_MARK` and
its `last`-job protocol and shrinks to typing order keyed by `DictationId`
(CON-046) plus a worker, the listener loses the `RETAIN = false` / `FinalOnly`
hook mode, the pairwise range test goes because only one copy is left, and
CON-047 and BUG-101 disappear. `pipeline.rs` today also mixes the state machine,
the worker and user-facing narration ("Listening for wake word...", "Wake word
detected!") that belongs with the observation-to-log code in `listener.rs`.
(live headline, D2, D3; cli-app 3.2, 3.3)

### STR-041 - Split røst's transcription policy out of `roest::live`, below `segmentation`

`roest::live` is two things: the streaming-text engine (`Live`, `TextState`,
`Preview`, `Job`, `LiveListener`) and røst's transcription policy (`filter`,
`policy`, `transcribe`, `transcribe_clean`), which the main program imports from
`roest::live::filter` and `roest::live::policy` without using anything live, and
which `stt.rs` uses for whole-clip dictation, `job.rs` for previews and the
bench for engine defaults. 4ae6620 moved the filters into `live` because it had
become the shared place. The seam is "how røst turns audio into text" (policy,
filter, `Cleaner`, the final-decode path, piece rendering of BUG-101) against
"how that text is shown while it grows". `policy` also sits above
`segmentation` while defining its limit: `segmentation.rs` refers to
`live::policy::LONGEST_CLIP` in prose because a code dependency would point the
wrong way. Proposal: `roest::transcribe` (or `roest::policy` / `roest::stt`)
holding policy, filter, `Cleaner`, render and whole-recording `transcribe`, with
`live` depending on it; the window arithmetic (`CONTEXT_MARGIN`, `LONGEST_CLIP`,
`fit`) moving into roest-whisper as `AudioContext` facts or into that module
below `segmentation`, which allows CON-008's derivation. (live S1, S2; bench 4.4)

### STR-042 - The two live facades mirror each other, and the crate has two observer shapes

`Live` and `LiveListener` both forward `apply`, `apply_preview`, `apply_final`,
`fail_final` and `retry` to `TextState` with duplicated docs ("See
[`Live::apply`]"), and have drifted: `abandon` is missing from `LiveListener`.
With VL-010's single completion entry each has one forwarding method; better,
`TextState` becomes a public `Text` both expose, `Live` is `Recording + Text +
detector` and `LiveListener` is `Listener + Sessions<Text>`. `Finished` is both a
struct and an enum variant (`live::Finished` and `ListenerEvent::Finished`), and
`Finished.live: Live` is a `Live` that can never take audio (`Live::ended` with
`detector: None`); a `FinishedText` with no `push` or `end` says so.
`Live::with_observer(fn(Event))` takes a bare `fn` that cannot capture, so the
bench cannot count `JobCancelled`, while `listen` uses `Observation` callbacks:
pick one shape across the crate (`&mut dyn FnMut` or a sink trait).
`Event::JobCancelled` is emitted only on preview cancels and candidate discards,
not when `Live` is dropped or an abandoned session drops its pendings, so
observers get an incomplete picture. Tests: `live/tests.rs` (518 lines) and
`live/listener/tests.rs` (677) both exercise `TextState` policy through different
facades (`abandon_gives_a_final_back...` and `a_final_retried_too_often_fails` in
the listener tests use `Live::new` directly); after the split, policy tests sit
beside `text.rs` and facade tests only check wiring. (live S4, S5, S6, S7)

### STR-043 - A piece's request state is a bool soup, and `Sealed` has two bools

`Piece` holds `pending: Option<Pending>`, `speculative: bool`, `hold: bool`,
`retries: u8` and `outcome: Outcome`; `speculative` means something only with
`pending: Some`, and `hold` only on the candidate (cleared in `seal`). Make it
`enum Request { Idle { retries }, Running { pending, speculative }, HeldUntilCut
}` beside `Outcome`, so a cut piece with `hold` or `speculative` with no request
is unrepresentable. `Sealed { quiet, forced }`: `finish` always gives `forced:
false` and a quiet piece's `forced` means nothing; use `enum Sealed {
Quiet(range), Audible { range, cut: CutKind::{Pause, Forced, End} } }`. (live T8,
T9)

### STR-044 - `job.rs` holds the job handle, the mel cache and the preview policy

The job handle, the `Inputs`/`Input` mel cache (a scheduling optimisation shared
by pieces and previews) and `preview_options` (transcription policy, STR-041)
share one file; split them. In `Preview::job`, `from += first - 10` relies on
`first >= ROLL / FRAME_SAMPLES`, but `start = open + from * FRAME_SAMPLES` can
move `start` past `self.range.start`, and then `start == open` picks
`inputs.piece` or `inputs.tail` by coincidence: which mel cache is used follows
the arithmetic, not intent. (live S8, lateral)

### STR-045 - WAV reading takes any header and fails in prose

`wav::parse` ignores `block_align` and `byte_rate`, fine for its 16 kHz mono
contract, but a wrong header is accepted silently. Errors (`"not a WAV file"`,
`"not 16 kHz mono 16-bit PCM"`) go through `crate::error` strings, so a probe
caller cannot tell "wrong format, resample it" from "truncated"; a `WavError`
costs little. `MAX_MONO_SAMPLES` also caps `pcm16_header`'s multi-channel total,
so the name is wrong for `playback.rs`'s stereo use. The rate is CON-001, the
writer CON-052. (live T11, T12, lateral)

## The program's OS edges

### STR-046 - Device identity is a string in three roles

A device travels as `String` (`Device::name`), `Option<&str>` (`previous`,
`source`, `sink`) and `Option<String>` (`AudioStream::device`,
`AudioPlayer::sink`, `routed_sink`), compared against free text in
`pulse::matching`. Three things share it: what the user typed (a pattern, exact
name or substring of name or description), the server's stable internal name,
and "none named, the server picks" (`None`). `config::DeviceChoice` types the
first and third at the config edge, but `audio::choose_device` flattens it back
to `Option<String>`. `matching(devices, wanted, previous)` takes a swappable
pattern and name. Proposal: `DeviceName` (minted only by `parse_devices` or a
stream reply), `DevicePattern` (minted only by config), and `Target { Default,
Named(DeviceName) }` taken by `record` and `play`; the "fail rather than be
moved" flag (`.bool(source.is_some())` in `record`, `.bool(sink.is_some())` in
`play`) becomes a property of `Target`, decided once. (cli-io 1.1)

### STR-047 - Protocol integers are bare `u32`

`wire::command::*` are bare consts, `Message::Command { command: u32, sequence:
u32 }`, `Message::Audio { channel: u32 }`, `Writer::new(command, sequence)` (so
`Writer::new(seq, cmd)` compiles) and `audio_frame(channel, ..)`. The `match
command { ... _ => }` arms in `recorded` and `play` cannot be checked for
exhaustiveness, so a new server event silently falls into "Ignored a message".
Newtypes `Sequence` and `Channel` and an enum `Command` with `Unknown(u32)`;
writers still pass `u32(UNSET)` by hand in six places although `Reader::index`
already converts it to `Option`. `Reader::format` returns a bare `(u8, u8, u32)`
compared against another tuple in `expect_mono_float` (the `SampleSpec` of
APP-007). (cli-io 1.3, 1.2)

### STR-048 - Server refusal codes are numbers

`ServerRefused { code: u32 }` with a match from number to prose, and `lib.rs`
`ReopenCause::ServerRefused(u32)` dedups on the raw number, so NoSuchDevice and
DeviceNotFound, one operator situation, dedup as two causes. A
`#[non_exhaustive] enum Refusal { AccessDenied, NoSuchDevice, Busy, ...,
Other(u32) }` lets the reopen loop branch on meaning. (cli-io 1.4)

### STR-049 - Audio failures reach every caller as `anyhow`, and the main loop rebuilds the type by downcasting

`AudioError` is a good typed enum (`NotFound`, `Open`, `Lost`, `TimedOut`,
`TooSlow`, `Ended`, `NotOpen`), but `AudioStream::recv` and `reopen` return
`anyhow::Result`. `lib.rs::run_main_loop` logs and reopens whatever the variant;
`lib.rs::reopen_cause` recovers the variant by walking `error.chain()` and
`downcast_ref`ing `AudioError`, `ServerRefused` and `io::Error`, just to decide a
log level; live-test ends the session on any audio error, detect ends on any,
enroll drains by reopening. None can tell `TooSlow` (ours, retrying is right)
from `NotFound` (config or hardware, retrying is waiting) from `Lost` (server
restarted). Proposal: `recv -> Result<Chunk, AudioError>` and `reopen ->
Result<(), AudioError>`, with `AudioError::Open` carrying `OpenError {
NotFound{..}, NoServer, Refused(Refusal), NotAMicrophone, Io(ErrorKind),
Protocol(..) }`; `ReopenCause` is then `OpenError` without its payload, and goes.
The doubled message is BUG-104. (cli-io 1.5; cli-app 1.9)

### STR-050 - Playback's caps and paths are untyped

`AudioConfig::wake_sound: Option<String>` goes through `SoundClip::load(&str)`
to `Path::new`, and should be `PathBuf` from config down (with the other paths
of APP-001). `MAX_CLIP_SECONDS: usize` and `MAX_CLIP_SAMPLES: usize = 1_920_000`
are 10 s at 192 kHz, a relationship stated nowhere: one cap in time, or derive
the sample cap. (cli-io 1.7)

### STR-051 - `audio.rs` does four jobs, and `pulse` imports from its own caller

`audio.rs` holds device listing and selection (`list_devices`, `choose_device`,
used by capture, playback and the `devices` subcommand), the capture thread,
watchdog and chunker (`Capture`, `read_audio`, `capture_time`), the reconnecting
stream (`AudioStream`), and a crash-safe WAV writer (`WavDump`). `audio::env`, a
process-environment helper used by `lib.rs` (`RUST_LOG`, `ROST_DUMP_WAV`),
`enroll.rs` (`XDG_DATA_HOME`, `HOME`), `pulse.rs` and the playback tests, is not
audio, and makes `pulse` import from its own caller (`use crate::audio::{SharedError,
env}`), an upward edge; `SharedError` is a generic utility borrowed the same way.
Moves: `crate::env` at the top level, `SharedError` with it, `WavDump` into
`roest::wav` (CON-052), device selection into its own module (CON-037), and
`audio.rs` left as capture (`AudioStream`, `Capture`, the watchdog of
CON-038). (cli-io 3.1)

### STR-052 - Split `pulse` into discovery, connection and typestate stream handles that speak f32

`pulse.rs` mixes server discovery from the environment (`socket_paths`,
`cookie`, machine-id, the `SERVER` `LazyLock` of BUG-105), raw connect with
`SO_PASSCRED`, the request/reply engine, stream setup for record and play,
device-list parsing and the refusal table. Split into `pulse/discover.rs`,
`pulse/connection.rs` (framing loop, `request`, pending queue, the `Interrupt`
of CON-039), `pulse/record.rs` and `pulse/play.rs`, with `wire.rs` as is.
`Connection` is "used for one stream at most" by comment only: `recorded()`
before `record()` fails with a misleading "wrong recording channel", and `play()`
on a recording connection is accepted. Typestate fixes it:
`Connection::record(self, ..) -> Recording` and `Connection::play(self, ..)`,
`Recording::next(deadline) -> Result<Option<Vec<f32>>, Lost>`,
`Recording::interrupt() -> Interrupt`; `record_channel: Option<u32>` disappears
and the "drop audio before uncorking" special case in `request` becomes
structural. The f32 API and `SampleSpec` are in APP-007. (cli-io 3.2)

### STR-053 - `AudioStream` borrows the whole config, and drains by reopening the device

`AudioStream<'a>` borrows all of `AudioConfig` and needs only `input_device`;
the lifetime leaks into `live_test`, `detect`, `enroll` and `lib` signatures. Own
a `DevicePattern` or `Target`. `AudioStream::drain` is `reopen`: closing and
reopening to discard old audio, which for a Bluetooth headset is the 5 s
`FIRST_AUDIO_TIMEOUT` path every time enrollment asks for a sample, and re-runs
device selection, which may pick another device. A drain that empties the
channel and reopens only if capture already ended would keep the device. The 8 s
channel means any enrollment pause longer than that already ends capture with
`TooSlow`, so drain-by-reopen is partly forced by the channel depth (APP-007);
worth deciding deliberately. (cli-io 3.3)

### STR-054 - The typing edge should be an object behind an output trait

`Reaper` is owned by the caller (`pipeline.rs` builds one in the worker closure)
and threaded through `type_text(text, &mut reaper)`, while all its behaviour is
in `ydotool.rs`. Make it `Typist { reaper }` with `type_text(&mut self, ..) ->
Result<(), TypeError>` (the typed outcome of APP-015), and have the pipeline
depend on an `Output` trait; it already takes `impl FnMut(&str)` in `worker`, and
live-test's "shows instead of types" is a second implementation of the same
seam. The permanent reaper failure is BUG-107. Minor: the time budget is per byte
while ydotool types per character, so text with "æøå" gets more budget than
needed (the safe side); the 10 ms `try_wait` poll could be a `pidfd` plus
`poll`. (cli-io 3.4)

### STR-055 - `playback.rs` mixes decoding and playing

`SoundClip`/`decode` (symphonia, mixdown, caps) is a file-format concern with no
sound-server dependency, `AudioPlayer` a pulse concern, and the tone fixtures in
`playback/` serve only the decoder. Split `clip.rs` from `player.rs`; the volume
scaling and byte encoding in `AudioPlayer::new` go once `pulse` takes `&[f32]`
(the scaling stays, in f32, since the comment explains why the server-remembered
volume is preferred to a stream volume). (cli-io 3.5)

### STR-056 - The OS-edge tests and smaller flags

- `audio/tests.rs` drives capture through `pulse::tests::FakeServer`, which is
  why `pulse` exposes `pub mod tests`. Move the fake to `pulse/fake.rs` behind
  `#[cfg(test)]`; with STR-052's typestate, capture tests could use a `trait
  Source` fake with no socket, the wire-level fake staying for `pulse`.
- Error assertions match strings (`ydotool`'s `"could not be reaped"`, `"not
  done"`, `"failed"`, `"0 of 3"`; `playback::oversized_wake_sound_is_refused`;
  `audio::tests::error` returning `String`) and become variant matches with
  STR-049 and APP-015.
- `ydotool::tests::a_hanging_command_is_stopped` sleeps 2 s and writes into
  `target/`, the slowest unit test in scope.
- `Connection::request` recomputes the pending byte total with an iterator sum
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

### STR-057 - A pipeline job is audio plus `last: bool`, with "empty audio means nothing"

`pipeline::Job { audio: Vec<f32>, last: bool }`, and the worker treats empty
audio as no text, with `Pending::record` pushing a slot only for non-empty audio.
`Job::{Piece(audio), Finish(Option<audio>)}` says the same without two implicit
rules. (cli-app 1.7)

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

### STR-060 - `vad.rs` wraps Silero for enrollment only, and a unit test reads the shipped config

`SileroVad` (stream plus diag) is used only by enrollment; the listener builds
its own `Stream` and gets `VadDiag` via observations, and `vad::load` is shared.
Once enrollment runs on `Recording` (BUG-102), `SileroVad` goes and `vad.rs` is
`load`, `VadDiag` and the synthetic probe. Separately,
`enrollment_commands_default_to_configured_models` reads the shipped
`config.toml`, tying a unit test to a user-editable file. (cli-app 3.5, 3.8)

## The bench

### STR-061 - Cut the bench along its real seams

Files are split per subcommand, with `settings.rs` a grab-bag and `main.rs`
holding report helpers (`micros`, `work`, `build`, `REPORT_SCHEMA`). The seams:
engines under test, a rost and a whisper.cpp adapter behind one `trait Engine {
load, transcribe -> Outcome }` (today both inline in `transcribe.rs`, sharing an
`Outcome` whose `work: Option` and `threads` mean different things per engine);
the report (CON-054); the corpus (`fasit.json` loading, digests, clip
validation, now inside `score.rs`); scoring (`Reference`, `compare`, `align`,
pure deterministic code mixed into a file that loads models and prints); live
replay (clocks and screen metrics; the job loop moves to the library, CON-022);
and kernels (fine but for CON-056). Layout: `engine/{rost.rs, whisper_cpp.rs}`,
`report.rs`, `corpus.rs`, `score/{align.rs, run.rs}`, `live/{clock.rs,
screen.rs}`, `kernel.rs`, and `cli.rs` for the clap adapters now in
`settings.rs`. Moving scoring out of the whisper.cpp crate is in BEN-006. (bench
4.1)

### STR-062 - The bench should drive the product's types, not rebuild them

The repeated theme: the bench constructs what the product constructs (options in
CON-008, the job loop in CON-022, text joining in CON-034, error mapping in
VL-010) and gets a slightly different answer each time. Rule worth adopting: the
bench may choose inputs, clocks and outputs, but every transformation of audio
to text goes through a library entry point røst itself calls; where røst has
none (the job loop), that is the gap to fill in the library. Its tests mirror the
accident: `main.rs` string-parses Lua and `settings.rs` parses `bench.toml`,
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
- `settings::positions` gives every window one `Positions(n)` for parity with
  whisper.cpp, while `score` fits each window, a difference held only in
  comments: a named `AudioContext::fixed_for_clip(samples, full)` makes it
  visible at the call site.
- `median` returns the upper median for even counts, undocumented in a field
  called `*_median_us`; `transcribe.rs --show-text` returns before the JSON yet
  still runs every pass.

(bench 3, 1.6; cli-app 1.5)
