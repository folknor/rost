# Bugs in the Whisper engine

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

From a reading of the source. Nothing was run, and the examples are constructed inputs: no hunter has evidence that
the released models produce the extreme values. Each entry names the scopes that reported it. Paths without a crate
are relative to `crates/roest-whisper/src`. T40 is the timestamp at 40 frames of 10 ms, EOT the end token. More engine
findings are in `notes/bugs.md`.

## ENG-001 - A beam can drop a better live text because endings take its candidate slots

Reported by search. The performance hunt had noted the same shortage.

**Claim.** `BeamWidth` promises the likeliest continuations, and `decoding/search.rs` separates finished texts from the
width of live ones.

**Failure.** `RankRequest::count` in `token_model/scoring.rs` takes width plus one candidates per parent, assuming one
can end. `Rules::merge_endings` deliberately keeps two endings after words that follow a finished segment: EOT discards
the unfinished suffix and advances to the previous close, while a closing timestamp at the clip end keeps it. Both take
slots, and `Attempt::pick` separates endings from survivors only after the list is cut. Raw and tiled paths both do
this, and the tiled one also truncates each prefix tile before the merge.

**Witness.** Width 3, a 100-frame window, fallback off. Live prefixes `A T40 T40 D`, `B T40 T40 D`, `C T40 T40 D` have
probabilities 0.98, 0.015 and 0.005. The first parent gives EOT 0.30, T92 0.25, X 0.20, Y 0.15, Z 0.10. Only the first
four reach the search, so it continues with X, Y and a child of B, losing Z with joint probability 0.098 against at
most 0.015. Let X and Y lead to diffuse rows and Z continue nearly certainly: a Z path of 12 tokens averages about
-0.194, better than the first EOT at -0.245, and is never scored. The test
`an_ending_that_finishes_the_segment_stays_next_to_one_that_does_not` checks the endings alone.

**Direction.** Supply enough candidates for the wanted number of survivors, by lazy refill or separate lists with an
ordered merge. Repetition can stop a word candidate too, so budgeting for two endings is another assumption. Compare
both paths with an exhaustive single step, including a parent that loses its place.

## ENG-002 - Recovery can replace a complete text with a half stopped by a loop

Reported by search.

**Claim.** `reference/whisper-omissions.md` requires each part to finish its window and leave less than three seconds.
`engine/recovery.rs` describes two complete, confident pieces.

**Failure.** `credible` takes full advance and the last rendered end as proof of completion. Without a closing timestamp
`decoding/segments.rs::cut` gives remaining words the whole span and sets full advance, also on
`StopReason::Repetition` and `ContextLimit`. Both coverage tests then pass by construction. `Session::next` takes the
last attempt even if it loops, and `credible` never checks the stop reason. The eight-word check cannot catch a loop
inside a word.

**Witness.** A 12 s window splits at 6 s, original text `a b` closed at 3 s. The left half says `a b c d`. The right
opens at zero and repeats one letter token without a leading space 32 times. With confident rows and retries off,
token 33 stops on repetition: one 32-letter word, end and advance 600 frames, under the letter ceiling, average above
-0.5. `Split::replace` accepts it, and the repetition stop disappears from the window report. The same works if the last
fallback repeats it.

**Direction.** Keep evidence of completion apart from presentation times and scheduling. Reject a half interrupted by a
limit or periodic stop before completing its segment, and decide how to treat an ordinary EOT without a close. Test
with real cuts from tokens: the current partial-piece test shortens the advance by hand.

## ENG-003 - Cutting a text into segments changes its words and bytes

Reported by search and decoder step. Moved here from `notes/todo.md`: the model can write U+FFFD itself, and a segment
that ends inside a character gets one too.

**Claim.** `Segment::text` is the text as the model wrote it. `transcript::join` and
`reference/dictation-filtering.md` preserve internal spacing and split words.

- *Whitespace disappears.* `A T40 T40 SPACE T80 T80 B T120 EOT` in a 300-frame window: `add` in `decoding/segments.rs`
  drops the blank middle segment, giving `AB`, not `A B`. That also changes word counts in recovery. `Text::rank`
  counts a whitespace-only path after an opening as having words.
- *A character split by timestamps becomes two bad ones.* Byte C3 before a close and A5 after the next opening form
  U+00E5, but each segment is converted on its own and gives U+FFFD twice.
- *A real replacement character is erased.* The final unclosed branch trims all trailing U+FFFD, even on a normal EOT
  and even for valid bytes EF BF BD.
- *Endings treated as equal render differently.* `Rules::merge_endings` treats EOT and a clip-ending timestamp as the
  same words. After an incomplete character, the timestamp keeps a trailing U+FFFD and EOT trims it. With only the
  incomplete byte, one creates a segment and the other none. Both ranking paths are affected.

**Direction.** Keep byte ranges and times through segmentation and decode the whole stream, with a rule for who owns a
character across a boundary. Attach interior whitespace to a neighbor. Trim only bytes identified as incomplete, before
lossy conversion. Test both endings on the same bytes and the final joined text.

## ENG-004 - Many small probabilities vanish from the sum and can turn a decision

Reported by decoder step.

**Claim.** `Segment::no_speech_prob`, the thresholds that drop a window, and the rule that timestamps compete as a
group.

**Failure.** `log_sum_exp` in `kernels/scalar.rs` adds in f32 in token order. `VectorIsa::log_sum` and `add_powers` do
so in eight f32 lanes. Thousands of small terms can each round away against a large partial sum, and the raw and tiled
routes give the same wrong answer.

**Witness, silence.** A 51,865-entry start row: every logit -100, id 2 at -0.4055351, ids 2 + 8*j for j from 1 to 6250
at -18, no-speech id 50362 at 0. All are in one lane, whose first term is about 0.6666200, and each following
1.523e-8 is under half the spacing. True probability 0.59998253, computed about 0.6000168, across the 0.6 threshold.
For a non-looping text averaging -1.2, `Session::next` can skip fallback and `Session::finish` drops all segments,
reported as silence.

**Witness, timestamps.** Full timed window, `Last::Words` at time zero, greedy. One word at 0.000003, timestamp 1 at 0,
timestamps 1 + 8*j for j from 1 to 187 at -17, all else -100. Their log mass is about 0.00000774, above the word, but
is computed as zero, so the word wins where a timestamp should be forced. This hits `Rules::restrict` and
`Tiles::score` alike, so comparing the two passes.

**Direction.** A fixed, more accurate reduction, such as f64 lanes, with lane order kept over tiles. Test decisions
against independently summed probabilities, including permutations.

## ENG-005 - A large common offset in the scores destroys the probabilities

Reported by encoder, decoder step and search. Separate from the summation above: an exact sum in f32 still fails.

**Claim.** `kernels/log_sum.rs` says that subtracting its result gives log probabilities. `Ranked::total`,
`Segment::avg_logprob` and the no-speech decision rely on it.

**Failure.** The absolute log total is stored in f32, and `Attempt::pick` widens it only after the correction is lost.
Three words at 2^24 each get -2 rather than -1.099. Two tied there each get probability one. Four tied at 2^26, or four
at 100000000, get 0 rather than -1.386, enough to skip a warranted fallback. No-speech tied with one token reports 1
rather than 0.5, crosses 0.6 and can drop a suspect text. Two timestamps at 2^24 weigh more than one word at the same
score, but `self.times > self.max` is false. Decoder step shows a finite model that gives such a row: zero final norm
gain, a single bias of 1 and those values in the matching embedding column.

**Direction.** Carry the maximum and a relative log mass. Compute (score - maximum) - relative mass before adding the
parent, use the same form for `probability()` and for group comparisons, and test invariance to a common offset on both
paths. It can share an implementation with ENG-004.

## ENG-006 - Vector attention overflows on finite values

Reported by encoder and decoder step.

**Claim.** `window_attention` and `attention` compute scaled dot-product attention, with the scalar version as the
reference.

**Failure.** The scalar version normalizes first. The vector versions sum unnormalized values and divide last. In the
encoder that starts above 64 positions, in `flash_body` and `sum_values`. In the decoder it starts above 256, in the
three pieces from `Split::of` and `merge_body`. A constant value of 1e37 with zero queries and keys passes the f32 limit
on the 35th addition: infinity at 65 encoder positions, or 257 decoder positions, where the answer is 1e37. With 2e36
only the decoder's merge overflows. It does not depend on threads.

**Reach.** Finite float weights can produce it: zero QKV weights and a value bias of 1e37. A zero output projection then
gives NaN. `flash_matches_scalar_across_tiles` uses tiny values.

**Direction.** Keep the fast path, and recompute affected heads with wider or normalized accumulation on a nonfinite
partial sum, independent of thread placement. Test 64/65 and 256/257 on each ISA, a later higher maximum, and both
schedules.

The hygiene hunt (encoder) adds a second case in the same loops: if every score in the first tile or piece is negative
infinity and a later one is finite, the rescaling subtracts infinity from infinity and gives NaN. The scalar version
handles it. Encoder keys are not normally masked, so this needs exceptional scores.

## ENG-007 - Layer normalization makes a strong signal from a flat row

Reported by encoder.

`layer_norm_centres_and_scales` expects the bias for a constant row. With 768 copies of `1000.1_f32`, gain one and bias
zero, the scalar sum gives a mean of 1000.10491943359375, and the residual becomes about -0.8424 in every channel. The
vector version, with 32 partial sums, gives about +0.096. A flat `100.1_f32` row gives about -0.239 in scalar. The means
were checked by replaying the addition orders, without running Rust. `kernels/scalar.rs::layer_norm` and
`layer_norm_body` in `kernels/micro/math.rs` sum the full offset in f32 and count the common error as variance. Zero
convolutions with a constant positional embedding deliver such a row to the final norm.

**Direction.** Center on an anchor from the row, or use wider accumulators with precision kept through the subtraction.
A special case for constant rows leaves nearby instability. Test one-ULP changes at production widths.

## ENG-008 - A failed float computation can turn into ordinary audio

Reported by encoder.

**Claim.** `exp` in `kernels/micro/math.rs` relies on NaN surviving so that decoding notices a broken model, and a failed
piece must be reported. `Matrix` leaves nonnumeric activations unspecified, so the gap is where the engine passes on
values it made itself.

**Failure.** `quantize` in `kernels/scalar.rs` folds `f32::max` from zero and ignores NaN, so an all-NaN block becomes an
ordinary zero block. On x86 an all-NaN block can instead keep a NaN scale, but an isolated NaN can still be lost.
Neither `encode` nor `EncoderState::finish` checks the arithmetic, `Decoder::next_window` succeeds, and
`Groups::normalise` tests only the final total.

**Witness.** Width 32, a float feed-forward contraction in the last layer, one hidden unit with bias 2 and zero expansion
weights, and a coefficient of `f32::MAX` give infinity, then NaN through the final norm. With q5_0 cross-attention the
keys become zero and the values their biases.

**Direction.** Preserve the failure through every quantizing path: scalar, vector, mixed stacks and GELU to blocks. Test
the model above and a good short window straight after in the same workspace.

The hygiene hunt (encoder) adds that the bf16 cache rounds the largest finite values to infinity, which a test expects. Refuse
or report that before the window is handed over.

## ENG-009 - Rewind can restore replaced tokens as if they were the prompt

Reported by decoder step. Internal contract: no current engine path asks for this.

`TokenModel::rewind` says it keeps the first tokens of the last prefill. `BeamCache::rewind` checks only the physical
shared length. Prefill A, B, C, rewind to 1, step D and E, rewind to 2: the check passes and scores follow A, D rather
than A, B. Rewinding beyond the prompt can also succeed after greedy steps and fail after branching. Keep a retained
prefill length that only shrinks, or keep the prompt immutable and branch from it. Test a second rewind after regrowth,
also after beams collapse.

## ENG-010 - A suitable pause is missed when a quieter one does not qualify

Reported by search.

**Claim.** `reference/whisper-tunables.md`, the crate readme and `Timing::Recover` say that a window that would leave 11
to 99 frames ends at a pause between 20 and 26 s if there is a suitable one.

**Failure.** `Power::quietest` in `engine/pause.rs` takes one global minimum, earliest on ties, and only then checks
activity on both sides. A failure discards the whole range.

**Witness.** 3025 frames, full context: amplitude 1 up to 2010, zero for 20 frames, then alternating 1 and 0.01 with 20
zero frames centered on 2500. The first minimum, 2020, fails on its left side. 2500 passes everything but is never
tried, leaving a 25-frame tail instead of 525. The middle-third search in `Split::find` has the same order.

**Direction.** Try centers by rising energy, then time, until one qualifies. If the veto is intended, document it.

## ENG-011 - A very large thread count panics instead of returning an error

Reported by encoder, search and threads.

`EngineOptions::threads` takes any `NonZeroUsize`, and `Error::Threads` is for failure to start the pool. With the
maximum, `Vec::with_capacity(threads.get() - 1)` in `Pool::new` panics on capacity before any thread starts, also
through the bench feature's `Compute::with_level`. `Region::new` allocates a signal per requested worker up front. An
ordinary spawn failure is handled correctly.

Related (threads): `Word::INSIDE` has 30 bits and nothing checks that the workers fit. At 2^30 the count would read zero,
which is what lets `close` retire a borrowed job, so the bound is missing from the unsafe argument. The comment on
`Word` also omits the REGION bit.

Validate the count against the representation, return an error, and reserve fallibly or in proportion to threads
started.

## ENG-012 - The default thread count reads the wrong thread's CPU mask

Reported by threads.

`physical_cores` reads `/proc/self/status`, which is the main thread's mask, while affinity is per thread and workers
inherit from the thread that loads the engine. If the main thread is pinned to one CPU and the loading thread may use
four cores, the engine runs on one thread. If the main thread has four cores and the loader two siblings of one core, it
starts two threads on that core. `available_parallelism` cannot repair that. An explicit thread count bypasses it. Read
`/proc/thread-self/status`, keep the quota cap, and test differing masks. The readme should mention the quota cap.

Note: `notes/fylgja-long-dictations.md` suggests setting affinity before the engine is loaded.

## ENG-013 - A completed recovery half is counted as no work

Reported by search and decoder step.

`Work` says it counts discarded attempts, and `recovery_halves` includes discarded pairs. In `decode_pair` one half can
finish while the other fails. The pair returns one error, `Split::settle` records `DecodeFailed`, and the report shows
one failure and zero halves, the same as a failure before either ran. The number travels into `Cleaner` and the
benchmark report. The kept text is correct. `work_adds_up_the_windows_and_the_spectrogram` encodes the pair convention.
Either record completed work per half, or document the number as halves of pairs that both decoded.

## ENG-014 - The speech rate check overflows

Reported by search and live.

`transcript::fits_speech_rate` multiplies in `usize` and promises that text without letters always fits.
`fits_speech_rate("", usize::MAX)` panics with overflow checks. On 32-bit targets, 214,748,365 samples, about 3 h 44 min,
wrap to 4, so one letter fails, and 268,436 letters wrap to 8704 and fit in one second. Ordinary pieces on our machines
are far below. Use wider arithmetic for both products and test each at its limit.

## ENG-015 - Converting a large frame count to a duration overflows

Reported by search. `Frames::duration` multiplies by 10 in u64 first. `Frames::new(1usize << 63)` gives zero or panics,
though the duration fits. It concerns values a caller makes, not real clips. Use quotient and remainder.

## ENG-016 - Sampling at an extreme temperature loses a valid choice

Reported by search. `TemperatureLadder::new` accepts any finite positive temperature. In `draw`, scores of f32::MAX and
-f32::MAX at temperature f32::MAX should differ by -2, but the f32 subtraction gives negative infinity and mass zero
rather than about 0.119. Widen before subtracting.

## ENG-017 - The prompt is split differently from the tokenizer it names

Reported by search.

`vocab.rs::split` gives the exact GPT-2 pattern with Unicode categories L and N, but `class` uses Rust's broader
alphabetic property first. U+2160, category Nl, and U+05B0, outside L, are treated as letters. Space, A, U+2160, B should
be three parts and becomes one, so merges can cross and the token count, and thus the length check, can change. Which
merges exist in the installed models was not checked. Match the tables or document the approximation, and test the
boundaries.

Cost, separate: the length check runs after full tokenization, and `merge` is quadratic on a very long repeated letter. A
bound from the longest piece can reject hopeless prompts early.

## ENG-018 - A preview without a window throws away the remembered words

Reported by search and live. Affects reuse only, never the text.

A comment in `engine/tests.rs` says that a clip without a window does not take the remembered words away. It tests the
same start only. After a real preview from start zero, a successful preview of an empty or very short range at another
start gets an empty draft, never calls `Pass::window`, and still calls `remember`, which evicts the only draft. At the
same start the old draft is published again although nothing was chosen, and a concurrent short request can put an older
draft back. Publish only if a first window completed.

## ENG-019 - A slice of rows can bring back rows outside its view

Reported by encoder and decoder step. No caller does this today.

`Rows::slice` checks the first row against the view but the count only against the backing storage. For a dense
three-row input, `slice(0, 1).slice(0, 2)` succeeds and returns the discarded second row. The type separates streams, so
check the count against the parent view.

## ENG-020 - Which panic wins depends on the kind of parallel loop

Reported by threads. No lost notification and no escaped borrow.

`Published::publish` says that a caller panic takes precedence. In an ordinary loop, caller and worker both store into
one slot and the first wins, as `Shared::panic` describes. In a region the caller's panic wins. Both paths deliberately
forget the losing payload, which leaks what it owns. Document the choice, or separate the caller's outcome in both.

## ENG-021 - Some supported tensor formats cannot be combined, and the public docs do not say so

Reported by encoder.

`Engine::load` lists f32, f16 and q5_0 matrices, and `WeightFormat::F32` promises expansion. In a q5_0 file with an f32
self-attention query beside q5_0 keys and values, `Weights::matrix` returns `MixedMatrixFormats`, before looking at the
requested format. The same holds for one decoder layer's cross-attention keys and values. Layers may differ, and f16 with
f32 is accepted. Document the rule on the public entry point. `AudioProjection::stacks` also says a format change starts
a new stack, but only the quantized flag is compared.

## ENG-022 - The scalar engine does not build without 64-bit atomics

Reported by threads as a qualification. The readme says other architectures use plain Rust kernels. `pool.rs` uses
`AtomicU64` unconditionally, so targets without it cannot compile the crate, even for one thread. The aarch64 check does
not cover this. Our x86_64 machines are unaffected.

## ENG-023 - Comments and documents that do not match the engine

Reported by the scopes in parentheses.

- `reference/whisper-tunables.md` names `LATEST_FIRST_STEP`. The constant is `LATEST_FIRST`, and its one-second cap applies
  only when the first token is a timestamp (encoder, decoder step, search).
- The crate readme says AVX alone. `cpu.rs` also requires SSSE3 and SSE4.1. Without them it falls back to scalar or
  refuses an explicit request (encoder, decoder step, threads).
- `gelu` in `bench.rs` and `kernels/mod.rs` is called exact. It is the erf form by approximation, and vectors return zero
  below a cutoff where the true value is a subnormal, as at -14 (encoder, threads).
- `kernels/micro/mod.rs` says matrices keep LINE rows together. Float panels have 16 and q5_0 groups 8 (encoder).
- `Compute::for_blocks` promises two blocks or more per thread. 37 rows on six threads give ten tasks, and 100 on seven
  thirteen (threads).
- `layers/encoder.rs::audio` says mixed stacks quantize at most once. On the scalar path `Shared::product` never sets its
  flag, and each 16-position chunk is quantized again per stack, 94 chunks at 1500 positions. The output is the same
  (encoder).
- `Matrix::LARGEST_ACTIVATION` says that nothing overflows up to 1e25. That needs a bound on width: 2^21 blocks at scale
  65504 overflow. Bench API only (threads).
- `reference/whisper-tunables.md` says that a window of ten frames or fewer gives no text. `Window::starting_at` tests what
  is left of the clip, so a fixed one-position context decodes two-frame windows (search).
- `every_segment_takes_time` overstates it: a word at 100..100 is expected elsewhere, and an opening at or past the end is
  clamped. Consumers should know that zero-length segments exist (search).
- `Segment::no_speech_prob` says that a window's segments share the score. After recovery they keep their halves' scores,
  and the report does not say where the split was (search).
- `a_full_context_planned_window_cannot_hear_the_later_audio` shows only that later rows are excluded. The edge rows on
  both sides of a cut still read about 200 samples across it (encoder, search).
