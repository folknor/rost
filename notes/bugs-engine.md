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
