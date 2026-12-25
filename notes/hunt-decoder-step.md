# Decoder step review

Static review only. I did not build, run tests or transcribe recordings. The examples below are constructed inputs and arithmetic traces. I have no measurement of their frequency in trained models. Source paths below are relative to crates/roest-whisper/src unless otherwise indicated.

## 1. Lost probability mass can turn a window into silence or a timestamp into a word

The claim comes from report.rs (Segment::no_speech_prob), options/thresholds.rs (when to drop a window), decoding.rs (model probabilities), and token_model/scoring.rs (timestamps compete as a group). Both the raw and tiled routes can get the same wrong answer. This is independent of beam ancestry.

In kernels/scalar.rs, log_sum_exp adds the exponentials in f32 in token order. In kernels/log_sum.rs and kernels/micro/math.rs, VectorIsa::log_sum and add_powers do this in eight f32 lanes, carrying the same lanes through every tile. Subtracting the maximum controls overflow but cannot make a small addend change a large partial sum. Even thousands of terms can disappear individually. Nothing checks the error before applying a strict threshold.

A test for the actual default silence decision, using a 51865-entry start-of-transcript row, is as follows.

- Set every logit to -100. Set id 2 to -0.4055351, and ids 2 + 8*j for j from 1 through 6250 to -18. Set the no-speech token, id 50362, to 0. These all land in the same vector lane. This row is used before token suppression.
- The first term in that lane is about 0.6666200. Each of the next 6250 terms is about 1.523e-8, less than half the spacing at that partial sum (2.9802e-8 for the half spacing). Every addition rounds back. The other lanes have negligible weight. Scalar addition loses the same terms.
- The probability is approximately 1 / (1 + 0.6666200 + 6250 * exp(-18)) = 0.59998253. The computed probability is about 0.6000168. The difference straddles 0.6 with room for the exponential approximation. Moving the 6250 small terms ahead of the large one preserves their mass.
- decoding.rs probability passes that answer to Session::new in decoding/batch.rs. For a non-looping text with average log probability -1.2, Session::next can skip fallback and Session::finish drops all segments. With fallback disabled the same example isolates the drop. The report calls it silence, so there is no score error for the consumer to detect.

There is also a direct candidate-selection example. Use a full timed window, Last::Words with time zero, greedy width, one allowed word at 0.000003 and all other logits at -100 except timestamp 1 at 0 and timestamps 1 + 8*j for j from 1 through 187 at -17. The last is 1497. All are legal. Their log mass is about 0.00000774, greater than the best word. In the lane starting at 1.0 each exp(-17) is below half an ulp, so the computed log mass is zero. Groups::normalise leaves words eligible and the word beats every individual timestamp. The intended group rule would force timestamp 1. This exercises both Rules::restrict and Tiles::score. A test comparing only those two will pass.

Use a fixed, more accurate reduction for these decisions, for example widening the powers before accumulating into f64 lanes. Preserve the lane order across tile boundaries. Test the decisions against independently accumulated probabilities, including permutations that leave the score multiset unchanged. The existing tests in kernels/tests/math.rs and token_model/scoring/tests.rs check many layout and invalid-score cases but agreement across layouts does not establish accuracy.

## 2. Restoring the absolute logit offset destroys confidence even with an accurate sum

kernels/log_sum.rs says subtracting the result gives log probabilities. Ranked::total, Segment::avg_logprob and the no-speech decision rely on that property. The limitation here is separate from the summation above. Even an exact sum followed by the current f32 return type fails.

Take a row with three allowed words at 16777216 (2^24) and everything else at zero, untimed. The centered exponential sum is 3. The next f32 above the maximum is two units away, so adding ln(3) rounds to 16777218. Attempt::pick in decoding/search.rs gives each of the three a log probability of -2 instead of about -1.099. With two tied maxima the correction ln(2) disappears altogether. Both choices get probability one. The latter example with one maximum on the no-speech id and one on another id gives probability one instead of one half in decoding.rs. With four tied maxima at 2^26 the returned log probability is zero instead of -1.386, enough to defeat the default suspect-text test.

These are extreme but finite f32 products. For example a zero final norm gain, bias 1 on a single coordinate and zero elsewhere, and those values in the matching embedding column produce the row. No nonfinite file value or out-of-contract q5_0 activation is needed. The kernel can return a correctly rounded absolute logarithm and still be unusable for this subtraction. Widening after storing Ranked::total, as Attempt::pick does, cannot recover the lost part.

Carry a maximum and a relative log mass through scoring. Compute a candidate's log probability as (score - maximum) - relative_log_mass before adding the parent's sum. Combine word and timestamp masses in a common relative frame and use the same representation for probability(). A regression should add a common exactly representable offset to logits and check decisions and confidence, not only the absolute log sum. This and finding 1 can share one normalization implementation.

## 3. Split vector attention can overflow on a finite constant value

Compute::attention promises multi-head scaled dot-product attention. kernels/mod.rs gives scalar arithmetic as the reference and allows rounding differences. The vector decoder can return infinity for a weighted mean whose inputs, scores and result are finite and far from the limit of f32.

Use one head of width one, 257 positions, a zero query, zero keys and a constant value of 1e37. A TextCache with causal(256, 1) suffices, as does an F32 AudioCache with all(1). The answer is 1e37. Scalar attention normalizes before accumulating. At 256 positions vector attention does too.

In kernels/attention/decoder.rs, Split::of(257) chooses pieces of 96, 96 and 65. In attention_in the pieces store unnormalized powers (all one) and sum_values accumulates the corresponding unnormalized values. The 35th addition already overflows. merge_body multiplies infinities by ratios of one, then by 1/257. The result stays infinite. Even when each piece fits, combining them before multiplying by the inverse can overflow. This occurs on AVX and AVX2 with one or several threads. It is a kernel defect on extreme inputs, not evidence of a thread-dependent transcript or a failure observed on nb-whisper.

A bounded solution is to detect nonfinite partial or merged sums and redo that head and query with globally normalized weights or wider accumulation. Keep the fallback independent of thread placement. Check 256 and 257, and also 257 values of 2e36 where only the merge overflows. Exercise both the local and distributed piece schedules.

## 4. Rewind can silently present replacement tokens as part of the last prefill

TokenModel::rewind in token_model.rs says it keeps the first len tokens of the last prefill, requiring a completed prefill and no interruption since. BeamCache::rewind in beams.rs checks the physical shared prefix length. That quantity can shrink and grow again with different contents. The decoder keeps no boundary for the surviving part of the prefill.

1. Prefill [A, B, C] successfully and rewind to 1.
2. Step with parent 0 and D, then parent 0 and E. The single-beam fast path appends both to the prefix.
3. Rewind to 2. This is within the original prefill, strictly shorter than the current history, and passes the assertion. Step with F. Scores now follow [A, D, F], although the stated checkpoint was [A, B]. Compare to a fresh prefill of each sequence with distinguishable embeddings.

A simpler symptom is that rewind beyond the original prompt can succeed after greedy extension but fail after branching. The acceptance condition depends on when common rows were packed. The current Session::verify shortens a speculative prefill once, and Session::next returns to a fixed prompt length for retries. I found no current Engine path asking to restore a discarded draft. This is an internal contract defect.

Separate the logical checkpoint from physical sharing. A monotone retained-prefill length, initialized on successful prefill and reduced on rewind, would let the decoder reject attempts to restore lost tokens before touching scores. Document that restriction if chosen. If the stated ability to recover any original prefix is wanted, keep the original prompt immutable and branch from a selected position. Test a second rewind after regrowth, including a collapse from multiple beams.

## 5. Two endings treated as equivalent can produce different text

Rules::merge_endings in token_model/scoring/rules.rs claims to coalesce endings with the same words and advance. For Last::Words without a previous finished segment it merges EOT with every clip-ending timestamp. In decoding/segments.rs, cut has different decoding rules for these endings.

Use a first segment containing an ordinary word followed by the first byte 0xc3 of a two-byte character. This is a possible text token since vocab.rs requires every byte. Make EOT and the last timestamp candidates, with a beam wider than one. Vocab::text uses from_utf8_lossy. A closing timestamp calls add immediately with a trailing U+FFFD. EOT is removed by Text::counted and the final branch of cut trims all trailing U+FFFD. The first result has a visible replacement character and the second does not. With only the incomplete byte the timestamp can create an entire segment where EOT creates none. A complete, intentionally encoded U+FFFD is also stripped on the EOT path. This affects both raw and fused ranking since both use RankRequest::finish. Even without merging, selecting the timestamp exposes the inconsistent rendering.

Use one end-of-segment byte decoding policy. If incomplete suffixes should be discarded, identify incomplete bytes before lossy conversion so that valid replacement characters survive. Check both endings on the same byte sequence and compare emitted segments. Separately, the merge intentionally ignores differences in the last 100 ms of timing, so equality of segment end times is not assumed here.

## 6. Recovery can finish decoding a half and report zero halves decoded

Work in report.rs describes work including discarded attempts and recovery_halves as independent halves decoded, including discarded pairs. In decoding/batch.rs, decode_pair lets both searches run to completion after a pick error. For example, let the left search finish successfully early and the right encounter an invalid ranked row later. The left result exists but the final array construction returns the right error. engine/recovery.rs Split::settle retains the original and records DecodeFailed. TranscriptionReport::work increments recovery_failures only. It reports zero halves, the same as a failure before either search finished. The benchmark also copies this count in crates/rost-bench/src/report.rs.

The original is preserved and the error counter is correct per reference/whisper-omissions.md. This is a diagnostics discrepancy. The test work_adds_up_the_windows_and_the_spectrogram explicitly counts only successful pairs. If that is the intended statistic, specify halves of successfully decoded pairs, including pairs rejected on quality. To measure actual completed halves, preserve a per-half outcome before collapsing the pair to Result and test one success beside a later failure. The fallback counter already documents its analogous exclusion.

## Smaller documentation and implementation observations

- reference/whisper-tunables.md points to LATEST_FIRST_STEP. The constant in token_model/scoring/rules.rs is LATEST_FIRST. The one-second value is correct.
- The roest-whisper README describes the middle level as AVX alone. cpu.rs requires AVX, SSSE3 and SSE4.1 and kernels/simd/mod.rs enables all three. kernels/simd/x86.rs uses the SSSE3 pair dot. A CPU feature mask exposing AVX without one of the others fails an explicit Avx request. Sandy Bridge satisfies the actual check.
- kernels/rows.rs Rows::slice checks first against the logical view, then validates count against all the remaining backing storage. For a dense three-row view, slice(0, 1).slice(0, 2) succeeds and brings back the discarded second row. This is bounded memory access but an ineffective logical boundary in a type used to separate streams. I found no bad count on the present decoder path. Check count against self.layout.count - first before constructing the view.
- On a paired raw pass decoder.rs uses the first stream's logits as the combined output, then clears and copies all later streams' logits. When only the right stream remains and samples, every raw vocabulary row is still copied from left to right. Five 51865-element rows cost 1,037,300 bytes of payload per step. Mixed passes also reassemble raw rows from tiles. A batch-owned score buffer with per-stream row ranges would remove the first copy and separate score ownership from the arbitrary choice of the first decoder as scratch owner. This is an optimization opportunity, with no measured speedup or wrong row identified.

## What I checked without finding a failure

- BeamCache::begin copies parent indices into a separate generation before swapping. Common rows move only before the first packed panel. After that even a single surviving path keeps its panel indices. Panels are packed before reusing table zero. The scalar reader follows the selected panel or recent row, and vector attention addresses panel intersections relative to the unaligned prefix. I found no lost parent on reorder, repeated selection or late collapse.
- Prompt positions advance within each stream and single-token steps use the same position for all parents. Causal attention restricts the value accumulation as well as the softmax. A future value is excluded rather than multiplied by zero. Split boundaries follow visible length. The packed and unpacked q5_0 decoder loops accumulate blocks in the same order. I found no thread-count or preview-dependent choice in these paths.
- A cancelled layer leaves an open step and cleared score descriptors. begin and rewind reject it. A new prefill truncates all prefixes and removes access to old paths. Decoder::next_window consumes the decoder before replacing audio. Engine::run returns workspace allocations after an ordinary error, but unwinding drops the checked-out workspace. The next stream encodes and finishes fresh audio. Pool region phases join workers before releasing borrowed scratch. I found no stale scores escaping a cancelled pass or an ordinary cancellation callback panic.
- decode_pair stops before submitting an entirely empty batch. With one finished stream, only active streams contribute attention runs. The first stream may still lend scratch. Raw and fused output scattering use different indexing, but prefill always takes the raw path and generation has one score per submitted token. I found no cross-stream row substitution under those caller invariants.
