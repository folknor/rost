# Performance findings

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

From six readings of the code, by scope: encoder, decoder step, search, live, threads and always-on. Every
number is derived from the source. Nobody built, timed or profiled anything, inspected assembly, or measured
accuracy. Each entry names the scopes that reported it and what the hunter called it. Paths without a crate are
relative to `crates/roest-whisper/src`. N is encoder positions, D state width.

The entries are grouped by stage, not ranked. What each hunter would do first, and how they would judge the
result, is at the end.

# Encoder

## PERF-001 - Window products move their activations row by row

Reported by encoder and threads. What is left of it: the products between two attentions now run in bands of
positions, and threads without a band help with the loops of those that have one.

**Measured** on plantasjen, a Ryzen 5900X, at 3d4025b, small q5_0, 12 threads, 1372 positions: about 106 of 212 ms are
the bands, 75 the attentions, 4 storing keys and values, a step that is gone since, and some 25 everything outside the layers. The bands
took 4 to 7% off the whole encoder. In a trial of the products alone, before that, attention scaled almost ideally
with threads, reading the same input again for every strip cost nothing measurable on one thread, and unpacking the
weights again cost about as much as 1.4 positions per band. So there is less to win here than the counts below suggest.

**What is left.**

- *Outside the bands.* The convolutions, the final norm and the projection of the audio for the decoder. The first and
  last are one product each over the whole window, in strips of 32 columns. At width 768 that is 24 strips, which
  leaves 16 cores 75% occupied, and at 1024 it is 32, which leaves 12 or 6 cores 89% occupied. The last band could carry
  its rows into the final norm and a packed input that all the audio projections share.
- *Packing.* Inputs lie row by row and are gathered into panels again for each product. A producer could write panels
  grouped by K block, for example 24 positions by 32 channels, 960 bytes, with scales and corrections apart.
- *Shared cache lines.* Quantized blocks are 40 bytes, so threads that write neighboring blocks can share a
  line, and `Vec<f32>` is not aligned to lines.
- *Sums.* A product clears its sums and delivers them in a pass of its own. The first K slice could start them and
  the last deliver them.
- *Hidden slabs.* A band keeps all its hidden channels between expansion and contraction. A slab of them at a time
  would bound that to L2, at the price of a wait per slab.
- *Uneven bands.* Bands meet at multiples of 16 positions, so in one loop some have 32 and others 48. At 1372 positions
  and 12 threads that holds for all three loops, and helpers make up for it only in part. Loops of 24, 26 and 36 panels in
  place of 28, 29 and 29 would leave one uneven. Not tried.
- *Placement.* Nothing keeps a band and its helpers in one L3 group. That belongs to PERF-024.
- *The Xeon.* Every band unpacks all the weights of its products. Its 12 MB L3 and six cores have not been measured. If
  bands lose there, a larger `band_rows` or weight panels owned across bands are the first things to try. The longest time
  between two cancellation checks has not been measured there either.

**Risks.** Trading activation traffic for repeated weight traffic. Small's two q5 matrices are 3.09 MiB per layer.

## PERF-002 - Encoder arithmetic is tied to how the weights are stored

Reported by encoder. High leverage, with a verdict that depends on the CPU.

**Bottleneck.** `matrix.rs` stores eight 32-weight blocks in 176 bytes with binary16 scales. `micro/integers.rs`
expands them to a 288-byte Group and then, per input and group, does eight quad broadcasts, byte pair dots, narrow
additions, a widening reduction, conversion and scaling. AVX2 takes four positions per tile. AVX takes two, with
integer operations on two 128-bit halves, saturating adds, and separate multiply and add. The doubled integer work
is inherent in the formulation. Scale conversion during unpack is amortized over N, so optimizing fifth-bit
extraction attacks the wrong loop.

`stt.rs` loads `EngineOptions::default()`: as-stored weights and f32 audio caches. `loader::build` gives
`Weights::audio` the *decoder* weight policy, so expanding the encoder weights alone leaves the final projection,
two encoder layers' worth of linear work, unchanged.

**Redesign, Xeon.** Keep compact weights and expand each resident K panel straight to the float kernel's 16-column
lines: pair adjacent packed groups, decode signed coefficients, apply each scale once, and reuse the panel across
many position tiles. Feed it unquantized norm, GELU and attention outputs. Start from `float_tile`, then specialize
AVX for separate multiply and add. A 6 x 16 tile already uses 12 accumulators, so inspect spills and compare a
narrower one. Include the final stack. This uses full-width AVX without F16C and avoids per-position corrections and
activation quantization. `WeightFormat::F32` is a useful arithmetic control, but permanently going from 22 to 128
bytes per block is a different memory trade. Never dequantize inside the position loop.

**Redesign, AVX2.** Keep an integer contender: a window tile that shares a broadcast across adjacent output groups
and interleaves independent dots, such as two groups by two positions instead of one by four, within 16 registers.
Pack quads in the order the tile consumes. Keep the correction at the start of each block and the proven i16
bound: accumulating several blocks before widening can overflow and ignores distinct scales. If banding repeats
unpacking, compare resident byte groups with f32 scales (64% more weight bytes) against compact panels expanded
into team scratch. Leave the token-at-a-time decoder weights compact. Float with FMA is also a serious AVX2
candidate for long windows.

**Risks.** Wider float activations and repeated expansion can erase the win, especially on short clips. Skipping
activation quantization changes the network numerically, so text must be verified. Select on CPU class and matrix or
window shape only, never on worker count, cache warmth or preview history. Settle arithmetic before new lossy
weight formats.

## PERF-004 - Precision of the audio cache and cost of the projection

- On the Xeon measure the contiguous audio planes with one and five beams, f32 and bf16. Compare
  the AVX split shifts and joins with storing adjacent halves and unpacking 128-bit loads with zero.
  Forcing AVX on a Ryzen does not test Sandy Bridge.
- Rounding all layers added invented words on dialect clips (see `reference/performance.md`). Before
  changing the default, test whether keeping sensitive layers in f32, fixed per model, avoids that loss.
  Include timestamps, silence and recovery decisions.
- Measure cold and warm projection separately. A worker reserves and initializes its own planes for
  ordinary heads. Widths that share a 32-column strip still use `audio_rows` in `kernels/gemm/encoder.rs`,
  revisiting the stack every 16 positions. Measure before adding a second packing path.
- For long prompts and paired recovery windows measure scheduling by stream as well as head and piece,
  and emitting q5_0 input blocks directly after merging a head. Keep the reduction order independent
  of the neighbours and the worker count.

## PERF-005 - A preview encodes nearly the same audio from nothing

Reported by encoder and live. Both call it a change of model behavior with high upside and lower confidence.

**Bottleneck.** `Pass::stream` always runs the full encoder and then the projection for every decoder layer. A
growing clip saves only the unscaled spectrogram and a draft. With a fixed start, every added frame buys another
encoding of the whole prefix plus the 2 s margin. Every old query sees every new key, so exact reuse ends at the
first self-attention: see PERF-006.

**Redesign.** A preview encoder with fixed blocks, bounded right context for a settled prefix, and full recomputation
of a revisable suffix. Define block boundaries from the piece start and fix which future keys each block sees at
each layer. Cache settled per-layer K/V and the projected audio, and recompute open blocks through the stack. New
queries may attend to the whole settled past. Exclude temporary right padding from settled state. Bound total
lookahead over the depth, for example a small lookahead in the first layer and block-local after that, or one extra
block per layer leaves the entire window unsettled. Invalidate from the first changed scaled input with the full
halo. The calculation must be the same from scratch for any prefix, whichever previews ran.

Live adds: finalize scale and positions on a fixed sample grid and bound memory by the revision horizon. For truly
append-only decoder state, old text positions need a fixed audio horizon in cross-attention too, or the text must
be prefilled again. Live would try the exact ordinary model on short windows first (PERF-017), and names a smaller
dedicated preview model as an alternative, weighing a second set of weights and loss of dialect accuracy.

**Payoff.** Dense work and final projection fall from N rows to the changed suffix, and scores to roughly suffix
length times N. Helps the program with live text only.

**Risks.** It changes a bidirectional model's attention. Old words may stop correcting themselves, especially across
blocks. Compare provisional word error, omissions, revisions and time to a correct visible word on growing dialect
speech, and reject on accuracy loss. Finals stay fully bidirectional, and never read approximate frozen rows.
Encoder would not start by shortening the silence margin or merging silent rows, since positional embeddings make
them distinct.

## PERF-006 - Finished encodings are thrown away even when the input is identical

Reported by encoder, live and search. Exact, bounded reuse.

**Bottleneck.** `Engine::spare` reuses allocations only. `Decoder::new` starts without texts and
runs `Encoded::project` into `Storage.cross`, so projected audio is bound to one search. The draft is checked
only after the encoding is paid for.

**Redesign.** Split immutable projected audio from the per-search text cache, activations and scores, so a fresh
search can start on a completed encoding. Key by engine identity, exact scaled mel section with padding, position
count, weights and cache format. Encoder would compare the actual mel bits rather than a hash or length. Move or
borrow the caches, reset all text state, keep one bounded last result, and publish when the audio is complete even if
decoding is then revoked. Prompts and beam widths can share it. Different margins, planned cuts and full-context
retries generally cannot. For identical final requests, search would cache the complete result first, checking exact
range and options and honoring cancellation on hits. Never promote greedy text to a beam final.

*Growing input, exact.* Conv2 position p depends on mel frames 2p-2 through 2p+2, with zeros at both convolution
borders. Positions whose dependency cones, clamp and indices match can keep their initial residual and first
normalized QKV. A new peak can change the clamp and the silence fill everywhere. Old queries can even resume from a
saved prefix of whole 64-key tiles, which encoder ranks low. Decoder K/V cannot carry over growing audio.

**Payoff.** A hit saves the whole audio path. Hits are limited today by rolling starts, trailing audio and clips
replaced while busy, so measure real matches first. The growing-input part is at most 6.625 of 171.625 linear units
on small.

**Risks.** Reusing an old deep prefix in a final would make it depend on preview history. Partly written generations
must stay invisible.

## PERF-007 - Convolutions, positions and other local encoder work

Reported by encoder, threads and live. Local changes.

- Carry a halo of first-convolution rows between bands, and add the positional embeddings in the second
  convolution's output owner. `encode` adds them serially over the whole residual.
- For constant silence, compute each convolution's identical response once and broadcast it before positions are
  added. Keep the true-zero edges and the transition from speech explicit. Worth it for short speech with the
  100-position margin, but the savings stop at positional addition.
- For mixed audio stacks, `Inputs::shared` normalizes in parallel but the first quantized consumer triggers a serial
  quantization of the window. Prepare both formats per row.
- Avoid zeroing full sums before first accumulation. Fuse GELU and quantization in one register-level epilogue if
  compiled code still spills the temporary 32 floats. Reuse descriptor storage if the layout work is deferred.
- For ordinary encoder loops claim local batches of adjacent indices, and put hot claim and membership state on
  separate lines if they contend. Most relevant for four-row normalize tasks and 16-position stores.

## PERF-034 - One thread quantizes the whole attention output for unusual head widths

Encoder. When a head's width is not a multiple of 32 and the next product consumes blocks,
`Inputs::attend` in `kernels/gemm/inputs.rs` calls `window_attention` and then quantizes all N x D
values on the caller. A block can span heads, so each head cannot write its own blocks. Once the
attention finishes, whole rows could be quantized in parallel. Check the bits across thread counts
and measure the cost of another dispatch first. Heads of width 64 already write blocks in parallel.

# Decoder step

## PERF-008 - The decoder's caller works between every parallel phase

Reported by decoder step (high conviction on removing serialized preparation) and threads (its first rewrite).

**Bottleneck.** A decoder pass opens a pool region for each group of layers (`Activations::forward`) and one for the
scores (`Pass::run`), so there is no thread wakeup per product. But
each phase of a region publishes a borrowed job, the caller runs the last range, and every worker must respond, even with
an empty range. Each layer has six dense product phases and two attentions, plus a merge when heads divide
unevenly. For small on 16 threads at 1500 positions that is 108 phases per token and 1620 acknowledgments before
scoring, and 96 phases on 12 or six threads. A preempted worker with no work holds up everyone.

Between phases the caller normalizes up to 12 rows, copies queries, scatters self K/V and builds runs.
`VectorProduct::prepared` quantizes every input with `InputBlock::with_rows` before spreading the product. Over the
six products that is 9D values per row per layer: 1,105,920 per step for five medium rows, 491,520 of them hidden
values. The worst seam is expand to contract: five by 4096 f32 values on medium, 80 KiB, are read by one thread,
which writes 640 quantized blocks before anyone starts contract.

`BeamCache::begin` also walks every layer on the caller: see PERF-011.

**Redesign, common to both.**

- *Feed-forward.* Assign whole 32-output hidden strips across all beams, apply bias and GELU, quantize at once to
  the contraction's blocks and write disjoint strips, then split contraction by output columns. The shared
  intermediate is about 25 KiB. `Inputs::gelu`, `VectorGemm::gelu_blocks` and `micro::gelu_blocks` already have
  the producer side. Keep the packed kernel for up to five rows: the encoder product unchanged would lose it.
- *Self-attention by head.* One owner reads its Q, K and V weight ranges for all beams, writes K/V to its history
  slots, keeps Q local and attends at once. No other head is needed. Causal prefill needs all visible K/V of that
  head first. This needs a head-local cache view and scoped writer like the `AudioStrip` of `AudioLayers::fill`.
- *Cross-attention.* The same with immutable audio. A finished Q releases helpers for fixed ranges, and the last
  arrival merges partials in position order without a team phase.
- *Residual and norm.* Output owners add the residual. The final norm reads requested rows by index and packs once:
  `finish_some` gathers even identity requests.

**Where they differ.** Threads wants the workers to run the layer loop themselves from one typed step plan, with
stable indices and a small fixed set of dependency counters, joins only where dense inputs must be complete, and
designated norm workers that take complete rows. Decoder step describes an execution plan per layer in place of
generic linear calls, with output strips producing fixed-order partial norm statistics where that pays, and warns
that extra synchronization can be worse for small D. It adds a more aggressive feed-forward: each hidden range also
owns its columns of contract and produces a private B x D partial, 320 KiB per layer for 16 ranges at five by 1024
plus a reduction. That is to be kept only if the barrier and contract distribution dominate.

**Balance (threads).** Twelve heads on 16 cores waste four slots. Sixteen on 12 give four workers two and eight one.
Thirty-six pieces on 16 cores take three waves, and only piece zero does the whole groups. Plan head teams from
panel counts, queries, visible positions, precision and ancestry. Preserve `Split::of`, group boundaries and
ordered merges whatever the team, and never choose an arithmetic partition by core count.

**Local balance (decoder step).** `VectorProduct::linear` rounds panels per range up and assigns ranges as
indivisible jobs: 96 panels on 11 threads become ten jobs of nine and one of six, and 128 on 12 eleven of eleven
and one of seven. Pass balanced contiguous panel ranges instead, keeping whole 32-channel strips.

**Payoff.** Paid for every token. Threads expects the Xeon to gain mostly from removing serial passes and the Ryzen
machines from shorter phases and fewer transfers between L3 groups.

**Risks.** Losing contiguous weight streams, or making every head a synchronization object. Per-row flags on inner
products would fracture reuse across beams. Pipelining whole layers across beams gives up shared weight reads.
A full immutable `Run` over a cache still being written would be unsound. Compare greedy and beam separately.

## PERF-009 - The five-row integer product does not fit Sandy Bridge

Reported by decoder step. A large target and a machine-dependent bet.

**Bottleneck.** `packed_products` in `kernels/gemm/decoder.rs` takes up to five inputs. For each 176-byte group,
`quads` rebuilds eight vectors from nibbles and a fifth plane, and five rows mean 40 pair dots plus 40 narrow
additions. On AVX each integer operation is two 128-bit halves, and five narrow sums alone need ten XMM registers
beside five float totals. The general loop limits AVX to two rows and AVX2 to four, but the direct path overrides
that. The source implies register pressure, not proof of spills. Layer weights are 65.0 MiB per step on small and
231.0 on medium, plus 26.1 and 34.8 for the output weights.

**Redesign.** A Sandy Bridge kernel in native four-output integer panels, kept in 128-bit form from unpack through
pair sums and widening, reusing each decoded quad across the rows and joining only at block conversion. Pack the
planes in that order at load. Keep the per-block correction and the exact i16 bound. Compare a second layout with
decoded offset bytes and f32 scales, 288 instead of 176 bytes per group. The hunter bets on compact panels first on
the 12 MB Xeon. Keep the eight-output AVX2 loop, but separate its scale, high and low streams or pack several groups
to align 32-byte loads. `Packed` is only 16-byte aligned.

**Local.** An independently checked F16C scale conversion on Ryzen: `cpu.rs` checks AVX2 and FMA, which do not by
themselves permit F16C. For a single greedy row, try independent output panels in parallel to cover latency.

**Payoff.** Applies to all six layer products and the vocabulary, and matters even with little audio.

## PERF-010 - Prefill walks the same weights and audio once per block of rows

Reported by decoder step (high-conviction rewrite for wide steps) and threads (ranked below the per-token plan for
short prompts).

**Bottleneck.** `Compute::for_blocks` changes the parallel axis with row and thread count. From a share of four,
at 6 x threads + 1 rows, it hands out small row blocks and nested pool calls run inline, so each block walks all
weights and audio itself. Below that, caps of 48, 24 and 12 rows force separate traversals. On six threads a
four-token prompt with a 32-token draft is 36 rows: feed-forward takes three passes, cross-attention two, QKV one.
At 37 rows there are ten tasks, each doing its own. On 16 threads, 96 rows give eight feed-forward blocks and 97
give 25 small tasks, where nine participants get two and seven one. `normalize_rows` has a cliff at 13 rows. The
range split ignores the causal triangle: with 192 rows on 16 threads the first participant sees 78 visible positions
and the caller 2238.

**Redesign.** A separate prefill plan. Own 32 output channels through all positions, loop over K slices, unpack once
and reuse across input tiles, as `VectorGemm::strip` does. Reuse `Inputs::normalize` and `gelu`, write causal K/V
per head, and read audio position-major within a head. Distribute causal query blocks by visible work, pairing
early and late or by descending cost. Tell attention the actual participants. Handle text as a common rectangle in
tiles plus the triangle with true visibility: never include masked future values, not even multiplied by zero. Keep
the small direct kernel for ordinary steps. For paired recovery at ten rows, unpack once and use two or more query
tiles.

*Also:* in the last layer, positions whose scores nobody wants need only their self K/V. The first layer up to cross
Q does not depend on audio and can be shared by a recovery pair or cached for the static prompt.

**Payoff.** The strongest evidence of outright repeated work, by decoder step's account. Helps previews with drafts
and long prompts, and makes speculative blocks a sensible unit for search: see PERF-013.

**Risks.** The small row blocks can return to direct packed products, so counting unpacks alone misses the effect.
Machines may differ in register shapes, not in which terms a row uses.

## PERF-011 - Text history has a slow fringe and a periodic stall

Reported by decoder step and threads.

**Bottleneck.** Recent keys use a serial scalar dot over 64 channels per position, beam and head in `attention_in`.
Recent values use vectors but chase the row again. A 16-position tail at five beams on medium is up to 1,966,080
scalar multiply-adds in a step. Long packed ancestry only groups adjacent equal panels, while search orders rows by
score. `BeamCache::begin` promotes common rows, rotates tables and packs panels for every layer on the caller before
the region. Packing 16 positions for five distinct parents on medium writes 15 MiB in that call. Once packing
starts, even a sole survivor stays on the branching path.

**Local first.** Vectorize recent dots with one fixed channel reduction for all forms, or across positions with a
small transpose. Compute the panel-to-query list once per ancestry block across layers, with a reverse map.

**Rewrite.** `begin` plans only indices and surviving groups. Conversion moves into each layer's head work, or ahead
while waiting for a dense result. Store recent rows head-major in immutable node slots, pack surviving runs once per
distinct ancestry, group queries by slot even when nonadjacent, retire slots by generation and pin prompt
checkpoints. Use the same precision at insertion, promotion, rewind and repacking: bf16 from the first write halves
text traffic, which is 35.2 MiB per step on small and 93.8 on medium for 100 positions and five distinct histories.
Alternatively transpose only keys into small scratch at read time. Beam indices, lengths and commit stay under one
logical owner, and an abandoned generation stays inaccessible.

**Risks.** A vector reduction only on recent rows would make results depend on storage history. Page management can
lose on short histories. Decoder step would commit to the full design only with gains on long histories or a tree
search.

# Search

## PERF-013 - A final spends five rows to advance one token

Reported by search (full rewrite, highest upside), with the decoder interface from decoder step.

**Bottleneck.** With D choices before stopping, a final makes D - 1 generation calls and up to 5(D - 1) rows. At
D = 200 that is 199 serial traversals of the model and up to 995 rows. `Attempt::pick` always replenishes to five
live paths, so a dominant continuation drags four along, and a finished text can leave others running. The live
frontier and the objective that picks the winner differ. Five rows share a weight traversal, but five to one still
streams the model, so accepted positions per traversal matter as much as rows.

**Redesign.** Change the unit of work from "all live texts, one token each" to "these distinct prefixes need scores".

1. Keep a frontier of scored prefixes and deferred forks. Choose how many continue from child sums, the gap to the
   leader, mass of alternatives and whether text or timing disagrees: one path through a confident stretch, two on
   close alternatives, five around unresolved forks. Keep requesting beam candidates even for one row.
2. Spend spare rows on descendants, such as two competing inputs, two followers of the leader and one of the
   runner-up in five rows. At the start, score a proposed opening timestamp and its successor together.
3. Get proposals on a cold final too: a small CPU multi-token predictor on the last decoder state, plus matching
   suffixes from other paths, a preview or an earlier attempt, such as the one before `Attempt::again_in`. Proposals
   affect only which rows are computed early.
4. Replay in token order. Accept a cached child only under its exact parent, token, audio and position, stop at the
   first missing row, and apply every stop, check and tie break at its logical depth.
5. Separate the number of live paths from the patience for endings. Reopen forks from a checkpoint on collapsed
   confidence, a repeating tail, a suspicious early end or a competing boundary. If a narrowed result would trigger
   a retry, silence or an omission warning, reconstruct the original wide search first.

**Exact parts.** An unevaluated parent strictly below the fifth live sum need not run, with ties and rounding
handled conservatively, which is useful when some parents are already scored by lookahead. A non-loop incumbent can
end the search if every live sum over the maximum possible final count is strictly worse. That bound is usually
loose.

**Decoder work.** Replace the destructive step with an operation on a small forest: each row names a window, a prefix
or earlier row in the block, a token and an output request, with K/V stored once per node. `BeamCache` has one
length and commits one position for branches, and `Feed` is either one prompt or one token per text: both must
change. Descendants attend to ancestors and themselves only.
Decoder step asks that search supply the continuations and replay normal parent competition at each depth. Different
parents with the same token generally cannot share.

**Timing.** Keep timed decoding on finals. Carry progress along each proposed edge. Equal words with different time
tokens never share K/V.

**Payoff.** If a five-row block regularly resolves two depths, 199 calls approach 100. If every block needs a
correction first, the saving disappears. Without good cold proposals, narrowing mainly cuts rows and not latency.

**Risks.** This is a change of search policy: a confident wrong text can evade every escalation test. Width, patience
and escalation may depend only on the final input and canonical scores, never on accepted drafts, free CPU or cache
pressure. Reject it if it loses speech. The fallback plan keeps the block executor with exact frontier resolution.

## PERF-014 - A preview gives up its whole draft at the first changed word

Reported by search. High conviction, exact greedy decisions, independent payoff. Helps live text only.

**Bottleneck.** `Draft::new` keeps at most 32 leading text tokens of the first window. `decode_one` scores them all
and `Speculation` drops the rest at the first mismatch, so an early punctuation edit serializes a suffix the
last preview had right. Full agreement on 32 tokens still leaves the rest to single steps.

**Redesign.** Keep the complete bounded token sequence and an index of matching suffixes. Verify a likely stable
prefix with the prompt. After a mismatch, append the correction and a proposed continuation in the same causal
extension: try the old next position for a substitution, then realign at unambiguous runs for insertions and
deletions, and fall back to greedy steps. Grow blocks on agreement and shorten them near the unstable end. A linear
version can use `prefix.store`, `causal` and `truncate` in `BeamCache` directly. A prompt already asks a question of its
own at each position (`Opening` in `decoding/draft.rs`). Pass raw token proposals with sample ranges across preview
rolls and into finals, separate from the audio snapshot. Shown text is filtered and a poor draft.

**Payoff and risks.** The prize is removing serialized suffix steps. If the whole short draft agrees, there is
little to win. Boundary rolls around 6 to 8 s and catch-up is capped at 10 s, so measure where mismatches fall
before blaming the 32-token cap. A missing or late preview must give the same final.

## PERF-015 - Retries compute the same prefix once per temperature

Reported by search (full rewrite for expensive failures, exact in principle). Decoder step adds the sampling path.

**Bottleneck.** When the winning beam loops or is unlikely, `Session::next` discards everything after the prompt.
Each temperature then owns a row, even when draws chose the same tokens. Each raw row
is also copied in `pick`, reduced there on one thread, and gets a fresh weights vector in `draw`.

**Redesign.** One prefix tree per window. Separate a draw's temperature, random cursor, score and stopping state from
the physical row, submit one row per distinct prefix, and split only on different choices. Keep the stride of
`Random::for_attempt` and advance once per logical choice. Preserve the last-resort sample, silence rule, error
precedence and ladder order. Then skip what the failed beam already covered: save the normalized decoder state of
evaluated nodes, about 4 MiB for 1000 rows at width 1024 against 198 MiB of logits, and reproject shared chains with
the embedding alone. A ranked top six cannot reconstruct a draw. The alternative is to follow virtual draws during
the beam, which costs reductions on successful windows too. The hunter prefers lazy reprojection unless failures
dominate. Decoder step: give each sampling row a private distribution and draw in parallel from fixed per-attempt
streams, a secondary improvement.

**Payoff.** Three temperatures sharing a 40-token stem need 40 rows instead of 120, possibly none on a cache hit.
Nothing after they diverge.

**Risks.** Do not shorten the 32-token repetition test to fail faster: real short repeated speech looks the same. A
narrower wave can add a serial decode if it fails. Pinning every layer's K/V costs far more than saved states.

## PERF-016 - Batch independent windows and the audio passes of recovery

**Long clips.** `Walk::finish` waits for the decoded advance before planning the next window. The
long and npsc-long benchmark clips took two windows with zero overlap on both models. Try batching
their searches at the longest advance, committing the second only when its exact start and plan
are confirmed. Count wasted encodes and extra cache space. During recovery the next start is
certain, but the two halves already occupy both decoder stores. Check for reuse from an earlier
attempt before doing more work.

An unfinished segment after a finished one can still move the next start back to the earlier close.
Measure how often that costs a nearly full encode before widening pause planning beyond tails of
11 to 99 frames. A shorter context can lose words well before the cut (see
`reference/whisper-omissions.md`). Never force a minimum advance. Dictation pieces end by 28 s.

**Recovery.** `Pass::pair` still encodes and projects both parts in sequence. With the original
that is three audio passes and three prompt evaluations. Try sharing weight reads across the two
parts while keeping lengths, convolution halos, positions and attention domains separate. The
parent's encoder rows cannot be sliced. Its tokens could serve as proposals only.

## PERF-017 - Live text transcribes old speech again and stalls at a cut

Reported by live. High confidence, and the final can stay identical. Helps the program with live text only.

**Bottleneck.** `Boundary::preview` starts at four frames, refreshes after one more, rolls after 6 s ending quiet or
8 s, and limits catch-up to 9.984 s. The start is fixed in between, so every refresh repeats the prefix plus the 2 s
margin. The agreement wait is a display rule and saves no computation. At 28 s a legal cut can leave 18.016 s
already captured. `TextState::cut` drops the preview and keeps at most one held view, the full cut final has
priority, and `Preview::missing` and `TextState::view` can hold back both the commit and the fresh tail until
several decodes catch up. Another cut can overwrite the held view.

**Redesign.** A tentative transcript indexed by sample: an immutable committed prefix, tentative spans with origin and
overlap anchors, and a latest requested end. Spans survive cuts, and a cut only creates a final obligation. A final
replaces what it owns and leaves everything to its right. Decode a revision window of about 2 to 3 s with a short
left overlap, preferring quiet boundaries, and align token or word sequences at the seam. When behind, decode near
the speaker first, mark the hole and fill it later. Keep one replaceable desired end per tail, dispatch by new
speech, last visible change and expected service time, and let nearly finished useful guesses land. Cancelling on
every frame guarantees starvation.

**Payoff.** Refreshing every 256 ms over 8.192 s of speech encodes 135.168 s of prefixes plus 64 s of margin. A 3 s
cap bounds it at 160 s before dropping redundant jobs. Near rollover, 8 + 2 against 3 + 2 halves positions and
quarters attention pairs.

**Risks.** Untimed previews do not locate words, so seams need alignment evidence or an occasional timestamped bridge.
Repeated phrases, spelling, punctuation and split words widen the repair range. Never drop a repeated word merely
because it is on both sides. The margin and prompt make tiny windows expensive, and too little context makes worse
guesses. Judge by time to a correct stable word, churn and omissions.

*Related:* `notes/todo.md` wants a sweep of preview margin and wait on kdbrain before shortening the window.

## PERF-033 - A finished final of a pause is not shown until the dictation ends

Reported by the work on starting the final in the pause. Helps the program with live text only.

**Bottleneck.** In a pause the driver runs the final search over everything said so far, and it can finish well
before the dictation is known to have ended. `TextState::view` in `crates/roest/src/live/text.rs` builds what is shown
from the committed pieces and the preview alone, so the screen keeps the greedy preview until `Done`, with the better
text already at hand.

**Redesign.** Show the finished guess (`TextState::guess` and `Piece` in `crates/roest/src/live`) as tentative text in
the pause. What follows when someone speaks on has to be designed together with the preview windows, so take it with
PERF-017.

**Risks.** A dropped guess would make shown words change back.

# From audio to jobs

## PERF-020 - Long speech waits for 28 seconds before earlier parts are settled

Reported by live. The exact part is cheap, the new partition a larger accuracy bet. Helps both programs.

**Exact.** `vad/policy/cut.rs` takes the last longest quiet run of at least three frames at or after frame 312. With
best closed pause B, trailing quiet Q and R frames left to 875, no later run can tie when B > Q + R, so the exact cut
can start then. Alone this often gives less lead than today's two-second prediction, and the recording may still end
first. For longer leads, run stable but beatable candidates in slack.

**New partition.** Cut online at the first strong completed pause after about 8 to 12 s, with a short deterministic
lookahead, a late search for the quietest fallback and a hard cap. Decide from frame scores and sample positions
only. Avoid a tiny last piece. At forced seams keep an overlap and assign each word once, but start with independent
pieces at good pauses. Two 12 s inputs cost 28 s of positions against 26 for one of 24 s, but 392 against 676 squared
seconds of attention. The prize is latency, not throughput.

**Decouple command removal first.** `Boundary::last_word_start` cannot cross a cut, so a cut inside a submit phrase
could type part of the command or lose speech. Keep the command decision on its own score history and withhold
commitment of ranges a trim can reach.

**Risks.** Smaller pieces change context, capitalization, punctuation, filtering, speech-rate limits and whether
recovery is considered (nine seconds at least). Test omissions and repetitions at seams.

## PERF-021 - Sample history and spectrogram are tied to one growing clip

Reported by live (medium alone, mainly enables the rest), always-on and threads.

**Bottleneck.** Audio is copied into a message, appended by `Boundary`, which keeps every sample through `Finished`,
and copied into growing clips by `Input::through`, which rebuilds the whole clip when it is shared. With one worker
that fallback is rare. `Spectrogram::section` copies the prefix out of its shared blocks, one per request that added
frames, computes the edge and rescales a fresh vector, and `MelSection::copy_to` copies again. Without previews the clip starts cold at
the final. At the 300 s cap the samples alone are 19.2 MB. `feed` waits only for audio the owner has not taken, so
inference backlog is unbounded.

**Already on our list.** From `notes/todo.md`: an open-ended dictation keeps all its audio, about 230 MB an hour, a
WAV file is loaded whole, and finished dictations can pile up if the engine falls behind.

**From the defect hunt (live, a resource risk).** The documented 30 s bounds only the mailbox. Each `Finished` keeps its
whole `Boundary` in an unbounded queue, however promptly updates are read. Once `Updates` has been dropped the driver
still transcribes everything, though nobody can get the text. Count audio until its last needed decode, release settled
audio, and report overload or a lost consumer. Unread updates have no limit on purpose: only the newest text of a
dictation waits, and the rest grows with the number of pieces and dictations.

**Redesign.** Immutable sample blocks with absolute offsets and cheap frozen views, and a producer that publishes
complete raw spectrogram tiles with peaks. Release blocks when lookback, seams, jobs and repairs no longer need them.
Bound inference backlog separately: hold back file input, report loss for live input, never block the microphone.
Rows can be shared across starts: a 512-sample frame and 160-sample hop give five phases, computed on demand, with
edge rows rebuilt. Scale directly into the convolution input, with a range maximum over tiles. Keep each clip's own
peak: a shorter range must see nothing from the discarded suffix. With an unchanged clamp, interior scaled rows and
convolution outputs can be reused. These savings end at self-attention.

**Local.** Build `Spectrum` roots and Hann coefficients once: `transform` rebuilds both for every edge. Run tiny
updates inline or on a small subset, since 17 fresh frames wake the pool for two tasks. Return per-task peaks
instead of a serial scan. `cancel.check` runs per 3000-frame batch, so a cold piece runs its whole transform
between polls. Keep the present transform.

**Risks.** Do not cache many wide intermediates on the Xeon without checking memory traffic. Always-on sees it mainly
as protection against long stalls.

## PERF-022 - A second attempt decodes a recovered window again whole

Reported by search and live. Small and rare. The rest of the finding has landed.

`Attempt::again_in` takes over a window of the first attempt if its start, length and remaining audio are the same.
A window that recovery tried in two parts is taken over only if both contexts give the same length for any audio
(`AudioContext::always_as`). Otherwise `Pass::window` encodes and decodes the window itself again, though only the two
parts can come out differently, and sometimes not even those. It takes a window of at least 28 s with the default
margin, sound left after its last segment, and a clip with more text than fits in the audio.

Keep what the window gave before `Split::settle` replaces it, with its own number of fallbacks, so that those of the
first pair are not counted twice. Compare the two windows that `Split::parts` gives in each context rather than the
contexts, and decode only the pair. `WindowReport::reused` then has to say which of the two was reused. A prepared
search that takes its audio context apart from `Plan` would also spare making the plan again from the options.

# Threads

## PERF-024 - Placement and width of the pool

**Placement.** Phase ranges already belong to stable worker numbers. Linux counts sibling sets within
the loading thread's affinity mask and caps the default by available parallelism, but `cpu::physical_cores`
keeps no L3 identities. Measure the benefit of keeping workers and the bands they help in one L3 group.
Keep the caller unbound, respect quotas and partial masks, and fall back to unbound workers. Rigid
per-core pinning can strand work on a loaded desktop. Setting affinity needs a platform interface
within the engine's dependency and unsafe code rules.

**Coordination.** Measure a fixed active subset across several phases of PERF-008, especially for narrow
steps. Can one group handle them? Every worker now acknowledges even an empty range. Changing that
needs a proof in `pool/loan.rs` that every possible reader still leaves before the borrowed job goes
away, including after a panic. Compare a flat join with representatives on machines with several L3
groups. Measure wake latency and tail times with the shorter idle wait between tokens under load.

**Admission.** Measure a maximum width for background work, and the value of lending idle workers
to another caller while the first works alone. Callers of one engine already take turns between
cancellation checks in `engine/turns.rs`. Measure workspace allocations when urgent calls frequently
interrupt long ones before keeping more than one spare.

# Always on

## PERF-028 - Three threads wake for every 32 ms of sound

Reported by always-on as a larger ownership change. First priority for wakeups.

**Bottleneck.** Capture sends 31.25 frames a second to a relay that does essentially nothing in normal listening,
which sends them on to the owner. The channel holds 8.192 s and the owner another 30 s, which can hide growing lag.
The copies alone would not justify a rewrite.

**Preferred.** The listener's owner runs one readiness loop over the recording socket and a wakeable inbox for
commands and completions. The program supplies the socket, the library a synchronous state machine. Worker, output
and typist sleep until needed. Reopening devices, dumps, logging and drawing stay outside. Use a persistent receive
buffer with a cursor, decode into reusable storage, drain in bounded turns, and keep the watchdog deadlines even
under a stream of control messages.

**Second choice.** An independent reader writing to one bounded sample ring that wakes the owner only at its next
decision, about 12.5 times a second idle and 31.25 active. Remove the relay either way. A full ring must still
report the first refused sample, and arming sleep must recheck the write index.

**Risks.** Losing the independent drain when detection stalls under Whisper load. Require bounded worst-case service
time and visible server overruns before the preferred version. Keep the 32 ms request at first: 80 ms can delay
scores, and a smaller one adds wakeups.

## PERF-031 - Dense layers of the word classifiers

Try keeping a panel of outputs in registers in `wake/classifier.rs`, preserving addition order and supporting
arbitrary layer widths. Compare `word_us` and the digest in `brokkr bench wake`. The whole classifier for
`hey_jarvis` costs about 0.13 ms of one core per second of audio on plantasjen. Keep all roles observable on
every hop, including failures and the refill after each failure.

**Exact digital silence.** When a whole receptive field and classifier history are proven constant after PCM
conversion, advance without running the networks until the input changes. Never by an energy threshold, and never for
speech detection. A working microphone may almost never produce it, so the hunter would not prioritize it.

## PERF-032 - Small work per frame in the listener

Reported by always-on. Local changes, none a first bet.

Fuse the finite check, peak and PCM conversion while filling the wake buffer. Replace the result vector per hop with
immediate delivery. Avoid moving a whole `FrameBuffer` through `mem::take` per call. Keep the latest gap, first
speech and pause statistics incrementally for `Boundary::candidate`, which scans backwards every frame with submit
enabled and rescans near the limit. The scans are bounded per piece. Midpoints of growing pauses, ties and the
fallback must stay as they are.

# What the hunters would do first

- *Encoder:* PERF-002 on the Xeon, then what is left of PERF-001. The
  preview encoder of PERF-005 is separate research.
- *Decoder step:* The dense products of PERF-008 and PERF-009, PERF-010,
  then PERF-011.
- *Search:* PERF-013, PERF-014, PERF-015, in that order.
- *Live:* PERF-017, PERF-020, PERF-021.
- *Threads:* PERF-008, on the runtime of PERF-024.
- *Always-on:* PERF-028, then PERF-031.

# How the hunters would judge a result

- Implement each change whole and compare it with its predecessor, on both Ryzen machines and the real Xeon. Forcing
  AVX on a Ryzen does not reproduce the Xeon's cache. Use small and medium, short fitted windows, lengths between and
  1500 positions, cold and warm.
- Measure end of speech to final, revoking a preview to the first token of a final, median and tail per step, prefill
  time per accepted token, age of correct text on screen, and CPU time and wakeups per second of audio. Separate
  previews on and off. Look at idle worker time, cache traffic, unpack counts and spills to see if the claimed cause
  was right. Change the input between runs so that a cache hit does not pass for speed.
- Count encoder positions, cross projections, prefills and their lengths, traversals by batch size, distinct rows,
  accepted depths per block, discarded windows, cleaner retries and revoked work. `report.rs` counts started
  fallbacks, not unique rows, and its overlap excludes recovery.
- Require identical finals across thread counts, preview histories, job timing, cancellation points, reused
  workspaces, paired and single streams, and shorter windows after longer ones. Work partitions, summation order and
  rounding must be fixed independently of workers and neighboring rows.
- Exercise lengths around 16, 24, 48, 64 and 256, prompts of 36 and 37 tokens, five persistent beams, all-closing
  rows, mixed raw and ranked rows, mixed weight formats and recovery.
- For changed arithmetic, precision, padding, cuts or search policy, require no worse Norwegian word errors,
  omissions, repetitions, invented text and retries. Audit every window that recovery saves today. For the wake word
  compare rises, held scores, misses and false alarms per hour.
