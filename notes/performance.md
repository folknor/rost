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

## PERF-001 - Window products schedule 32 output columns for the whole window

Reported by encoder (first priority) and threads. Both: high-conviction rewrite.

**Bottleneck.** `VectorGemm::strip` in `kernels/gemm/encoder.rs` allocates reusable thread-local sums of N x 32
floats, clears them, traverses all K slices, gathers panels into one row at a time, then calls the epilogue. The
48-position blocking is inside the K loop, so it bounds neither the live sums nor the distance to the next update
of one sum, and the scheduler cannot see it. What the schedule buys is real: each q5 panel is unpacked once for all
positions, and many workers read the same input together.

- *Repeated input traversal.* Every strip scans the same input again. In small's contraction at N=1500 the input is
  144,000 40-byte InputBlocks, 5.49 MiB, traversed by 24 strips: 132 MiB of logical traversal even with perfect
  reuse across the four panels in each. Medium's hidden input is 7.32 MiB before weights, residuals or output. The
  Xeon's whole L3 is 12 MB. Float hidden inputs would be 17.58 and 23.44 MiB.
- *Large private sums.* Small's contraction takes six 512-deep integer passes over 187.5 KiB of sums per strip, or
  twelve 256-deep float passes. The first convolution, at 3000 frames, has twice the sums.
- *Indivisible tail.* Occupancy is strips / (cores x ceil(strips / cores)), assuming equal tasks and simultaneous
  starts, for products back to state width, including the expensive contraction:

  | State | Strips | 16 cores | 12 cores | 6 cores |
  |---|---:|---:|---:|---:|
  | 768 | 24 | 75% | 100% | 100% |
  | 1024 | 32 | 100% | 89% | 89% |
  | 1280 | 40 | 83% | 83% | 95% |

  Faster claiming cannot fix it, and perfect divisibility does not protect against a late worker.
- *Shared cache lines.* `Inputs::gelu` through `gelu_blocks` writes one 40-byte block per hidden row beside blocks
  other workers write. Adjacent blocks often share a 64-byte line, down the whole window, and dynamic assignment
  makes concurrent ownership likely. `Inputs::attend` can give adjacent heads two blocks each with the same effect.
  Even 128-byte float strips can share boundary lines when the base is an ordinary `Vec<f32>`, as for
  `EncoderState::rows` and `convolved`. `Buffer(Vec<Line>)` is aligned, but alignment alone cannot separate
  40-byte blocks.
- *Work share.* In units of N D^2 the fixed linear terms of small total 171.625, 96 of them the feed-forward pair
  and 24 the final projection. Attention adds 4.69 at N=150 and 46.88 at 1500. The pair is then about 54% and 44%
  of the multiply-adds. These are work fractions, not time.

**Redesign, encoder's.** Make the unit of work a cache-sized rectangle with an explicit destination.

1. Pack for the consuming kernel as the producer finishes. For integers, group a small set of positions by K block
   with contiguous quads and separate nearby scales and corrections, and give a producer a whole aligned panel: 24
   positions by 32 channels is 960 bytes. Floats can use K-major groups of six positions. Drop the long row
   strides and the final panel-to-row gather where the destination can take panels. Keep a row-friendly f32
   residual for the norms.
2. Compute a rectangle of positions and output channels through K in fixed order. Start with 48 or 96 positions by
   64 outputs, 12 or 24 KiB of sums, subdivided for registers and L1. Initialize accumulators on the first K slice
   and deliver directly on the last. Keep adjacent rectangles with the same weight panel on the same worker. Choose
   the number of position bands to fill the machine and bound scratch. One band can be right for short windows. Do
   not unpack the model once per small register tile.
3. For the pair, put a team on a band of positions. Normalize and pack once, expand a slab of hidden channels with
   bias, GELU and packing in the producing kernel, then consume that slab across all contraction outputs before
   recycling it. 96 x 512 quantized hidden values are 60 KiB, and 96 x 768 f32 sums 288 KiB split among the team.
   Each output owner keeps its part through successive slabs, with bias and residual added once at the end. Double
   buffer only if overlap beats the full team on each. On short windows prefer one team, even a single full slab.
   Avoid a global barrier per small slab.
4. Carry rows through the next norm and QKV as soon as their residual is complete. At the last layer route them to
   final normalization and a packed input shared by all audio projections. Do not force every decoder layer's
   weights through the cache for each tiny band.

There is no all-window dependency between the two MLP matrices, nor between contraction and the next QKV. A head
needs its whole window of K/V, and an output row needs all its heads. A first complete version can keep a barrier
at each attention and run the row work between in bands. Keep the decoder's small-batch engine separate.

**Redesign, threads'.** Schedule rectangles chosen per product, with exclusive ownership of lines and contiguous
bundles per L3 group: a precomputed balanced cut, plus a small reserve for late workers, stealing within the group
first.

- For narrow float destinations expose 16-column panels where needed (48 panels at width 768, three per worker on
  16). Keep 32-column strips where reuse pays. q5_0 weights feeding f32 residuals do not need the 32-wide output
  quantizer, but the kernel needs a narrower strip variant or a position split. Do not split the dot product.
- Prefer a few position slabs where ownership gets cleaner. At 768, two slabs of 24 strips give each eight-core
  group three strips per worker for its half-window, and that ownership can carry from the attention output through
  projection, norm, expansion, contraction and the next norm. Store wide quantized intermediates in aligned
  strip-major form, or let one task write a line-aligned bundle: eight 40-byte blocks fill five lines. Do not reduce
  a 96-strip expansion to 12 tasks without another split.
- On the Xeon use one group and keep whole-window strips where they divide. Split only enough to balance the tail,
  planned in advance: 32 strips on six cores is five whole each plus a third of one of the other two, split by
  position with complete K order.
- Expose the cuts inside `VectorGemm::strip`, `floats` and `integers`, reusing `Rows::slice`,
  `BlockRows::row_start` and the disjoint `Tile`. A new parallel loop around the current write would run the inner
  pool inline.

**Payoff.** The dense products are most of the encoder. The fused GELU-to-block path already avoids a full float
hidden array on q5, so the gain must come from removing the full quantized intermediate, from better products, and
from balance.

**Risks.** Trading activation traffic for repeated weight traffic and unpacking. Small's two q5 matrices are
3.09 MiB per layer, and replaying them from memory for every 48 positions can lose badly. Two groups that each own
half the positions both read all the weights, so for large matrices or short windows weight ownership across groups
may be better. A 1500 by 3072 hidden matrix is 17.6 MiB as floats or 5.5 MiB as InputBlocks. Bound the live slabs
and do not duplicate a workspace per worker.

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

## PERF-003 - Self-attention moves Q, K and V twice before using them

Reported by encoder (high conviction) and threads (part of its encoder ownership rewrite).

**Bottleneck.** `EncoderScratch::self_attention` writes N x 3D f32 QKV, takes strided views with `stacked::Qkv`, and
`WindowCache::store` rereads K/V and scatters it by 16-position chunks. Small at full length writes 13.18 MiB of
QKV, then reads and writes another 8.79 MiB each per layer. Direct output saves about 211 MiB of logical copying
over 12 layers. The scatter gives only ten tasks at N=150, and ownership changes at every phase. With norm, store,
attention, output, norm, expand and contract that is eight ordinary pool dispatches per layer.

The cache `Shape` puts every head in a chunk before the next chunk, so a worker following one 64-wide head takes
8 KiB and jumps 96 KiB on small, 128 KiB on medium. `heads` in `kernels/attention/encoder.rs` builds a transposed
table of mutable slices on the caller: 18,144 fat references at 12 heads and 1500 positions, about 284 KiB. It
hands out 24 queries of one head per task, 63 walks over that head, and both cache groups can stream the same head.
There is no quadratic score matrix to remove: the online softmax is already bounded at 24 x 64 scores.

**Redesign.** Give each head contiguous Q, K and V destinations. Keep Q dense in the head, write K as 16-position
panels transposed in registers from complete projection tiles, and V as contiguous position runs per 16-channel
strip, for example four position panels together for the 64-position loop. Align so a writer finishes whole lines.
Pack or index QKV weights by head. Threads would schedule the six 32-wide strips of a head's Q, K and V together
in one cache group. A head's query blocks run as soon as its K/V and their Q are ready, independent of other
heads. Write results straight into the packed input of the output projection. This removes the reference table and
the scatter, and places the exchange from head to position ownership once, where three states have become one.

For long windows specialize the width-64 loop: accumulate QK into strided score slots with scale and running
maximum on store, without `dots`, its copy and the separate scale pass. Compute powers and denominator together as
now, feed values as contiguous strips, and keep numerator, maximum and denominator local. Block neighboring query
tiles against a common K/V range if that improves reuse: a full head's K/V at 1500 is 750 KiB. Keep encoder K/V f32
at first, since they are reused many times and widening per tile costs.

**Risks.** Extra scratch while heads overlap, visibility of a partial cache, starving the last head, and more score
and register pressure with larger groups. Bound outstanding slabs, prioritize the last producers, and never block a
worker that holds the last runnable producer. Keep the 64-position update order fixed, mask inactive lanes before
maximum, powers and loads, and keep a correct path for odd widths, incomplete panels and mixed matrices.

## PERF-004 - The audio cache is scattered across heads when written and when read

Reported by decoder step (first priority, high-conviction rewrite), encoder and threads.

**Bottleneck, reading.** In `kernels/key_values/shape.rs` the outer index is a chunk of 16 positions, then head,
then K and V. A medium worker reads 4 KiB of f32 keys and advances 128 KiB to its next, then returns for values
strip by strip. bf16 halves both numbers. Nearby addresses often belong to other workers, which is poor for address
translation, prefetch and cache sets. The four-chunk limit in `sum_values` bounds one symptom.
`Batch::part` in `kernels/attention/decoder.rs` builds all scores for a piece, scales, takes powers, then walks V.
Audio K and V per step at 1500 positions are 105.5 MiB on small and 281.3 MiB on medium. At 350 positions, five
seconds of speech with the default margin, 24.6 and 65.6.

**Bottleneck, writing.** `VectorGemm::audio` already avoids a giant dense stack for 64-wide heads, which should
stay. But `AudioCache::write_heads` begins every layer serially, grows and zeroes chunks, builds a vector per head
of borrowed chunk parts, and hands one head of one layer to a worker, which runs four 32-channel strips, finishes a
temporary row and calls `Head::put`. Keys use strided scalar stores, and bf16 does a read-modify-write per element
in `Bf16Line::set`. Full medium has 384 head vectors and 36,096 chunk descriptors per projection. Widths not
divisible by 32 fall back to `audio_rows`, which rewalks the stack every 16 positions. First growth zeroes about
106 MiB on the caller for small in f32.

**Redesign.** The encoder writes directly to [layer][head][position tile], contiguous in time within a head.
Decoder step would start with 64 positions, four K panels of [64 channels][16 positions], then V as four
[64 positions][16 channels] strips. Encoder would use contiguous head ranges with independent K and V planes. Both:
complete line stores, writers that initialize their own output and padding, generations published only once
complete, and no transpose at decode time. For mixed stacks, prepare float and quantized inputs in parallel by rows
once. Today `Shared::product` quantizes the whole buffer on the caller. Keep `WindowCache` independent.

Deliver bf16. At 1504 padded positions small's stack goes from 105.75 to 52.88 MiB, medium's from 282 to 141.
Halving saves about 141 MiB per medium step at 1500, about 13.7 GiB over 100 steps, and about 33 MiB per step at
350. Decoder step calls switching to the existing format a local change available today, and the contiguous
producer and reader the rewrite. On AVX compare the split shifts and joins with 128-bit loads unpacked with zero
into high words. Keep f32 accumulation, and if needed keep sensitive layers f32, fixed per model.

Each head or fixed range takes all queries of its stream: score a small tile, update maximum, denominator and
weighted V sum per query, retire the tile, adapting `flash_body` and `heads`. At prefill put position tiles outside
the query tiles. Normalize once, then emit two InputBlocks per 64-wide head when the output is q5_0. Schedule
independent (stream, head, fixed range) tasks, separating the two recovery windows, with a fixed merge tree by
position. If online rescaling costs too much at five rows, keep the piece-local two-pass softmax over contiguous
planes. Just adding an online softmax to five rows is a weak bet.

**Higher ceiling, less certain (decoder step).** Quantize K with a scale per position and head and Q once, pack for
integer dots, V bf16 at first. The q5 pair-dot proof does not cover signed 8-bit keys and queries. Extra conversion
could eat the saving on AVX. Skipping audio blocks by a proven bound on their attention mass should come only after
dense streaming: loose bounds, five-beam unions and metadata may erase it, and no local bound guarantees unchanged
choices. The main rewrite keeps full visibility.

**Risks.** Precision needs accuracy and read-speed checks on both CPUs, one and five beams on the Xeon, including
timestamp and silence decisions. Halving storage does not halve the projection arithmetic.

*Related:* `notes/todo.md` already has timing bf16 against f32 on kdbrain.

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

**Bottleneck.** `Engine::spare` reuses allocations only. `Decoder::new` calls `next_window`, which resets text and
runs `EncoderState::finish` into `Storage.cross`, so projected audio is bound to one search. The draft is checked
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

# Decoder step

## PERF-008 - The decoder's caller works between every parallel phase

Reported by decoder step (high conviction on removing serialized preparation) and threads (its first rewrite).

**Bottleneck.** `Decoder::advance` opens one pool region per step, so there is no thread wakeup per product. But
`Region::phase` publishes a borrowed job, the caller runs the last range, and every worker must respond, even with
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
  head first. This needs a head-local cache view and scoped writer like `AudioCache::write_heads`.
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
and the caller 2238. The head-divisibility test uses the whole pool even inside inline tasks, building partials and
a merge for one executor.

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

## PERF-012 - Vocabulary scores are kept whole and read again to rank them

Reported by decoder step (medium on five rows, stronger on prefill and fallback), threads (below the layer rewrites)
and search (medium value).

**Bottleneck.** `Tiles::score` fuses projection, masking and top candidates per 1024 words but keeps nearly the
whole logits matrix. `finish` then divides by query, so at most five workers, one for greedy, read all word scores
again for `log_sum`: about 980 KiB over five rows, written by the whole team. Static division gives two of 16
workers four tiles and fourteen three. When every beam has just closed a segment, one task runs the suffix product
alone. (Decoder step puts that suffix at 49152, up to 2713 entries. Threads puts it at 50176, up to 1689.) One raw
row, or one that may take words, forces the word product for all rows, closing ones too.

Prefill passes empty selections and skips `Tiles` altogether. A full draft writes 34 by 51,865 floats, 6.73 MiB,
which are copied into `Attempt::pick` and ranked serially, and other streams' rows are copied out of the first
buffer.

**Redesign.** Each fixed token range gets a worker-local score buffer, and after suppression computes maximum,
exponential mass relative to it, validity and best candidates, reusing `micro::add_powers`. Merge summaries in fixed
token order, rescaling to the larger maximum. Never build a global logit row for this. Balance panel ranges by
projected width, independent of the reduction tiles. Compact the rows that may take words before projecting, split
the suffix, and compute end-of-text and legal timestamps directly. Pass per-position requests to prefill:
`Session::new` needs only the no-speech logit, the full log sum and a reusable first row for retries, and
`Session::verify` needs greedy results under known progress. Delay errors from rejected speculative rows until
consumed.

Preserve the decision order in `scoring.rs` and `rules.rs`: suppression, blank and end rules and time interval
before the masses, timestamp mass strictly against the best non-time score, the normalizer over both groups,
merging of endings only for beam ranking and only after that, higher score then lower ID, and an all-masked range
as zero mass distinct from NaN or positive infinity.

*Also local:* avoid projecting the same prompt position twice when the start and last positions coincide on timed
English-only models (search).

**Risks.** Rounding changes from the joined eight-lane sum. Use the same partitions for alone, mixed, prefill,
replay and fallback. If accuracy suffers, threads would keep ordered lanes and only fix the balance. It leaves
nearly all vocabulary weight traffic. A shortlist or certified top-k cannot give the missing probability mass.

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
   suffixes from other paths, an earlier attempt or a preview. Proposals affect only which rows are computed early.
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
length and commits one position for branches, and `Activations::forward` assumes equal tokens per text and
positions by modulo: both must change. Descendants attend to ancestors and themselves only.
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
and `Session::verify` drops the rest at the first mismatch, so an early punctuation edit serializes a suffix the
last preview had right. Full agreement on 32 tokens still leaves the rest to single steps.

**Redesign.** Keep the complete bounded token sequence and an index of matching suffixes. Verify a likely stable
prefix with the prompt. After a mismatch, append the correction and a proposed continuation in the same causal
extension: try the old next position for a substitution, then realign at unambiguous runs for insertions and
deletions, and fall back to greedy steps. Grow blocks on agreement and shorten them near the unstable end. A linear
version can use `prefix.store`, `causal` and `truncate` in `BeamCache` directly. Request ranks at selected positions
(PERF-012). Pass raw token proposals with sample ranges across preview rolls and into finals, separate from the
audio snapshot. Shown text is filtered and a poor draft.

**Payoff and risks.** The prize is removing serialized suffix steps. If the whole short draft agrees, there is
little to win. Boundary rolls around 6 to 8 s and catch-up is capped at 10 s, so measure where mismatches fall
before blaming the 32-token cap. A missing or late preview must give the same final.

## PERF-015 - Retries compute the same prefix once per temperature

Reported by search (full rewrite for expensive failures, exact in principle). Decoder step adds the sampling path.

**Bottleneck.** When the winning beam loops or is unlikely, `Session::next` discards everything after the prompt.
Each temperature then owns a row, even when draws chose the same tokens. Mixed raw rows also go through
`Tiles::raw`, a copy in `pick` and a fresh weights vector in `draw`.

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

## PERF-016 - Windows of a long clip wait for each other, and recovery repeats work

Reported by search. Windows: conditional opportunity, ranked below reducing depth. Recovery: cheaper and exact.
Encoder reported batching the pair, medium value.

**Windows.** The next start comes from `segments::cut`, so windows run one after another. An unfinished segment after
a finished one can discard its text, advance only to the earlier close and cause another nearly complete encode and
decode. Plan the next start at the longest advance, encode ahead when little overlap is expected, feed independent
streams to `prefill_batch` and `step_batch`, and commit in order once the start is confirmed. The safest case is
while recovery is outstanding, since recovery cannot change the next start. To cut real overlap, extend pause
planning to choose confident ends before problem cuts over the whole clip. Today only a tail of 11 to 99 frames
looks for a quiet 200 ms centered at 20 to 26 s. This adds memory and can add encodes. Never jump unconditionally
to the end, and a hard minimum advance is unsafe. Dictation pieces are cut near or before 28 s, so a rewrite only
for crossing 30 s misses that workload.

**Recovery.** `Pass::pair` encodes and projects both halves in sequence and decodes them together. With the original
that is three audio passes and three prompt evaluations. Move the `credible` check into the pair driver: when one
half has a definitive winner that fails, stop the other, which cannot rescue the pair. This saves only the unmatched
tail. Keep the combined gain, repeated-passage and word retention checks. Encoder and search both want paired
sections with separate lengths, halos, positions and attention domains sharing weight reads. Reuse parent tokens as
proposals only. Slicing the parent's encoder rows is not valid.

## PERF-017 - Live text transcribes old speech again and stalls at a cut

Reported by live. High confidence, and the final can stay identical. Helps the program with live text only.

**Bottleneck.** `Boundary::preview` starts at four frames, refreshes after one more, rolls after 6 s ending quiet or
8 s, and limits catch-up to 9.984 s. The start is fixed in between, so every refresh repeats the prefix plus the 2 s
margin. The agreement wait is a display rule and saves no computation. At 28 s a legal cut can leave 18.016 s
already captured. `TextState::cut` drops the preview and keeps at most one held view, the full cut final has
priority, and `Preview::missing` and `TextState::snapshot` can hold back both the commit and the fresh tail until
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

# From audio to jobs

## PERF-018 - The final starts only after the whole silence wait

Reported by live (first priority: high leverage, needs accuracy validation) and always-on. Helps both programs.

**Bottleneck.** The default silence wait is 62 frames, 1.984 s. `Boundary::candidate` can predict a removable submit
word or an upcoming cut, but not an ordinary silence end. `Boundary::finish` includes all recorded room sound, so
the range keeps growing and no earlier decode is the final. Without previews, even the first transform waits.

**Redesign.** Change what the final hears on a silence end, not when silence is decided. Keep every sample and keep
the detectors running. After ten clearly quiet frames (320 ms) past the last non-quiet one, freeze a range by sample
index and run the real final on it. On a confirmed silence end use that same range whether or not the worker ran.
Unsure, failed and incomplete frames and possible commands are never trimmed as padding, and in doubt the full
recording is used. Speech, a cut, cancel or loss invalidates it. Submit, limits, faults and interruption keep their
rules. Reuse `Piece::confirm` and the pending request identity, and never publish the guess as committed.

**Where they differ.** Live freezes as soon as the ten-frame guard is there, up to 52 frames, 1.664 s, of lead, and
adds a sample-level veto for activity in the excluded tail. Always-on waits for about 16 quiet frames before
freezing the ten-frame tail, 46 frames, 1.472 s, of lead. Live also proposes testing the same planned duration with
synthetic silence, and one canonical end shared with a confirmed submit word as a separate decision. Its smaller
step is to prepare the exact submit prefix when a non-quiet frame arrives, before speech confirms it.

**Payoff.** For an idle worker the wait after the end becomes about max(0, job time - lead). There is less work as
well: 4 s of speech is about 316 positions instead of 400.

**Risks.** Accuracy is the hard part. Room sound changes the mel peak, edge, attention, timestamps and retries. Reject
it if soft endings are lost or loops increase. Pauses followed by more speech waste work, especially on the Xeon,
and a candidate competes with previews and queued finals. The choice may never depend on which result finishes
first. If the exact input must stay, always-on and live would only prepare stable spectrogram blocks early.

## PERF-019 - One job at a time, and the right to run is the right to publish

Reported by live: high confidence for contention, little for an isolated final. Threads describes what the pool can
offer.

**Bottleneck.** `Owner::busy` serializes jobs. Finished dictations go first, then sealed pieces, the candidate, then
preview. A new candidate revokes a preview at once. With submit enabled, almost any speech after ten quiet frames
can predict an end, occupy the worker until the word passes 62 frames, and displace a possible cut. A candidate that
disappears can throw away a completed result even if the same cut returns.

**Redesign.** One scheduler with several continuations and one CPU budget. The owner alone decides events, validity
and publication. Oldest ended dictation first, sealed work during speech, reserved service for a stale screen, then
predictions by expected lead. Prefer a stable cut to a weak submit guess, and keep both keys. Promote on
confirmation without a restart, revoke invalid work, suspend displaced work at safe boundaries. Separate identities
for publication and reuse, with a small cache of exact predictions within a recording. Never revive a cancelled
request, nor cache a speculative failure as a gap.

*Engine interfaces.* Separate encoded rows and projected audio from the search (PERF-006). Let `encode` yield after
whole layers with a cursor. Turn `Session` into an owned continuation that yields with no open beam change, carrying
window progress, recovery halves and the cleaner's retry. Batch independent ready searches, but never wait to form a
batch, and use fixed final kernels if arithmetic depends on neighbors.

**Already on our list.** From `notes/todo.md`: give urgent work priority in the engine's thread pool, if fylgja
measures that "stopp" is heard later while dictation is transcribed. All callers take turns today. See
`notes/fylgja-long-dictations.md` and PERF-024.

**Risks.** Two full pools can thrash cache and bandwidth. Prefer time slicing on six cores. Scheduling cannot reduce
the arithmetic of one final. Preserve ordered handover, consecutive commits, `Done.shown` and one terminal event.
Drop superseded guesses first, never admitted audio or a final.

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
that fallback is rare. `Spectrogram::section` bypasses its cache on lock contention, copies the prefix, computes the
edge and rescales a fresh vector, and `MelSection::copy_to` copies again. Without previews the clip starts cold at
the final. At the 300 s cap the samples alone are 19.2 MB. `feed` waits only for audio the owner has not taken, so
inference backlog is unbounded.

**Already on our list.** From `notes/todo.md`: an open-ended dictation keeps all its audio, about 230 MB an hour, a
WAV file is loaded whole, and finished dictations can pile up if the engine falls behind.

**From the defect hunt (live, a resource risk).** The documented 30 s bounds only the mailbox, and the 8 MiB only
`Update::Text`. Each `Finished` keeps its whole `Boundary` in an unbounded queue, however promptly updates are read. `Done`
events, with their texts, can queue without limit at no charge. Dropping the receiver after a charge leaves the charge, and
failed sends still add to it. Count audio until its last needed decode, release settled audio, reserve room for endings,
and report overload or a lost consumer.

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

## PERF-022 - The full-context retry can repeat an identical search

Reported by search and live. Medium-value local change.

`Cleaner::clean` can run the whole transcription again with full context after the speech-rate test, even if the
first options already used full. Skip that duplicate. When a fitted context saturates at full, reuse identical
ordinary windows one by one: later advances and recovery halves can differ, so the first window alone is not proof.
Let both passes share one prepared input: `transcribe_growing` rebuilds the scaled section and edge, and plain
`transcribe` repeats the FFT. When only padding changes, carry the failed text as proposals. A 3 s piece goes from
250 to 1500 positions, so an avoided pass is valuable. The shorter nonempty alternative from `better_of`, fallback
on retry failure and cancellation must stay.

## PERF-023 - The driver rebuilds the snapshot after every message

Reported by live and always-on. Local change, mostly for long dictations.

`Owner::drive` calls publish, finish and schedule after every message. Publishing reconstructs a snapshot: it walks
the pieces and clones tentative text, then compares and clones again, even when no text changed. røst's own output
thread ignores `Update::Text`. Keep a dirty flag, append committed text and gap offsets incrementally, let a
subscriber that only wants finals skip it, and keep an index of the first unfinished piece. Keep completion
processing independent of audio. The defect hunt adds that the program sends whole files one 32 ms frame at a time, so
the copying grows with the square of the length.

# Threads

## PERF-024 - The pool has interchangeable workers, one turn and long polling

Reported by threads as the runtime under PERF-001 and PERF-008. Its biggest value alone is predictable latency under
load. Encoder asks for the same kind of phases and explicit tiles.

**Placement.** `cpu::physical_cores` finds the sibling sets and then discards every identity. `Pool::new` makes N-1
interchangeable workers and counts the caller. Nothing keeps two workers off one core or gives a range the same L3
on the next token. Derive allowed CPUs from the creating thread's mask, group by shared L3, respect quotas, use
stable identities, and place the engine's own workers in their group where permitted, never the caller's thread.
Fall back to unbound. Rigid per-core pinning can strand work on a loaded desktop. The hunter would use N compute
workers for a large step with the submitter mostly asleep, and keep the same mapping of panels, heads and weights
across tokens.

**Coordination.** Work descriptors and generation signals per group. For dense joins, complete locally, exchange
between representatives, release locally, with a flat join on one L3. Keep a fixed active subset for a run of work,
so a small merge need not summon everyone. Measure whether one group is enough for narrow steps. A fixed smaller team
for all decoding would be a poor bet.

**Waiting.** Outside regions, workers spin, yield after 50 us and sleep only after 2 ms, about 30 worker-ms of
possible polling per burst at 16 threads. Inside a region they yield every 4096 spins and never park, even while the
owner allocates, runs a callback or is descheduled. Spin briefly only when dependent work is imminent, park on an
explicit end or exclusion, keep a bounded warm wait between tokens, and wake only the assigned workers. Use a
separate condition variable so callers' park tokens survive. The defect hunt adds that a yield does not guarantee that a
lower-priority thread runs: a caller raised to real-time priority on the same CPU as its worker can wait forever for it.

**Admission.** `turn` serializes a whole `Decoder::advance` but only one ordinary encoder operation, with no
cancellation and no fairness, so a cancelled waiter can be stuck behind a long prefill. Offer priority, fair service,
a maximum width, giving up a group at a layer, slab or token boundary, and withdrawal while waiting. For live: prompt
revocation, finals before replaceable previews, and fewer cores for background work. The engine keeps one spare
workspace, so overlapping calls repeatedly allocate large buffers. Keep a bounded set if that becomes common.

**Failure protocol.** Keep the rule that all readers leave before a borrowed job goes away. Catch unwinds at the plan
boundary, save the first payload, abort and wake every waiter, count queued and in-flight tasks separately, and wait
for quiescence. A caller panic wins. A plain barrier waiting for a failed participant hangs.

**Risks.** A faster median with an occasional hung generation or delayed stop is a loss.

## PERF-025 - Cancellation waits for whole projections

Reported by encoder, decoder step, live and threads.

`encode` checks before the convolutions and at layer starts. `EncoderState::finish` checks before and after the entire
stacked projection, on medium 48 D-by-D products, equal to four encoder layers of linear work. `write_heads` starts
one long task per layer and head with no check inside, 144 of them on small. The decoder checks per layer but not
before or inside the vocabulary projection. A revoked preview can hold the only live worker throughout, which delays
the final behind it.

Check between bounded groups of projections and bands, during the convolutions, and before scoring. `Cancel` wraps a
closure that is not `Sync` and may reenter the engine, so keep polling it on its caller, outside clip and scheduler
locks, and publish an atomic stop to the workers. Drain started writes and never publish a partial window or
history. Hunters describe this as bounded local work, or as part of the larger rewrites.

# Always on

## PERF-026 - The wake word embedding walks its weights once per output pixel

Reported by always-on: first bet for processor time on both CPUs.

**Bottleneck.** `wake/embedding.rs` in `crates/roest/src` already streams, so the 76-row field does not cost 76 rows
per hop. But for every new row and mel position, `Convolution::push` copies the bias and walks all kernel rows, and
`wake::accumulate` updates a dynamically sized destination for each input scalar. Adjacent positions traverse the
same weights independently. Each layer also grows and zero-fills a padded history, shifts survivors with drain,
writes a full output, activates it and may reduce it at once in a pool.

**Redesign.** Compile the graph at load into a sequence of hop operations over all new rows. Pack convolutions in
panels of 16 outputs, then time tap, mel tap, input channel. Use two reusable work areas with padded edges and rotate
history slots. Tile over up to six positions, keep sums in registers through all taps, and tile across time or
output panels when few positions remain. Seed with bias in the original order, reduce pools in registers, and move
activation after the maximum, which is monotone for finite values. Adapt the idea of `float_tile` and
`Rows::strided` in the Whisper crate, with input bases that jump between taps: a linear layer per tap or a flattened
patch matrix defeats the purpose. AVX multiply and add on the Xeon, FMA where supported, one thread, no Whisper pool.
Extract shared vector primitives afterwards, if this works.

**Payoff.** Runs 12.5 times a second all day, also while Whisper wants the cores. A six-position kernel amortizes a
weight load over six inputs, which is loop traffic and not a sixfold speed claim.

**Risks.** Register spills on the older CPU, more scratch, and startup alignment: the first embedding must stay at
sample 13280 and then every 1280, also after gaps. A one-row shift changes every word.

## PERF-027 - Wake word and speech detection multiply by full Fourier matrices

Reported by always-on, second priority.

**Bottleneck.** `wake/mel.rs` prunes unused frequencies but multiplies every sample by both components of each active
one: 102,400 x A multiply-adds a second for A frequencies, at most 26.32 million. `vad/network.rs` does 264,192 per
frame for the basis alone, nearly 39% of Silero's nominal work, while recording.

**Redesign.** Fixed 512- and 256-point real transforms, packing even and odd samples as in Whisper's `mel/fft.rs`,
folding conjugate pairs directly into power for wake and magnitude for Silero. Vectorizing across the eight or four
windows is attractive. Share the transform code, never the spectrograms: the three signals differ in scaling, window,
step, reflection and normalization, and Silero's last window reflects even when more audio exists.

**Risks.** The graph recognition excludes the relevant weights in `wake/file.rs::fixed` and `vad/file.rs::blank`, so a
shape match does not prove a Fourier basis. Verify the coefficients at load or recognize known payloads, and keep a
packed direct projection for others and for very sparse banks. A tiny residual in a nearly empty frequency can move
far in dB.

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

## PERF-029 - The wake decision waits for samples it does not use

Reported by always-on. Saves milliseconds.

The last wake window ends at sample 1632, `FrontEnd` waits for 1760, and the listener for a complete 512-sample
frame, so decisions come 10 or 26 ms after the last sample used. Drive the front end by absolute window starts,
compute when the last needed sample is present, and map the result to its original decision frame. Both earlier ends
fall in the same frame, so with ideal 32 ms packets this alone saves no wall time. It helps with partial or
differently phased delivery. An early announcement needs handling of a gap, cancel or invalid sample in the rest of
the frame. Keeping those milliseconds as lead-in for speech is a separate, riskier change, only if clipped onsets are
shown.

## PERF-030 - Silero runs as a generic sequence of padded vectors

Reported by always-on. Matters only while recording and for whole files, never idle.

679,552 multiply-adds a frame, about 21.24 million a second. Each stage allocates a fresh vector. Skipping time
padding alone removes 61,696, and in the last convolution only the center tap matters. Use two fixed scratch areas,
unpadded lengths 4, 4, 2, 1, 1, output-panel products over valid taps, and bias and ReLU fused at store. Pack the LSTM
matrices by gate block, compute several outputs at once and write a separate next state. Keep validation of the
source tensors, context, cell and reset rules, and check state over long streams. Do not use it as a gate for the
wake word: a quiet word can fail a speech threshold, and gating a recurrent detector changes later scores.

## PERF-031 - Every configured word is scored in every state

Reported by always-on. Conditional: no gain with a wake word only.

All roles run dense classifiers whether idle or recording, and `Detector::push` stores and shifts a copy of the
embeddings per word. Keep one mirrored ring for all words. Idle, score the wake word, and on the wake hop also the
newest full submit and cancel windows to set their levels. While recording, score only the ending words, and seed the
wake word on return. A held high must not fire. Skipping an inactive classifier can hide a failure that would have
cleared its window, so score lazily only where finite results are assured, and eagerly for callers wanting every
score. Packing the dense layers with the embedding kernel is the simpler local win.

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

- *Encoder:* PERF-001 with the feed-forward pair first, then PERF-003 and PERF-004, and PERF-002 on the Xeon. The
  preview encoder of PERF-005 is separate research.
- *Decoder step:* PERF-004 for long windows, then the dense products of PERF-008 and PERF-009, PERF-010, PERF-012
  together with prefill, then PERF-011.
- *Search:* PERF-013, PERF-014, PERF-015, in that order.
- *Live:* PERF-018, PERF-017, PERF-019, PERF-020, PERF-021.
- *Threads:* PERF-008 and PERF-001 with PERF-003, on the runtime of PERF-024.
- *Always-on:* PERF-026, PERF-027, PERF-028, PERF-018 with PERF-029, then PERF-030 and PERF-031.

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
