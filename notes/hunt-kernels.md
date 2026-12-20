# Hunt: kernels and the thread pool

Scope: `crates/rost-whisper/src/kernels/*` and `pool.rs`. I read every line of those files, plus the
call sites in `encoder.rs`, `encoder/activations.rs`, `decoder.rs` and `engine.rs` to get the call
shapes. Below, d means the model state (768 / 1024 / 1280 for small / medium / large), P means audio
positions (up to 1500, about 50 per second of audio), and the beam is 5 rows.

The Xeon numbers I reason with: 6 cores, a 256 KB L2 per core, a 12 MB shared L3, and on the order of
25 to 35 GB/s of DRAM over all cores. Two vector ports for floats, mul on p0 and add on p1, so 8 f32
MACs per cycle with no FMA. Integer work is 128-bit, and `pmaddubsw` issues on p1 and p5.

## The verdict in one paragraph

The kernels are careful at the register level. What costs throughput is the **loop structure around
them**. The encoder runs *activation-stationary*: a block of 12 to 48 rows streams the *whole* weight
matrix, unpacks it again and runs it through again, and the fused feed-forward and attention-plus-
projection calls lock that order in. Per layer that means about 30 to 125 passes over each weight
matrix and about 60 passes over the whole audio K/V, where one pass would do. On the Xeon that is
L3 traffic for small and medium and DRAM traffic for large. The decoder is close to the memory
roof, but it pays for three things it need not: f32 cross-attention K/V (as much as the weights at
30 s), about 10 pool hand-offs per layer, and an unpack round trip through L1 scratch on every step.
The right move for the encoder is a **rewrite to weight-stationary GEMMs that exchange int8
activations**, with fused producer epilogues and head-major flash attention. For the decoder it is
a **persistent per-step parallel region** with static partitions and spin barriers, a cheaper K/V
format, and split-K cross-attention. Everything below fits the contract: each output value is
computed by one fixed sequence of operations, whatever the split.

---

## 1. HIGH CONVICTION, full rewrite: weight-stationary encoder GEMM with int8 activations

### The bottleneck
`Compute::linear` and `feed_forward` go through `for_blocks`. It cuts the *input rows* into blocks of
`LINEAR_BLOCK = 48`, or `PRODUCT_BLOCK = 12` for the feed-forward, and each block calls
`products::linear`. That call walks *every* weight panel, and in `integers` it unpacks every
`Packed` group into a thread-local `Group` scratch (`vector::unpack`) before the integer tile reads
it. So:

- **Weight traffic** is `rows / block` passes over the matrix. Take the feed-forward of large: 2 x
  5120 x 1280 q5_0 weights at 0.75 B each is 9.8 MB. 1500 / 12 = 125 passes is 1.2 GB per layer, or
  about 39 GB per 30 s window over 32 layers. That does not fit in the 12 MB L3 next to everything
  else, so it is DRAM: on the order of a second or more per window on the Xeon, just to move weights.
  Medium (6.3 MB per layer) lives at the edge of L3 with six threads contending. Small mostly fits,
  but it still pays L3 bandwidth plus the unpack.
- **Unpack ALU work** is repeated as often. It costs about 0.25 vector ops per weight plus 288 B of
  scratch stores and loads per group. Spread over 12 rows that is roughly 10 to 15 % on top of the
  `maddubs` work (2 ops per 16 MACs per row).
- `project` (QKV, and the cross K/V per window) is worse than plain `linear`. When `spread` is true
  it sets `most = 0`, so every batch is a *single 16-row cache chunk*, about 94 passes over the QKV
  weights per layer. This is a cheap local fix in its own right (merge parts up to 48 rows when
  spreading). It disappears in the rewrite.
- `PRODUCT_BLOCK = 12` exists only so that the f32 hidden activations of one block stay in L2. The
  fusion saves a 1500 x 4d f32 write and read (18 to 30 MB). To get it, it re-streams the weights
  more than a hundred times. That is the wrong trade by more than an order of magnitude.

### The redesign
1. **Activations travel as int8 `InputBlock`s** between anything that feeds a q5_0 product, not as
   f32. The quantizer is already defined to give the same bits in every kernel. If the producer
   quantizes in its epilogue, the consumer gets *exactly* what it gets today, and the separate
   `quantize` pass plus the f32 round trip go away. The producers:
   - layer norm with a "normalize then quantize" epilogue (QKV input, cross Q input, FF input);
   - the expand product with a `GeluQuantize` epilogue. Weight-row tiles must then be multiples of
     32 output columns (4 panels of 8), so that a quantization block lies inside one tile;
   - attention output, quantized per head. A head width of 64 is two blocks, so each head's output is
     quantized independently, which fits the head-major attention in section 2.
   Residual adds (`Epilogue::Add`) stay f32 on the residual stream.
   The hidden of large in int8 is 1500 x 5120 B, about 8 MB, a quarter of the f32 size, and is
   written once and read once.
2. **Weight-stationary loop order.** A task owns a block of weight rows, for example 64 to 128 rows
   (8 to 16 groups) with K split into L1-sized slices (around 256 columns). It unpacks that block
   *once* and then streams *all* P input rows through it. The int8 activations of one matrix are at
   most 1500 x 1280 B, 2 MB, which sits in L3 and is shared by all six cores. Weight traffic becomes
   one pass per layer, and unpack cost becomes noise.
3. Determinism is unchanged. Each output is still the sum over K blocks in a fixed order, inside one
   micro-kernel invocation sequence, whatever the task split.

### Why it pays
It removes about 30 to 125 redundant weight passes and as many unpacks per matrix per layer. It
removes one f32 materialization per producer, and one quantize pass per product. For large on the
Xeon, the encoder goes from DRAM-bound weight streaming to a compute-bound integer kernel. I expect
the largest single win in the crate for medium and large. It is also real for small, because the
L3 traffic and the unpack share go away.

### Risks
- The fusion tests (`feed_forward_is_its_steps_one_by_one` and the projection one) change shape,
  but they still hold bit-for-bit, because the quantized values are the same.
- Tiles must respect 32-column quantization blocks.
- The micro-kernel now reads the unpacked weights from L1/L2 for every input pair. Keep a K slice of
  64 rows x 256 columns (about 18 KB unpacked) in L1.

### What the encoder scope must give me
Call shapes of "the whole window, one matrix at a time" (not row blocks threaded through several
ops), and agreement that `feed_forward` / `add_attention` become sequences of whole-window calls
connected by int8 buffers. Afterwards, if this works, `for_blocks` and its fused entry points can go.

---

## 2. HIGH CONVICTION, rewrite: head-major flash attention for the encoder

### The bottleneck
`add_attention` runs `for_blocks` over 24-query blocks. Each block walks *all heads* (`for_each_tile`
nested, so in place), and for every head it reads that head's whole K and V. Per layer that is
P / 24, about 63 passes over the full audio K/V: 1500 x d x 2 x 4 B, which is 12 MB for medium,
about 770 MB of traffic per layer and about 18 GB per 30 s window for medium. Six threads on
six different blocks each touch all heads at once, so the working set is the whole 12 MB K/V and it
falls out of L3. The scores also go through a full `count x seen` f32 scratch (24 x 1500 x 4 =
144 KB, L2-only), with a separate softmax pass and a separate weighted-sum pass.

The fusion with the out projection (`add_attention` = attend + `product` per block) is what forces
block-major order, because the projection needs all heads of a row.

### The redesign
- Tasks are (head, query-block), ordered **head-major**, so concurrently running threads share one
  or two heads' K/V: 768 KB f32 per head, which stays in L3 and partly in L2.
- Flash-style tiles. A query tile of 24 to 48 rows times a K/V tile of 64 to 256 positions, with
  online max and sum. Scores never leave L1, and softmax is fused into the value accumulation.
  Every query sees the same tile boundaries (they are a function of position only), so the result
  is thread-independent.
- The output is written per head, directly as quantized blocks for the out projection (section 1),
  which then runs as its own weight-stationary GEMM.
- The keys could be produced already transposed by the QKV GEMM epilogue. `Part::write` is
  currently a scalar strided scatter of `P x 2d` values per layer, with `step_by(16)`.

### Why it pays
K/V traffic drops by about 60x. The 144 KB score scratch and its two extra passes disappear. The
f32 FMA work is unchanged, so this turns attention from memory-bound into compute-bound on the
Xeon.

### Risks
Online softmax changes the rounding against today's (which is allowed). It needs a scalar reference
that does the same thing, or a tolerance test against today's scalar kernel. The latter is how the
vector kernels are tested now, so that is fine.

---

## 3. HIGH CONVICTION: decoder cross-attention K/V format and split-K

### The bottleneck
`engine.rs` defaults `audio_cache` to `Format::F32`. Every decoder step reads
`layers x P x 2d x 4 B` of cross K/V. For medium at 10 s that is 98 MB, at 30 s 295 MB. The decoder
weights per step are about 290 MB (24 layers x 14 d^2 x 0.75 B, plus the 40 MB logits matrix). So
the cross K/V adds 33 % to 100 % to a step that is memory-bound. The beams already share one pass,
which is good.

Parallelism is by head only: `for_each_tile(out, state, (rows, width))`. 16 heads on 6 threads
take 3 rounds with the last one 4/6 full, 89 % efficiency. Large has 20 heads, 83 %.

### The redesign
- **Split-K (flash-decoding).** Cut the positions into chunks whose size is a function of P only.
  Each (head, chunk) task makes a partial (max, sum, weighted V), and they are merged in fixed
  order. That makes enough tasks for any thread count, and the result is thread-independent.
- **The format.** `Bf16` exists and is tested bit-equivalent to f32 holding rounded values. It
  halves the stream. Going further, int8 K and V with a per-(position, head) f32 scale, read
  through the `maddubs` path for q.K (q quantized per head, 2 blocks) and widened to f32 for the
  weighted V sum, is a quarter of today's stream. Whether bf16 or int8 meets "accuracy at least as
  good" is a benchmark question. Run it as the full change and keep it or revert it. The kernel work
  is small: a third `Lines` variant.

### Why it pays
At 30 s on medium, a 2x to 4x smaller cross K/V stream is about 25 to 40 % of a decoder step. Split-K
recovers about 10 % of attention wall time on top of that.

---

## 4. HIGH CONVICTION, rewrite of `pool.rs` usage: one parallel region per decoder step

### The bottleneck
Each decoder layer makes about 10 `Pool::run` calls: QKV product, attention, out projection, the
cross layer norm, cross Q, cross attention, cross out, the FF layer norm, expand, contract. Every one
takes the `turn` mutex, does a SeqCst open, a CAS join per worker on one shared word and a
`fetch_add` per index on one shared `next` line, and ends with `close()` spinning, with a condvar
fallback. All six cores ping-pong the same two cache lines. I estimate 2 to 5 us per run, so 1 to
2 ms per step for medium (240 runs) and proportionally more for small, whose steps are shorter. That
is 5 to 15 % of decode, and more for `rost-live`'s many short decodes.

Some of these runs are pure overhead. `Compute::layer_norm` uses `for_each_chunk(4 * state)`, so
5 beam rows give **2 tasks and a full pool wake-up** to normalize 5 x 1024 floats. That happens three
times per layer (cross-attention norm, the FF norm inside `feed_forward`'s serial `for_blocks` path,
`finish_some`). Quick fix: run layer norm inline below a few dozen rows.

### The redesign
`Compute` gets a "region" entry: all threads enter once per decoder step, or once per layer, and run
the whole sequence with **static partitions** by thread id. Weight-row ranges per matrix,
(head, chunk) ranges for attention. Phases are separated by a sense-reversing spin barrier, about
0.3 to 1 us with no mutex and no shared index counter. Layer norm plus quantize of the 5 rows is done
*redundantly by every thread* (it is a few thousand flops), which deletes those barriers. That makes
about 6 to 7 barriers per layer instead of about 10 heavyweight runs.

Thread independence holds as long as each value is computed by the same kernel sequence, which the
vector kernels already guarantee whatever the split. Static ranges must be multiples of 32 rows
where the output is quantized.

Keep the dynamic `run` for the encoder, where tasks are big. Also keep the spin-then-sleep logic,
but between regions, not between ops.

### Risks
Static partitioning is exposed to a slow core (an OS preemption) for the length of a phase. The
phases are short and the cores are dedicated, so it is acceptable. A cheap mitigation is
over-partitioning into 2 to 3 ranges per thread with work stealing inside the phase.

### What the decoder scope must give me
A per-step description of the layer sequence (or a callback that runs inside the region), instead
of separate `Compute` calls.

---

## 5. MEDIUM-HIGH: the q5_0 decoder kernel on AVX (Xeon)

Per step the decoder streams about 0.75 B per weight. At roughly 1.5 to 2 B per cycle per core, a
core must sustain about 10 MACs per cycle on 5 rows to keep up. On Sandy Bridge the integer path is
close to that, so here **ALU overhead per weight byte matters, not just bandwidth**:

- **Unpack round trip.** `integers` unpacks 32 `Packed` groups into L1 scratch, then
  `integer_products` reloads them for each input tile. AVX has `INTEGER_INPUTS = 2`, so 5 rows make
  3 tile passes: 2, 2, 1, and the last pass is half efficiency. For decoder-sized inputs (5 rows or
  fewer), unpack **in registers inside the tile loop**, one quad at a time, and run all 5 inputs
  against it. To fit 16 xmm registers, drop the separate `wide` accumulators: widen each half and
  accumulate i32 directly, or convert and FMA per half. Keep the scratch path only for many-row calls,
  where section 1 amortizes it anyway.
- **The offset subtraction** (`sub_32(wide, offset)`, 2 ops per input-block on AVX, plus `join`) can
  be hoisted. `sum_b sw*sx*(dot - 16 sum x) = sum_b sw*sx*dot - 16 * sum_b sw[row,b] * (sx*sum x)[b]`.
  The second term is a tiny f32 product of the per-block weight scales with a per-input vector,
  done once per row of weights. It changes rounding, which is allowed.
- **Scales as f16 in `Packed`.** They are f32 now: 192 B per group against 176 B in the file, 9 %
  more stream. An f16 to f32 conversion of 8 scales via integer shifts plus a multiply by 2^112
  (normals; zero and subnormals handled by the multiply, and q5_0 scales are never inf or NaN in
  practice, but say so) is a handful of ops per 256 weights and needs no F16C. That is 8 % less
  decoder weight traffic, and the result is exactly the same.
- The logits matrix (51865 x d) is about 14 % of the per-step weight bytes. It gets the same
  treatment and benefits most from the f16 scales.

---

## 6. MEDIUM, local changes

- **`project` with spread** batches one 16-row chunk at a time (see section 1). Merge to 48 rows.
  This is trivial and should be done even before the rewrite.
- **Causal prefill.** `attend` groups queries by an equal `seen`. Causal queries all differ, so a
  prompt prefill of a few hundred tokens (`rost-live` with previous-text prompts) goes through one
  query at a time with `T = 1` tiles. Group them in blocks with a masked last tile.
- **`quantize_body`** sums the 32 bytes with a scalar loop and reduces the max through a stack
  store. `psadbw` or `pmaddubsw` with ones, and a shuffle reduction, are cheaper. This matters only
  in the decoder and in today's re-quantization per block.
- **Allocations per call.** `attend` builds a `Vec` of groups, `Run::slice` allocates per block, and
  `project` builds two `Vec`s. The pool path also boxes nothing, but these allocations run on every
  decoder op. They are small, but about 10 per layer per step.
- **The AVX f32 tile** (`FLOAT_INPUTS = 6`, 12 accumulators) is fine. Without FMA it is bound by
  p0/p1 at 8 MAC per cycle. The bf16 `load_half` on AVX costs extra inserts. It is used only in
  attention, so it is not worth special handling once section 2 lands.

## 7. Things I noticed

- `Engine` defaults the decoder cross cache to `Format::F32`, though `Bf16` is implemented and tested
  as exact on rounded values. If bf16 passes the accuracy bar, that is a free 2x on the largest
  per-step stream after the weights.
- `for_blocks` picks block sizes from the thread count. That is correct only because every kernel's
  value is independent of the row blocking. The invariant is stated in `vector.rs`. Keep it explicit
  in any rewrite, because the int8 epilogue tiles of section 1 introduce a new one: quantization
  blocks must never straddle tiles.
- `scalar::attention` allocates a score `Vec` per head per row. It is only the reference, so it does
  not matter.
- `Packed` is 192 B, exactly 3 cache lines, aligned to 64. `Group` is 288 B, aligned to 32, so every
  other group straddles a line in the scratch. That is a minor cost which section 5 removes.

## Priority order for the Xeon

1. Weight-stationary encoder GEMM with int8 activation exchange (section 1). The largest win, above
   all for medium and large.
2. Head-major flash encoder attention (section 2).
3. Cross K/V format and split-K (section 3), together with the per-step parallel region (section 4)
   for the decoder.
4. The AVX decoder kernel: in-register unpack, f16 scales, hoisted offset (section 5).
5. The local fixes in section 6. The `project` batch merge and inline small layer norms take
   minutes, so do them first.
