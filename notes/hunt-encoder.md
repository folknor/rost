# Hunt: the front end and the encoder

Scope: `mel.rs`, `encoder.rs`, `encoder/activations.rs`, `encoder/reference.rs`, and how they
drive `kernels/` (`mod.rs`, `products.rs`, `vector.rs`, `matrix.rs`, `key_values.rs`, `buffer.rs`,
`simd.rs`, `scalar.rs`) and `pool.rs`. I also read `engine.rs`, `engine/recovery.rs`, `decoder.rs`,
`loader.rs`, `model.rs`, `options.rs`, `rost-live` and `src/stt.rs` to see how often the encoder runs
and what consumes its output.

## Where the time goes

Everything below rests on this arithmetic, so here it is. For P encoder positions, state d and
hidden 4d, one layer does dense products of `2 * P * d * (3d + d + 8d) = 24 * P * d^2` flops and
attention of about `4 * P^2 * d` flops.

| model, P | products per layer | attention per layer | attention share |
|---|---|---|---|
| small (d 768), P 350 (5 s + margin 100) | 5.0 GFLOP | 0.38 GFLOP | 7 % |
| small, P 1500 (Full) | 21.2 GFLOP | 6.9 GFLOP | 25 % |
| medium (d 1024), P 350 | 8.8 GFLOP | 0.5 GFLOP | 5 % |

A 5 s dictation on small is about 64 GFLOP over 12 layers. Medium is about 220 GFLOP over 24 layers,
large well over 400. The Xeon's peak is roughly 6 cores x 3.3 GHz x 16 flops (one 256-bit mul plus
one 256-bit add per cycle, no FMA), about 300 GFLOPS. So a short dictation costs between a few
tenths of a second and a few seconds of encoder, and for short clips it is **dense products with
M = P rows, 90 % or more of the work**. The spectrogram is under 1 to 2 %: roughly 3 to 5 us of
scalar f64 per frame (a 200-point complex FFT, 400 filter weights, 80 `log10`), spread over the pool.
The convolutions are about 3 % (conv2 is a quarter of one layer).

The decoder's cross-attention key/value projection, done once per window in
`Decoder::next_window`, is another `2 * P * d * 2d` per decoder layer: on small 28 MFLOP per
position, 10 GFLOP at P 350, i.e. about 15 % on top of the encoder. It is encoder-shaped work (M = P)
done with decoder-shaped calls, so I count it in this scope's interest.

Conclusion: in this scope nearly all the payoff is in how the encoder's large-M products are blocked
and fed. Attention matters only for long windows. The spectrogram is not worth touching.

## 1. High conviction, full rewrite: run the encoder as weight-stationary GEMMs over all positions

### The bottleneck

The encoder calls the same `Compute` entry points the decoder does, and those are built around
*row blocks of activations*: `for_blocks` cuts the P rows into blocks of `PRODUCT_BLOCK = 12`
(feed-forward), `ATTENTION_BLOCK = 24` (attention plus out projection), `LINEAR_BLOCK = 48`
(convolutions), and `project` cuts the query/key/value product into one batch per 16-position cache
chunk when it spreads (`spread` is true for P 350 on 6 threads, so `most = 0` and every 16-row part is
its own batch). Inside each block, `products::linear` walks the *whole* weight matrix panel by panel.

So for every layer each weight matrix is re-read P/12 (feed-forward), P/16 (QKV) or P/24 (out) times,
and every reading does the full per-weight preparation again:

- **q5_0 weights (the default, `WeightFormat::AsStored`)**: `integers` calls `vector::unpack` on every
  `Packed` group for every block of 12 to 24 input rows. Unpacking is on the order of the cost of the
  products for one or two inputs, so with 12 inputs it is a fixed several-percent tax that buys
  nothing: the encoder could keep its weights unpacked. Worse, on AVX `INTEGER_INPUTS = 2`, so each
  32-byte weight quad is loaded, then reused across only two inputs, with a `_mm_set1_epi32`
  broadcast per input per quad competing for the shuffle port with the multiply-adds. The
  integer kernel's register tile is the decoder's (few rows), not a GEMM's.
- **f32 weights (`WeightFormat::F32`)**: the float microkernel is good (6 inputs x 16 weight rows,
  aligned line loads, 12 accumulators). But the feed-forward pair is 2 x 768 x 3072 x 4 B = 18.9 MB per
  layer on small, more than the E5-1650's 12 MB L3. With 12-row blocks, the six threads stream it
  from DRAM about P/12 = 30 times per layer at different offsets, so they share nothing in L3. That is
  ~6 flops per DRAM byte, right at the Xeon's memory roofline. **The F32 option is currently
  handicapped by the blocking, not by its arithmetic.**

The fused feed-forward (`Compute::feed_forward`: norm, expand, GELU, contract per 12-row block, the
3072-wide hidden held in a thread-local buffer) exists to keep the hidden in L2. That is the right
trade for the decoder (5 to 30 rows, weights must be read anyway). For the encoder it is the wrong
trade: it saves materializing a hidden of P x 3072 (4 MB f32 at P 350, 1 MB as int8) by re-reading
5 to 19 MB of weights 30 times.

### The redesign

Give the encoder its own layer executor, built on a real GEMM entry in `kernels` (the kernels scope
builds the inner loop; this scope decides the shape of the calls):

1. **One product = one GEMM over all P rows.** Threads take 2-D tiles (a block of weight rows x a
   block of positions), sized so a weight panel stays in L2 (256 KB on Sandy Bridge) while all
   positions stream through it. The K loop stays in a fixed order inside each output, so the result
   is still independent of the thread count. That is the contract, and the existing "a value is
   always computed by the same operations in the same order" rule of `vector.rs` already guarantees
   it if only M and N are tiled.
2. **Activations prepared once per product, shared by all threads.** The layer-norm output, the
   attention output and the GELU output are each written once, directly in the kernel's input
   format: quantized `InputBlock`s for q5_0, or a packed float panel for f32. Today the layer-norm
   runs once per row (good), but the q5_0 quantization of the attention output and of the hidden
   happens inside each block's `product` call. And `normalized` in `project` calls
   `Compute::layer_norm` per single row, which is a pool call per row that only works because nested
   loops run in place.
3. **Fused epilogues that write the next stage's format.** Expand: bias, then GELU, then quantize to
   the contract's input blocks. A 32-wide quantization block spans four 8-row groups, so the tile
   must cover whole multiples of 32 hidden columns, which a weight-stationary tile easily does. QKV:
   bias, then queries into the attention's query panel and keys/values straight into the attention
   layout, as `Part::write` does now but per tile. Out and contract: bias, then add into the residual
   stream (as `Epilogue::Add` already does).
4. **Encoder weights in the encoder's layout at load.** For q5_0, keep encoder matrices as unpacked
   `Group`s (1.125 B per weight, versus 0.75 for `Packed`): the encoder is compute-bound and never
   wants to unpack, while the decoder, which is memory-bound, keeps `Packed`. That costs ~30 MB more on
   small and ~100 MB on medium, once. This is a loader change whose output layout this scope asks for.
5. **Per-ISA default encoder format.** With the blocking fixed, f32 on the Xeon pays DRAM once per
   layer (~340 MB per encode on small, ~10 ms) and runs the clean 6x16 float tile at its port bound of
   8 MAC per cycle per core. The q5_0 path on SSE (128-bit `pmaddubsw`, `pmaddwd` widening, per-block
   scale FMAs) may well end up no faster in practice. My hypothesis: **on the Xeon the encoder should
   run on f32 weights**, which also lifts accuracy (no 8-bit activations). On the 5900X (256-bit
   integer, two FMA ports) q5_0 probably stays ahead. `EngineOptions::encoder_weights` already exists.
   The experiment is to benchmark both after the rewrite and make the default follow `Isa`.

### Why it pays

It removes the 30-fold weight re-streaming, the repeated unpacking and the repeated quantization,
and it lets the kernel scope use a GEMM register tile. With both operands pre-packed, a q5_0 tile can
hold several input blocks and weights in registers without a broadcast per quad. For the encoder's
products (90 %+ of a short dictation) I expect 1.5x to 2.5x on the Xeon. That covers the gap from
today's effective rate to the port bound, mostly on the integer path, plus the DRAM roofline on the
float path. This is a hypothesis from the arithmetic, not a measurement.

### Risks

- The intermediates become whole-window: the hidden at P 1500 is 4.6 MB as int8 plus scales, or 18 MB
  as f32 if the f32 path keeps an f32 hidden. That is acceptable, but the f32 hidden then lives in L3
  or DRAM. Tile the feed-forward as expand-tile then contract-tile over position blocks of ~64 to 128
  (not 12), which keeps the hidden for those positions in L2 *and* reuses weights 64 to 128 times.
  That is the middle ground I would actually build.
- Two executors (encoder GEMM, decoder small-M) instead of one shared path. That is the point:
  sharing is what put the encoder on decoder blocking. `Activations` then stops being shared by
  encoder and decoder. That is fine.
- The `Rows` stride trick for the convolutions must survive. Conv2 reads overlapping windows with
  stride `2 * width`. A packed-input GEMM must either pack those windows (2.25 MB at P 350, cheap) or
  accept strided reads.
- The q5_0 test tolerance is 10 % (`Format::WITH_TOLERANCE`). A rewritten integer GEMM could hide
  real errors under that. Test the new path bit for bit against the existing vector and scalar
  products instead: the integer sums are exact, so only the scale and block-sum rounding may differ,
  and those follow a fixed order.

## 2. High conviction, cross-scope: the encoder should emit the cross-attention caches, not `output`

### The bottleneck

`encode` ends with a layer norm into `EncoderState.output` (P x d f32). Then `Decoder::next_window`
reads it once per decoder layer and calls `project(None, key_value, ...)` 12 (small) to 32 (large)
times. Each call quantizes the same P x d audio again for q5_0, and with `spread` it does so in
16-row batches, each of which streams the layer's 2d x d weights. It is M = P work, about 15 % of the
encoder's flops, run in the decoder's small-M shape, through a materialized seam that exists only
because the two stages are separate types.

### The redesign

Stack the cross key/value matrices of all decoder layers into one `[layers * 2d][d]` matrix at load
(18432 x 768 on small). After the encoder's last layer, run the final norm into the GEMM's input
format once, then one weight-stationary GEMM whose epilogue scatters each tile into the right
layer's `KeyValues` (f32 or bf16) chunks. `EncoderState.output` disappears as a public product. The
encoder's result *is* the per-layer audio caches. Retries and live re-runs then cost one fused pass
instead of an encoder pass plus `layers` small passes.

### What the decoder side should want, and must change

The decoder owns `cross: Vec<KeyValues>` and the `audio_cache` format. It should instead receive
them, or lend them to the encoder for writing. `Decoder::next_window(audio)` becomes "take these
caches". The `with_audio_cache` constructor's projection loop moves to the encoder. Temperature
fallbacks already reuse the caches, so nothing there changes. Gain: maybe a third to a half of that
15 %, i.e. 5 to 7 % end to end on a short dictation. Risk: low. The test
`the_next_window_leaves_nothing_of_the_last` and the reference comparison carry over directly.

## 3. Medium value: attention for long windows (flash-style, no score materialization)

At Full context (P 1500) attention is 25 % of a layer. Full context is not rare: `src/stt.rs`
re-transcribes with `AudioContext::Full` whenever text is impossibly long, clips over 28 s get full
windows, and `rost-bench` uses fixed contexts. Today, per 24-query block and per head,
`vector::attention` writes scores for all P keys (24 x 1500 floats), runs a three-pass softmax over
them, then sums values. The key/value layout (16 positions side by side, keys transposed) is already
right for streaming. Rewrite it as an online-softmax pass over key chunks of 64 to 256 positions,
with a running max and sum per query, more queries per block (48 to 96: the query panel is tiny at
width 64), and value sums accumulated in registers. That removes one pass of the exponential
and the score round trip through L1/L2. Expect 1.3x to 1.6x on the attention part, i.e. about 8 %
at Full and 2 % for short dictations. Bit-exactness: the online rescaling changes the rounding versus
today, but it stays deterministic and thread-independent if the chunk order is fixed. Kernels scope
owns the loop. This scope only needs `Seen::First` plus a block size it chooses.

## 4. Medium value, local: things the rewrite subsumes, worth doing if (1) waits

- **Raise `PRODUCT_BLOCK` for the encoder only.** Make the block a parameter of `feed_forward`, not a
  constant tuned for the decoder. At 48 to 96 rows, the q5_0 unpacking and the f32 DRAM re-streaming
  drop 4 to 8 times. The 96 x 3072 f32 hidden (1.2 MB) leaves L2, but with q5_0 the contract only
  reads it once, quantized. This one-constant experiment shows how much of (1) is blocking and how
  much is kernel.
- **`project`'s spread rule has a cliff.** `parts.len() >= 2 * threads` flips the QKV product
  between "every 16-row cache chunk is a batch, threads take batches" and "32-row batches in
  sequence, threads take weight rows". On 6 threads the flip is at P = 192, on 12 at P = 384. On the
  5900X it lands right in the dictation range. The 16-row batch regime is the worst blocking in the
  encoder. In (1) it disappears. Without (1), batch several chunks per task.
- **Encoder weights pre-unpacked** (point 4 of (1)) is independent of everything else and removes
  `vector::unpack` from the encoder entirely.

## 5. Low value: the spectrogram

Under 2 % of a short dictation's time, even with every live job recomputing it from scratch. It is
scalar f64 (a Stockham FFT on `Complex` arrays of f64, `f64::log10` per bin) and could be 3 to 5 times
faster in f32 vectors, but that buys about 1 % and spends accuracy margin. One exact saving exists for
`rost-live`: every job of a growing piece starts at the same sample, and the unscaled
log spectrum of a frame depends only on its 400 samples. Only the final clamp and scale
(`max - RANGE`, `(x + 4) / 4`) depend on the whole clip. So a cache of unscaled frames carried
between jobs would make each job's spectrogram cost only its new frames plus one scaling pass. It
needs an API that holds state across calls (whole-pass or live scope), and it saves about 1 %. Not
worth it on its own. If an incremental live API ever exists for other reasons, put this in it.

The same goes for the convolutions: with an unchanged spectrogram prefix, conv outputs for all but
the last two positions are bit-identical between live jobs. But that is 3 % of the work, and the
first attention layer mixes every position, so nothing after the convolutions can be reused exactly.
**The encoder is bidirectional. A growing piece must be re-encoded in full**, and live
re-transcription multiplies whatever the encoder costs. That is why (1) is the lever for live too.

## 6. For sibling scopes

- **Kernels**: the encoder wants a GEMM entry for M in the hundreds to thousands, with both operands
  pre-packed (weights unpacked at load, activations quantized or packed once per product), 2-D thread
  tiling over (weight rows x positions), a fixed K order, and fused epilogues: GELU plus quantize,
  residual add, and a scatter into `KeyValues` chunks. On AVX the integer tile should hold more than
  two inputs, without a broadcast from memory per 4-byte quad per input. Also the online-softmax
  attention of (3).
- **Decoder and search**: accept per-layer audio caches from the encoder instead of projecting
  `EncoderState.output` yourselves (2). Stacking the cross key/value weights of all layers into one
  matrix is a loader change.
- **Whole pass**: the encoder's cost is linear in P for short clips, so the context margin is a
  direct multiplier. `CONTEXT_MARGIN = 100` positions in `src/stt.rs` is 2 s of silence: a 3 s
  dictation encodes 250 positions instead of 150, so 40 % of its encoder is margin. Any change must
  be measured for accuracy. In the same spirit: the impossibly-long re-transcription in `stt.rs`
  encodes at P 1500, about 5 times a Fit encode plus a quarter of attention on top. The recovery
  retry's two pieces could be one batched GEMM (rows of both, attention block-diagonal), but that is
  only worth it after (1), since it buys weight reuse, not flops.
- **Loader**: encoder matrices in the encoder kernel's layout (unpacked `Group`s, or f32 panels by
  ISA). Cross key/value weights of all decoder layers stacked into one matrix.

## Smaller findings and smells

- `Compute::normalized` (used by `project`) calls `self.layer_norm` once per row. Each call is a
  `pool.for_each_chunk`. It is correct only because the call is nested in a task and runs in place.
  When `project` is not spread (small P, or many threads), it runs on the caller *outside* any task,
  so each row becomes its own parallel loop of one chunk, which `run` short-circuits (count 1). That
  is harmless but fragile. Normalize the whole batch in one call.
- `encode` allocates a `vec![Tail::replacing(..)]` per layer, and `self_attention` collects two
  `Vec`s. That is negligible, but the encoder has a single tail, and a direct path would read more
  plainly after (1).
- `reference.rs`: `normalize` hard-codes `count = 64.0` instead of `STATE`. Fine today, wrong as soon
  as someone changes `STATE`.
- The q5_0 tolerance of 0.1 in `Format::WITH_TOLERANCE` is too loose to catch a subtly wrong rewrite
  of the integer path. See the risk under (1).
- `mel.rs`: one doc line on `Mel` runs far past the line width (the "three lengths" paragraph).
  That is cosmetic. I found no correctness problem in `log_mel`, `Mel::section` or `copy_window`.
- `EncoderState::keys_values` is reused only while `capacity >= positions`. A short window after a
  long one keeps the big cache, which is correct and intended. The cross caches in the decoder do
  the same.

## Ranking

1. Encoder as weight-stationary GEMMs over all positions, with pre-packed operands, fused epilogues,
   encoder-specific weight layout and a per-ISA default format. **This is a full rewrite of the
   encoder's layer execution and needs a new kernel entry. It is the right move.** Expected 1.5x to
   2.5x on 90 % of the encoder's time on the Xeon.
2. The encoder emits the cross-attention caches through one stacked GEMM (cross-scope with the
   decoder). Expected 5 to 7 % end to end.
3. Online-softmax attention, for long windows. About 8 % at Full context, about 2 % on short clips.
4. Local stopgaps (encoder-only block size, the `project` spread cliff, pre-unpacked weights): a
   cheap probe of how much of (1) is blocking.
5. The spectrogram: leave it.
