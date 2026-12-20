# Performance

From a performance hunt of `crates/rost-whisper` and `crates/rost-live` at a97b676, four scopes: the
front end and encoder, the decoder and search, the kernels and thread pool, and whole passes over a clip
with live text. The hunters' numbers are worked out from the code, not measured. The Xeon in question has
6 cores, AVX without FMA or F16C, a 256 KB L2 per core, a 12 MB L3 and DDR3.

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

## PERF-001 - The encoder streams every weight matrix once per row block: make it weight-stationary GEMMs

Reported by the encoder and the kernels hunters, each calling it the largest win in the crate. Both call it
a full rewrite.

**Bottleneck.** The encoder uses the same `Compute` entry points as the decoder, built around blocks of
activation rows. `for_blocks` cuts the P positions into blocks of `PRODUCT_BLOCK = 12` (feed-forward),
`ATTENTION_BLOCK = 24` (attention plus out projection) and `LINEAR_BLOCK = 48` (convolutions), and
`products::linear` walks the whole weight matrix for every block. So each weight matrix is read P/12 to
P/48 times per layer, 30 to 125 passes. For q5_0, `integers` calls `vector::unpack` on every `Packed` group
into thread-local scratch for every block again, about 10 to 15 % on top of the `maddubs` work at 12 rows,
and on AVX `INTEGER_INPUTS = 2` means each 32-byte weight quad serves two inputs, with a `_mm_set1_epi32`
broadcast per input per quad competing with the multiply-adds. For f32 weights the 6x16 float tile is
good, but the feed-forward pair is 18.9 MB per layer on small, more than the L3, so the threads stream it
from DRAM about 30 times per layer at different offsets: about 6 flops per DRAM byte, on the memory roof.
The encoder hunter: "The F32 option is currently handicapped by the blocking, not by its arithmetic." The
kernels hunter's figure for large: 2 x 5120 x 1280 q5_0 weights at 0.75 B is 9.8 MB, read 125 times is
1.2 GB per layer and about 39 GB per 30 s window, DRAM-bound, on the order of a second or more per window
just to move weights. Medium sits at the edge of L3, small mostly fits but pays L3 bandwidth and the
unpack.

The fused feed-forward (`Compute::feed_forward`: norm, expand, GELU, contract per 12-row block, the hidden
in a thread-local buffer) exists to keep the 3072-wide hidden in L2. Right for the decoder, wrong for the
encoder: it saves a P x 4d materialization (4 MB f32 at P 350, 18 to 30 MB at 1500) by re-reading 5 to
19 MB of weights a hundred times. The encoder hunter's arithmetic: dense products are 90 % or more of a
short dictation's encoder work (5 s on small is about 64 GFLOP; medium about 220; large over 400; the
Xeon's peak about 300 GFLOPS).

**Redesign.**
- One product is one GEMM over all P rows. Threads take 2-D tiles of weight rows x positions, a weight
  panel held in L2 while all positions stream through it (the kernels hunter: a task owns 64 to 128 weight
  rows, K split into L1-sized slices of about 256 columns, unpacked once). Only M and N are tiled, the K
  order inside each output stays fixed, so results stay independent of the thread count, which
  `vector.rs`'s rule already guarantees.
- Activations travel between producers and q5_0 consumers as int8 `InputBlock`s, prepared once per
  product and shared by all threads: layer norm with a normalize-then-quantize epilogue (QKV, cross Q, FF
  inputs), the expand product with a GELU-then-quantize epilogue, attention output quantized per head
  (64 wide is two blocks). The quantizer gives the same bits in every kernel, so the consumer sees
  exactly today's values. Residual adds stay f32. The int8 hidden of large at 1500 positions is about
  8 MB, written once and read once. Today `normalized` in `project` calls `Compute::layer_norm` per single
  row.
- Weight-row tiles must cover multiples of 32 output columns (four 8-row panels) so a quantization block
  never straddles a tile. That becomes a new invariant to keep explicit.
- Encoder weights in the encoder's layout at load: for q5_0, unpacked `Group`s (1.125 B per weight
  against 0.75 for `Packed`), about 30 MB more on small and 100 MB on medium, while the memory-bound
  decoder keeps `Packed`. A loader change whose output layout this asks for.
- The encoder hunter's hypothesis: with the blocking fixed, the encoder should run on f32 weights on the
  Xeon (DRAM once per layer, about 340 MB per encode on small, and the float tile at its port bound of 8
  MAC per cycle per core; the 128-bit integer path with `pmaddwd` widening may be no faster), and q5_0 on
  the 5900X. `EngineOptions::encoder_weights` exists; benchmark both after the rewrite and default by `Isa`.
- The middle ground the encoder hunter would actually build: feed-forward as expand-tile then
  contract-tile over position blocks of 64 to 128, which keeps those positions' hidden in L2 and reuses
  weights 64 to 128 times.
- `feed_forward` and `add_attention` become sequences of whole-window calls joined by int8 buffers.
  Afterwards, if this works, `for_blocks` and the fused entry points can go.

**Payoff.** The encoder hunter expects 1.5x to 2.5x on the encoder's products on the Xeon, from the gap
between today's effective rate and the port bound. The kernels hunter: large goes from DRAM-bound weight
streaming to a compute-bound integer kernel, the largest win for medium and large, and real for small.
Both hypotheses from arithmetic. Live text re-encodes a growing piece in full every update (the encoder is
bidirectional), so this is also the lever for live.

**Risks.** Two executors, encoder GEMM and decoder small-M, instead of one shared path, and `Activations`
stops being shared. The `Rows` stride trick of the convolutions (conv2 reads overlapping windows at stride
`2 * width`) must survive: pack those windows (2.25 MB at P 350) or read strided. The q5_0 test tolerance
of 0.1 in `Format::WITH_TOLERANCE` could hide a subtly wrong rewrite; test the new path bit for bit against
the existing vector and scalar products, since the integer sums are exact. The fusion tests
(`feed_forward_is_its_steps_one_by_one` and the projection one) change shape but should hold bit for bit.
Keep a K slice of 64 rows x 256 columns (about 18 KB unpacked) in L1 for the micro-kernel.

**Local stopgaps both hunters name.** Make the encoder's block size a parameter of `feed_forward` and raise
it to 48 to 96 rows: a one-constant probe of how much of this is blocking. Pre-unpack the encoder's q5_0
weights at load, independent of the rest.

## PERF-002 - Encoder attention re-reads all heads' keys and values per query block: head-major flash attention

Reported by the kernels hunter as a high-conviction rewrite and by the encoder hunter as a medium-value
change. They read the payoff differently.

**Bottleneck.** `add_attention` runs `for_blocks` over 24-query blocks, each walking all heads and reading
each head's whole K and V. Per layer that is P / 24, about 63 passes over the audio K/V (12 MB for medium at
1500 positions: about 770 MB per layer, about 18 GB per 30 s window for medium, by the kernels hunter). Six
threads on six blocks touch all heads at once, so the working set is the whole K/V and it falls out of L3.
Scores go through a `count x seen` f32 scratch (24 x 1500 x 4 = 144 KB, L2 only), then a three-pass softmax,
then the weighted sum. The fusion with the out projection is what forces block-major order, since the
projection needs all heads of a row.

**Redesign.** Tasks are (head, query block), ordered head-major, so concurrent threads share one or two
heads' K/V (768 KB f32 per head). Flash-style tiles: 24 to 48 queries (the encoder hunter: 48 to 96) times
64 to 256 positions, online max and sum, scores never leaving L1, value sums in registers. Tile boundaries
are a function of position only, so the result is thread-independent. Output written per head as quantized
blocks for the out projection, which then runs as its own GEMM (PERF-001). The QKV epilogue could write keys
already transposed: `Part::write` is a scalar strided scatter of `P x 2d` values per layer today.

**Payoff, as each hunter read it.** Kernels: K/V traffic drops about 60x, attention goes from memory-bound to
compute-bound on the Xeon. Encoder: attention is 7 % of a layer at P 350 and 25 % at P 1500, so 1.3x to 1.6x
on attention is about 8 % at full context and 2 % on short dictations. Full context is not rare: `src/stt.rs`
re-transcribes at `AudioContext::Full` when text is impossibly long, clips over 28 s get full windows, and
`rost-bench` uses fixed contexts.

**Risks.** Online softmax changes rounding against today; it stays deterministic with a fixed chunk order.
Needs a scalar reference doing the same, or a tolerance test against today's scalar kernel.

## PERF-003 - The cross-attention keys and values are projected per decoder layer in decoder-sized calls

Reported by the encoder hunter (high conviction, cross-scope), with the decoder and kernels hunters
describing the same seam from their sides.

**Bottleneck.** `encode` ends with a layer norm into `EncoderState.output` (P x d f32). `Decoder::next_window`
then calls `project(None, key_value, ...)` once per decoder layer, 12 to 32 times. Each call quantizes the
same audio again for q5_0, and with `spread` true it makes one batch per 16-position cache chunk, each
streaming the layer's 2d x d weights: about 94 passes over the key-value matrix per layer for medium at full
context (the decoder hunter), about 75 G multiply-adds for medium per window and per live job. It is about
15 % on top of the encoder's flops on small (the encoder hunter: 28 MFLOP per position, 10 GFLOP at P 350),
encoder-shaped work done in decoder-shaped calls through a seam that exists because the stages are separate
types.

`project`'s spread rule also has a cliff: `parts.len() >= 2 * threads` flips the QKV product between "every
16-row chunk is a batch, threads take batches" and "32-row batches in sequence, threads take weight rows".
On 6 threads the flip is at P = 192, on 12 at P = 384, which lands in the dictation range on the 5900X. The
kernels hunter: merge parts up to 48 rows when spreading, a trivial fix to do before any rewrite.

**Redesign.** Stack the cross key and value matrices of all decoder layers into one `[layers * 2d][d]`
matrix at load (18432 x 768 on small). After the encoder's last layer, run the final norm into the GEMM's
input format once, then one weight-stationary GEMM whose epilogue scatters each tile into the right layer's
`KeyValues` chunks, in the decoder's final format (f32, bf16 or int8, the attention chunk layout).
`EncoderState.output` disappears as a product: the encoder's result is the per-layer audio caches. The
decoder receives its `cross` caches instead of projecting them; `Decoder::next_window(audio)` becomes "take
these caches", and the projection loop of `with_audio_cache` moves to the encoder. Fallbacks already reuse
the caches.

**Payoff.** The encoder hunter: a third to a half of that 15 %, about 5 to 7 % end to end on a short
dictation, and retries and live re-runs pay one fused pass. **Risk** low; the test
`the_next_window_leaves_nothing_of_the_last` and the reference comparison carry over.

## PERF-004 - Every transcription allocates and zero-fills its caches on one thread

Reported by the decoder hunter as possibly the largest win on short clips and live. A local change.

**Bottleneck.** `Engine::transcribe` starts with `decoder = None`, so every call builds a `Decoder` whose
`BeamCache` holds `max_beams x layers` `KeyValues` at the full text capacity of 448, plus one cross
`KeyValues` per layer. Self cache: 28 chunks x 16 heads x 2048 floats per layer, 3.67 MB, x 24 layers x 5
slots is about 440 MB for medium, about 920 MB for large. Cross cache at full context: 295 MB for medium,
490 MB for large. `Buffer::zeros` is `vec![Line([0.0; 16]); n]` and `Data::Halves` is
`vec![Half::default(); n]`; `Line` and `Half` are user structs, so the standard library's zero
specialisation does not apply, and both write every byte on one thread after a page fault per 4 KB page.
Everything is freed at the end. A dictation of 30 to 150 tokens gets a self cache zeroed to 448 positions,
and the cross cache is zeroed and then overwritten at once. Estimated 100 to 300 ms before the first token on
a 3 s dictation; `rost-live` pays it on every job, and `src/stt.rs`'s full-context second transcription pays
it again. The same pattern costs encoder and mel buffers wherever `Buffer::zeros` is used for large sizes.

**Redesign.** Decoder memory lives as long as the engine, a pool of spare buffers in `Engine` or decoder
state kept by the caller. Allocate with `alloc_zeroed` or a typed byte cast, so untouched pages cost
nothing; `KeyValues` needs initialised memory only for soundness. Grow the self cache in 16-position chunks
as the text grows. With long-lived buffers, allocate the cross cache at full context once. **Risk** none for
the contract.

## PERF-005 - Every beam reads its own copy of a nearly always shared prefix: a shared-prefix self-attention cache

Reported by the decoder hunter as a rewrite of `beams.rs` and the self-attention grouping.

**Bottleneck.** `BeamCache` gives each beam a contiguous slot and copies differing positions when beams fork.
`attend` groups by `(source pointer, seen)`, so 5 beams are 5 groups of one query, each streaming its whole
`len x 2 x state` slot. Beams at width 5 share all but their last few tokens, and the prompt is shared by
construction, so about 80 % of self-attention bytes are one prefix read five times: about 150 MB a step for
medium at 150 tokens, more than half the weight traffic, growing with text length (self K/V is about 20 MB per
beam at 100 tokens). One query per group also runs `float_tiles` with `T = 1`, each key line feeding one FMA
pair, the worst shape for the Xeon's load ports.

**Redesign.** Positions where all live beams have the same row id (`rows` tracks this exactly) live in one
shared `KeyValues` per layer; each beam owns a short suffix. Attention per layer is one group for the prefix
with all 5 queries (`T = 5`, read once) plus one tiny group per suffix, merged with a running max and sum
(flash-decoding). Split points are fixed by position, so the result stays thread-independent. Forking copies
nothing; when every beam's first suffix rows agree they move into the prefix (or an index advances, with
suffixes as ring buffers and the prefix append-only). Store self K/V as bf16 too (`Format::Bf16` exists).

**Payoff.** About 4 to 5x less self-attention traffic at beam 5 and better arithmetic intensity on the
prefix; estimated a 20 to 35 % step-time cut for medium on long texts, more for large. Width-1 decodes neither
gain nor lose. **Risk.** The new summation order changes bits, not accuracy. The cache invariants (no
half-written step, `reset` after an abandoned step) must be rebuilt; the `beams.rs` tests describe the
behaviour to keep.

## PERF-006 - Width-1 decodes run alone at the worst efficiency: decode a batch of independent streams

Reported by the decoder hunter as the big rewrite that unlocks the next wins, and by the whole-pass hunter as
batched fallbacks (medium value, local).

**Bottleneck.** The decoder assumes one search: every live text has the same length (`BeamCache::len`,
`Seen::Causal { before }` shared, one positional row per step), the same audio (one `cross`), and one owner
(`TokenModel` is `&mut` for the search). So every decode runs alone, and a width-1 decode (every fallback
temperature, `Search::Greedy`, every `recovery::retry` piece) streams about 290 MB of weights and logits
matrix for one row, where 5 rows would cost little more. The fallback ladder (0.2 to 1.0) is sequential, so a
bad window can cost up to 5 extra decodes. The whole-pass hunter's worst case for one window with recovery:
(1 + 5) + 2 x (1 + 5) = 18 decodes and 3 encodes. Recovery's halves each run the full options, fallbacks
included, though a half needing fallback is unlikely to pass `credible` (`avg_logprob >= -0.5` is stricter
than the fallback threshold of -1.0).

**Redesign.** `Decoder::step` takes rows from several streams, each with its own position, self cache (or
PERF-005's tree) and cross K/V reference; weights are read once for all rows, and cross attention runs one
group per distinct audio, as `attend` already groups by source. The search becomes independent `Search`
state machines that submit rows and get logits back, with a driver loop. The kernels already promise a value
is computed the same way whichever other rows are in the call, so a stream's result is bit-identical alone or
batched. Then:
- All remaining fallback temperatures at once as width-1 streams, keeping the first in order that passes and
  stopping later ones when an earlier one passes. Worst case for a bad window goes from 1 + 5 decodes to about
  1 + 1.3. This needs one RNG stream per temperature (for example `Random::new(index)`): today one `Random::new(0)`
  is shared through the ladder, so each temperature's draws depend on how many numbers the earlier ones took.
  Sampled texts change but stay seeded, deterministic and thread-independent.
- Recovery's two pieces batched, `right` started speculatively; their audio differs, which the per-stream
  cross reference handles. The whole-pass hunter also suggests running the halves with fallbacks off or capped.
- `rost-live`: a cut piece's job and the growing piece's job could share passes.

**Payoff.** Large on bad windows and live, nothing lost on the common single beam search. **Risk.** The most
invasive change: `TokenModel`, `Search::run` and `decode_window` change shape; memory grows one self cache per
stream, cheap with PERF-004's growable cache. Speculatively starting draws beside every beam search was judged
wasteful by the whole-pass hunter.

## PERF-007 - Live text transcribes the whole growing piece at full fidelity on every update

Reported by the whole-pass hunter as the single biggest win in its scope, one coherent rewrite of
`rost-live`'s scheduling and its engine boundary. The decoder hunter adds speculative decoding.

**Bottleneck.** Every `Live::job` for the growing piece is a full `Engine::transcribe` of `open..now`: mel from
scratch, encoder over `L/20ms + 100` positions, cross K/V for every layer, beam 5 from the first token,
fallbacks and recovery on. Job cost grows with the piece (encoder linear in p, attention in p squared, search
in tokens), so updates slow as the piece grows and the sum is roughly quadratic: the estimated update every
2 s, up to 7 s behind, for medium on the Xeon. Exact reuse across updates is impossible: the encoder attends
bidirectionally and `log_mel` scales by the clip's loudest point. Only the final text is bound by the contract;
tentative text has no exactness requirement. The final is reused only if the last tentative covered exactly the
final range, which almost never happens: røst ends after 2000 ms of quiet, so the recording carries about 2 s
of silence that arrived after any tentative started, and with a submit word `Dictation::remove_last_word`
truncates the audio to the start of speech after the last clear pause. `Live` has no truncate at all. So the
final waits for a stale job and then a full job: the estimated "up to 15 s after the end".

**Redesign.**
- *The final, decided early.* Make the recording's end "last speech frame plus a fixed tail", or for a submit
  word the start of the word as `last_word_start` computes it; the 2 s wait only decides the dictation is over.
  Schedule a final-candidate job with the exact final options the moment a pause qualifies as a possible end;
  discard it if speech resumes, reuse it under the existing exact-range rule if not. Every qualifying pause
  (`MIN_WORD_GAP` quiet frames) is a candidate boundary for the submit word. Whether the trailing silence
  belongs in the clip is a product decision; the margin of 100 positions already gives the model 2 s of
  silence.
- *Cancellation.* `Job::run` takes a `Cancel`, but `Live` never tells a worker a job is dead. A generation
  counter per job, exposed as a cheap `Cancel` that `cut`, `end` and new candidates bump, removes up to one full
  job from the final latency. Local and small: do it regardless.
- *Cheap tentatives.* In order of payoff: encode only the last 8 to 10 s of the growing piece (500 to 600
  positions, constant), with the text before it from the previous tentative's stable part passed as the
  `previous_text` prompt; greedy, no fallbacks, no recovery, no timestamps; tokens two successive tentatives
  agree on fed as one batched `prefill` with only the tail searched, which needs a `decode_window` entry that
  starts the search after a forced prefix with the timestamp rules primed; optionally small for tentatives and
  medium for finals and cut pieces.
- *Speculative decoding* (decoder hunter, needs PERF-006). The last transcript is a near-perfect draft for the
  next; verify k draft tokens in one pass, as `prefill` already scores several positions (`want`), accept while
  the choice matches. Exact for greedy (argmax equals draft) and for sampling (`draw` takes one random number
  per step either way). Not exact for beam search: the 5 survivors are rarely on one draft path, and no exact
  tree scheme with a small verification set was found. So greedy with a draft for tentatives, beam 5 for finals.
- *New engine boundary.* `transcribe_mel(&Mel, first, frames, options)` or the like, so `Live` keeps one growing
  spectrogram; a tentative entry point that encodes a section and decodes with a forced token prefix and a
  prompt, greedy, returning tokens; `Cancel` honoured between layers, as it is.

**Payoff.** The whole-pass hunter: the final starts up to 2 s earlier, or at the start of the submit word, and
never queues behind a stale job, so about 15 s becomes something like 5 to 8 s for a 28 s piece with medium on
the Xeon, and a short dictation's final could be ready at its end. Tentatives become roughly constant per update,
a few hundred milliseconds for medium with a short window and greedy, so updates come about once a second
whatever the piece length.

**Risks.** What audio is typed (trailing silence, the submit word boundary) moves into `Live` and must match
`Dictation` exactly or the reuse never fires. Final candidates delay tentatives, which is the right priority.
Tentative quality and flicker change; a trailing window can misread words straddling its start; tentatives get
their own stable and unstable split, which the UI may want. None of it touches the final text. A greedy
tentative no longer matches the final options, so the last-tentative reuse only fires for final candidates.

## PERF-008 - Cross-attention and the decoder's attention are split by head only

Reported by the kernels hunter (high conviction, with the cache format of F120) and the decoder hunter (medium,
local).

**Bottleneck.** `attend` makes one task per head (`for_each_tile(out, state, (rows, width))`). Small has 12
heads on 6 threads, even; medium 16 heads leaves the last round two thirds busy, 89 %; large 20 heads, 83 %.

**Redesign.** Split-K, flash-decoding: cut positions into chunks whose size is a function of P only, say 256;
each (head, chunk) task makes a partial max, sum and weighted V, merged in fixed order. Enough tasks for any
thread count, thread-independent, the same machinery as PERF-005. **Payoff** about 10 % of attention wall time.

## PERF-009 - About ten pool hand-offs per decoder layer: one parallel region per step

Reported by the kernels hunter (high conviction) and the decoder hunter (medium, the pool sibling's change).

**Bottleneck.** Each decoder layer makes about 10 `Pool::run` calls (layer norm, QKV, self-attention, out
projection, cross layer norm, cross Q, cross attention, cross out, FF layer norm, expand, contract): about 240 a
step for medium, 320 for large. Each takes the `turn` mutex, a SeqCst open, a CAS join per worker on one shared
word, a `fetch_add` per index on one shared `next` line, and `close()` spinning with a condvar fallback; all
cores ping-pong two cache lines. Estimated 1 to 3 or 2 to 5 microseconds per run, 0.5 to 2 ms a step, 5 to 15 % of
decode, more for small and for `rost-live`'s many short decodes. Some runs are pure overhead:
`Compute::layer_norm` uses `for_each_chunk(4 * state)`, so 5 beam rows make 2 tasks and a full pool wake-up,
three times per layer. Serial gaps between ops (the `Part::write` scatter into the caches, input quantization in
`products::linear`, `finish_some`) leave workers spinning.

**Redesign.** A region entry in `Compute`: all threads enter once per step or per layer and run the sequence with
static partitions by thread id (weight-row ranges per matrix, (head, chunk) ranges for attention), phases
separated by a sense-reversing spin barrier of about 0.3 to 1 microsecond, no mutex and no shared counter. Layer
norm and quantize of the 5 rows done redundantly by every thread, deleting those barriers: about 6 to 7 barriers
per layer instead of 10 heavyweight runs. Static ranges must be multiples of 32 rows where output is quantized.
Idle workers in serial gaps could prefetch the next layer's weights into L3 (medium's layer 0, about 10 MB, fits
in 12 MB), overlapping the search's serial tail (PERF-010) with the memory stream. Keep dynamic `run` for the
encoder, and spin-then-sleep between regions. The decoder exposes a layer as one ordered list of ops or a
callback that runs inside the region. Quick fix before any of it: run layer norm inline below a few dozen rows.

**Risks.** Static partitions are exposed to a preempted core for a phase; over-partition into 2 to 3 ranges per
thread with stealing inside the phase.

## PERF-010 - The logits head and the search's per-beam tail run serially between steps

Reported by the decoder hunter as a rewrite of the step's tail.

**Bottleneck.** `advance` writes `[5][51,865]` logits. Then, per beam on one thread, `Search::run` copies the row
(207 KB), fills suppressed and special tokens, runs `log_sum_exp` over timestamps and words (two passes each),
a scalar `fold` max, `merge_endings` and a scalar `likeliest` (`partition_point` and `insert` per improvement):
about 5 x 6 passes over 200 KB and 5 x 51,865 exponentials, while workers spin and the memory bus idles.
Estimated a few percent of a step, more at small models and short contexts. The logits matrix is about 37 MB
q5_0 for medium, about 14 % of per-step weight bytes.

**Redesign.** Each tile of the logits product, a fixed number of vocabulary rows (say 2048, never the
per-thread `some`), takes a compact per-beam mask (ranges and a sorted suppressed list built once per step from
`Progress`) and produces per beam a running max and sum for words and for timestamps, the max word, and the
tile's top w + 1 word and timestamp candidates; tiles merge in index order. Logits are materialised only for
`prefill` (no-speech probability) and `Draw`. Exact. After a closing timestamp (`Last::Closing`) only the end
token and timestamp rows can be chosen, about 1,500 of 51,865 rows for that beam; timestamps past `latest` are
never needed. **Risk.** Reproducing `restrict`, the timestamps-beat-the-likeliest-word switch and
`merge_endings` exactly in streaming form; all are max and sum reductions, and `decoding/tests.rs` is the oracle.

## PERF-011 - The q5_0 decoder kernel on AVX unpacks through L1 and serves five rows in three passes

Reported by the kernels hunter, medium-high.

**Bottleneck.** The decoder streams about 0.75 B per weight; at 1.5 to 2 B per cycle per core a core must sustain
about 10 MACs per cycle on 5 rows to keep up, and Sandy Bridge's integer path is close to that, so ALU overhead
per weight byte matters. `integers` unpacks 32 `Packed` groups into L1 scratch, then `integer_products` reloads
them for each input tile; with `INTEGER_INPUTS = 2`, 5 rows take three passes (2, 2, 1), the last at half
efficiency. The offset subtraction (`sub_32(wide, offset)`, 2 ops per input block on AVX, plus `join`) runs in
the inner loop. Scales are f32 in `Packed`: 192 B per group against 176 B in the file, 9 % more stream. `Group`
is 288 B aligned to 32, so every other group straddles a line in the scratch.

**Redesign.** For decoder-sized inputs (5 rows or fewer) unpack in registers inside the tile loop, a quad at a
time, all 5 inputs against it; to fit 16 xmm registers, drop the separate `wide` accumulators and widen each half
into i32 or convert and FMA per half. Keep the scratch path for many-row calls. Hoist the offset:
`sum_b sw*sx*(dot - 16 sum x) = sum_b sw*sx*dot - 16 * sum_b sw[row,b] * (sx*sum x)[b]`, the second term a tiny
f32 product once per weight row (changes rounding, which is allowed). Store scales as f16 and convert 8 at a
time with integer shifts and a multiply by 2^112, no F16C needed (zero and subnormals handled by the multiply;
q5_0 scales are never inf or NaN in practice, which should be stated): 8 % less decoder weight traffic,
exactly the same result. The logits matrix benefits most.

## PERF-012 - Every fallback temperature prefills the same prompt again

Reported by the decoder and the whole-pass hunters, medium, local.

`decode_window` calls `model.prefill(&prompt, ..)` before each temperature. The prompt's K/V depends only on the
prompt and this window's audio, both unchanged. With a vocabulary prompt of up to about 223 tokens that is a
full batched pass through every layer per temperature. Keep the committed prompt rows and their row ids and
reset the beams to them: a checkpoint and restore in `BeamCache`, which the decoder owns. With the prompt in
PERF-005's shared prefix it is free.

## PERF-013 - The context margin is a direct multiplier on the encoder

Reported by the encoder hunter for the whole-pass scope.

The encoder's cost is linear in P for short clips. `CONTEXT_MARGIN = 100` positions in `src/stt.rs` is 2 s of
silence: a 3 s dictation encodes 250 positions instead of 150, so 40 % of its encoder is margin. Any change
must be measured for accuracy. In the same spirit, the impossibly-long re-transcription in `src/stt.rs` encodes
at P 1500, about 5 times a Fit encode plus a quarter of attention on top; it is rare. Recovery's two pieces
could be one batched GEMM (rows of both, attention block-diagonal), worth it only after PERF-001, since it buys
weight reuse, not flops.

## PERF-014 - The spectrogram is recomputed from scratch on every job

Reported by the encoder and the whole-pass hunters, both as low value on its own.

The spectrogram is under 1 to 2 % of a short dictation: scalar f64, a Stockham FFT on `Complex` f64 arrays and
`f64::log10` per bin, about 3 to 5 microseconds per frame. f32 vectors could make it 3 to 5 times faster for
about 1 %, spending accuracy margin. Exactly reusable for live text: each frame's unscaled log energy depends
only on its 400 samples, and only the clamp and scale (`max - RANGE`, `(x + 4) / 4`) depend on the clip. Keep
unscaled frames across jobs, append new ones (recompute the last two that straddled the old end), track the
running max and scale in `copy_window`. Needs state held across calls, so do it only as part of PERF-007's new
boundary, where `transcribe_mel` would also let `src/stt.rs`'s full-context retry reuse the mel and remove
`Live::job_for`'s copy of the piece (up to 1.8 MB per job). With an unchanged spectrogram prefix, conv outputs
for all but the last two positions are bit-identical between live jobs, but that is 3 % of the work and the
first attention layer mixes every position.

## PERF-015 - Small per-call costs in the decoder and the kernels

Collected from the decoder and kernels hunters, each local and small.

- Causal prefill: `attend` groups queries by equal `seen`; causal queries all differ, so a prompt prefill of a
  few hundred tokens runs one query at a time with `T = 1` tiles. Group them in blocks with a masked last tile.
- `quantize_body` sums the 32 bytes in a scalar loop and reduces the max through a stack store; `psadbw` or
  `pmaddubsw` with ones and a shuffle reduction are cheaper. Matters in the decoder and today's per-block
  re-quantization.
- Allocations on every decoder op, about 10 per layer per step: `attend` builds a `Vec` of groups,
  `Run::slice` allocates per block, `project` builds two `Vec`s.
- `Search::run` clones `live[candidate.parent]` for every surviving candidate every step, O(len x width); with
  parent indices and a shared token arena a text is materialised only when it ends.
- The encoder allocates a `vec![Tail::replacing(..)]` per layer and `self_attention` collects two `Vec`s;
  negligible.
- `Compute::normalized` (used by `project`) calls `self.layer_norm` per row, each a `pool.for_each_chunk`,
  correct only because it is nested in a task and runs in place; unspread, it runs on the caller and each row
  becomes a one-chunk loop that `run` short-circuits. Normalize the whole batch in one call.

## PERF-016 - A clip over 28 s re-encodes audio the previous window saw

Reported by the whole-pass hunter, as irrelevant to røst and live.

When a window ends with an unfinished segment, the next starts at `advance` and re-encodes everything after it
at the full 1500 positions, including audio already seen. røst's and `rost-live`'s pieces are capped at 28 s and
always fit one window. The bench's `whole` comparison in `crates/rost-bench/src/live.rs` transcribes the whole
recording in one call, which for recordings over 28 s is multi-window and legitimately differs from live text;
its "equals" column only means something up to 28 s.
