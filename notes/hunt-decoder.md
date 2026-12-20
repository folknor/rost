# Hunt: the decoder and the search

Scope: `decoder.rs`, `decoding.rs`, `decoding/{rules,search,segments}.rs`, `beams.rs`, and how
they drive `encoder/activations.rs`, `kernels/{mod,key_values,products,vector}.rs` and `pool.rs`.
The numbers below are what I worked out by reading the code, not measurements. Model sizes used:
small 768 wide with 12 layers, medium 1024 wide with 24 layers and 16 heads, large 1280 wide with
32 layers and 20 heads. The vocabulary is 51,865 and the text context 448.

## What one step costs today (medium, beam 5, q5_0)

Bytes read from memory on every step, for all beams together:

| What | Size | Note |
|---|---|---|
| Layer weights | about 14 x 1024^2 x 24 = 352 M weights, roughly 0.7 B each: **about 250 MB** | read once for all 5 rows, which is good |
| Logits matrix | 51,865 x 1024 q5_0: **about 37 MB** | plus 5 x 207 KB of logits written, then copied again per beam |
| Cross K/V, F32 (the engine default, and røst does not change it) | positions x 2048 x 4 B x 24: **12 MB per layer and 295 MB a step at 1500 positions**, 59 MB at 300 | read once for all 5 queries, which is good |
| Self K/V | len x 2048 x 4 B x 24 **per beam**: about 20 MB per beam at 100 tokens, so **98 MB for 5 beams**, 196 MB at 200 | each beam reads its own copy of a prefix that is nearly always shared |

Synchronisation: about 10 `Pool::run` loops per layer (layer norm, QKV product, self-attention,
out product, cross layer norm, query product, cross attention, out product, FF layer norm,
expand, contract), so about 240 a step for medium and 320 for large, each followed by a close
and spin. Serial work between steps (per beam, copying 207 KB of logits, `restrict` with three
passes and two `log_sum_exp` over 51,865, `merge_endings`, a scalar top-k) runs on one thread
while the others spin.

On the Xeon (no FMA, SSE integer products with `INTEGER_INPUTS = 2`, DDR3) a step sits near the
balance point between compute and memory bandwidth. So anything that cuts bytes *or* gets more
rows out of each pass over the bytes pays off there.

---

## High-conviction opportunities

### 1. Every `transcribe` call allocates and zero-fills about 0.75 to 1.4 GB (local fix, possibly the largest win on short clips and live)

**Bottleneck.** `Engine::transcribe` starts with `decoder = None`, so every call builds a new
`Decoder`. That makes a `BeamCache` with `max_beams x layers` `KeyValues` at the full text
capacity of 448, plus one cross `KeyValues` per layer.

- Self cache: medium has 28 chunks x 16 heads x 2048 floats per layer = 3.67 MB, x 24 layers x 5
  slots = **440 MB**. Large: 5.7 MB x 32 x 5 = **about 920 MB**.
- Cross cache: medium at full context **295 MB**, large 490 MB.

`Buffer::zeros` is `vec![Line([0.0; 16]); n]`, and `Data::Halves` is `vec![Half::default(); n]`.
`Line` and `Half` are user structs, so the standard library's `IsZero` specialisation does not
apply. Neither allocation gets `alloc_zeroed`: both write every byte on one thread, after taking
one page fault per 4 KB page. Then everything is freed at the end of the call. A 3 s dictation
whose decode itself takes a few hundred ms pays about 100 to 300 ms of memset and page faults
before its first token, by my estimate. rost-live pays it again on every job. The cross cache
is zeroed and then overwritten by the projection straight away. The self cache is zeroed to 448
positions, while a dictation uses 30 to 150.

**Redesign.**
- The decoder's memory lives as long as the engine, not one call: a `Mutex<Vec<DecoderBuffers>>`
  of spares in `Engine`, or the decoder state kept by the caller. That is the whole-pass
  sibling's seam, and they should want it.
- Allocate with `alloc_zeroed`, or a typed `Vec<u8>` cast, so that untouched pages cost nothing.
  `KeyValues` needs initialised memory only for soundness (scores for unseen lanes are computed
  and never read).
- Grow the self cache in chunks of 16 positions as the text grows, not to 448 at once.

**Payoff.** It removes a fixed cost per call that scales with the model and not with the audio.
That matters most for what røst does most: short dictations, and re-transcription in rost-live.
**Risk.** None for the contract.

### 2. A shared-prefix (tree) self-attention cache: read the common prefix once for all beams (rewrite of `beams.rs` and the self-attention grouping)

**Bottleneck.** `BeamCache` gives each beam a contiguous slot, and copies the positions that
differ when beams fork. Attention then runs one group per beam: `attend` groups by `(source
pointer, seen)`, so 5 beams make 5 groups of 1 query each. Each group streams the whole
`len x 2 x state` of its slot. Beams at width 5 share all but their last few tokens, and the
caller's `prompt` (røst passes its vocabulary) is shared by construction. So about 80% of
self-attention bytes are the same prefix read 5 times. At 150 tokens, that alone is about
150 MB a step for medium, more than half of the weight traffic. The cost grows with text
length, which is exactly where the scope says it hurts.

There is a second structural cost. The 1-query-per-group shape means `float_tiles` runs with
`T = 1`, so each key line loaded feeds one FMA pair. That is the worst shape for the Xeon's
load ports.

**Redesign.** Store self K/V as a tree of chunks, or as one shared prefix and short per-beam
suffixes:
- Positions where all live beams have the same row id (`rows` already tracks this exactly) live
  in one shared `KeyValues` per layer. Each beam owns only a suffix of a few tokens.
- Attention per layer becomes two kinds of groups. One group covers the shared prefix with all 5
  queries at once (`T = 5`, read once). Then there is one tiny group per beam for its suffix.
  The partial softmaxes are merged with a running max and sum (flash-decoding style). Split
  points are fixed by position (the prefix length), not by threads, so the result stays
  independent of the thread count.
- Forking copies nothing. When every beam's first k suffix rows agree, they are promoted into
  the prefix. That is a move, or just advancing an index if suffixes are kept as ring buffers
  and the prefix as append-only.
- Store self K/V in bf16 as well (the `Format::Bf16` path exists). With the prefix read once,
  this halves what is left.

**Payoff.** About 4 to 5x less self-attention traffic at beam 5, and better arithmetic intensity
on the prefix. On long texts this is likely a 20 to 35% step-time cut for medium by my estimate,
more for large. The retry decodes (width 1) gain nothing, and lose nothing either.
**Risk.** The new summation order changes bits, not accuracy. The cache invariants (no
half-written step, `reset` after an abandoned step) have to be rebuilt. The `beams.rs` tests
already describe the behaviour to keep.

### 3. A decoder pass over a batch of independent streams (the big rewrite; it unlocks the next three wins)

**Bottleneck.** The decoder assumes one search: every live text has the same length (`BeamCache::len`,
`Seen::Causal { before }` shared, one positional row per step index), the same audio (one `cross`),
and one owner (`TokenModel` is `&mut` for the search). So every decode the engine runs has to run
alone, and a decode of width 1 (every fallback temperature, `Search::Greedy`, every
`recovery::retry` piece) streams about 290 MB of weights and logits matrix for **one** row. On a
memory-bound pass, 5 rows cost little more than 1. The fallback ladder (0.2, 0.4, ..., 1.0) is
sequential, so a bad window can cost up to 5 full extra decodes, each at the worst efficiency
there is.

**Redesign.** `Decoder::step` takes rows from several *streams*. Each stream has its own position,
its own self cache (or tree from item 2), and its own cross K/V reference. Weights are read once
for all rows. Cross attention runs one group per distinct audio, which is already how `attend`
groups by source. The search becomes a set of independent `Search` state machines. Each one
submits its rows for the next pass and gets its logits back. A driver loop runs passes until every
stream has ended. The kernels already promise that "a value is always calculated by the same
operations in the same order, whichever other rows are in the call", so a stream's result is
bit-identical whether it runs alone or batched. That keeps the contract trivially.

What it unlocks:
- **All fallback temperatures at once.** When the beam result is bad, start every remaining
  temperature as its own width-1 stream in one batch (5 rows, about the cost of 1). Keep the first
  in order that passes, and stop the later ones as soon as an earlier one finishes and passes.
  This needs one change in behaviour: `Random` is one stream shared by all temperatures in turn
  (`Random::new(0)` once, before the loop). Each temperature needs its own seed, for example
  `Random::new(index)`. Sampling stays reproducible and equally random, but the texts change.
  Worst case for a bad window goes from 1 + 5 decodes to about 1 + 1.3.
- **Recovery's two pieces** (`recovery::retry` decodes `left`, then `right`): batch them, and
  start `right` speculatively. Their audio differs, which the per-stream cross reference handles.
- **rost-live**: a cut-off piece's job and the growing piece's job could share passes. That is
  the whole-pass sibling's call.

**Payoff.** Large on bad windows and live. Nothing lost on the common path, a single beam search.
**Risk.** This is the most invasive change: `TokenModel`, `Search::run` and `decode_window`
all change shape. Memory grows by one self cache per stream, which item 1's growable cache
makes cheap.

### 4. Speculative decoding with the previous live transcript as the draft (needs item 3, exact for greedy and sampling)

rost-live re-transcribes the same audio plus a little more, again and again. The last transcript's
tokens are an almost perfect draft for the next one. The decoder can verify k draft tokens in one
pass, exactly as `prefill` already scores several positions in one pass (`want`). Accept while the
choice matches, and continue normally from the first mismatch.
- Greedy: exact, since acceptance is "argmax equals draft".
- Sampling: exact too, since `draw` consumes one random number per step whether verified or not.
- **Beam search is not exactly speculatable** this way. The 5 survivors at each step are rarely all
  on one draft path. I found no exact tree scheme whose verification set stays small.

So the win needs the whole-pass sibling to choose greedy for *tentative* live jobs and beam 5 only
for a piece's final text. `Job::run` says to use the same options for every job, so that the last
tentative result can be reused as the final text. That reuse would then only happen when a piece's
final options match. On the decoder side this needs per-stream "verify these tokens" steps, which
item 3's stream design gives for free (a stream submits k rows instead of 1). Payoff: tentative
jobs at a small fraction of today's step count.

### 5. Cross K/V bytes: bf16 by default, int8 as the experiment

At full context the cross K/V (295 MB a step for medium) is *larger than all the weights*. With
`Fit` on short clips it is 20 to 60 MB, still a fifth of the step. Every step and every retry
reads it in full. Bf16 exists and is exact in its arithmetic, but `EngineOptions::audio_cache`
defaults to `F32` and røst does not set it. Measure it on the Xeon, which has the slowest memory,
and make it the default if accuracy holds. That is a decision, not a rewrite.

Beyond that, keys and values as int8 with one scale per (position, head) are 4x smaller than f32,
and the integer dot-product machinery exists (`maddubs` on SSE). Per-head int8 keys are known to
hold up in attention, but accuracy has to be proven on nb-whisper. The format would be produced
by the encoder sibling's projection. The decoder would want it in the attention layout directly,
`[chunk][head]{keys [width][16], values [16][padded]}`.

### 6. Fuse the logits head with `restrict` and top-k (rewrite of the step's tail)

**Bottleneck.** `advance` writes `[5][51,865]` logits. Then, per beam, on one thread, `Search::run`
does all of this:
- copies the beam's row (207 KB);
- fills the suppressed and special tokens;
- runs `log_sum_exp` over the timestamps and then over the words (two passes each: max, then
  exp);
- takes a scalar `fold` max;
- runs `merge_endings` and a scalar `likeliest` (`partition_point` and `insert` per improvement).

That is about 5 x 6 passes over 200 KB, plus 5 x 51,865 exponentials, serial between steps while
5 workers spin and the memory bus idles. My estimate is a few percent of a step, more at small
models and short contexts, where steps are fastest.

**Redesign.** Each tile of the logits product, a fixed number of vocabulary rows, say 2048, never
the per-thread `some`, so that the result does not depend on the thread count, takes a compact
per-beam mask (ranges and a sorted suppressed list, built once per step from `Progress`). It then
produces, per beam: a running max and sum for words and for timestamps, the max word, and the
tile's top (w + 1) word candidates and timestamp candidates. Tiles are merged in index order, so
the bits are fixed. Logits are never materialised except for `prefill` (no-speech probability) and
`Draw`, which keeps the full path. It is exact. Three extras:
- After a closing timestamp (`Last::Closing`), only the end token and the timestamp rows can be
  chosen. The product only needs about 1,500 of 51,865 rows for that beam.
- Timestamps past `latest` are never needed.
- The parallel tail also overlaps with the next step, see item 9.

**Risk.** Reproducing `restrict`, the "timestamps beat the likeliest word" switch and
`merge_endings` exactly in a streaming form. These are all max and sum reductions, so it is
doable. The existing tests in `decoding/tests.rs` are the oracle.

---

## Medium-value local changes

7. **Prompt K/V reuse across retries.** `decode_window` calls `model.prefill(&prompt, ..)` again
   before each temperature. The prompt's K/V depends only on the prompt and this window's audio,
   both unchanged. Keep the committed prompt rows, and their row ids, and reset the beams to them.
   This saves one prefill (several rows, one full weight pass) per retry. With the prompt in the
   tree prefix of item 2, it is free.

8. **Cross-attention parallelism by position, not only by head.** `attend` makes one task per head
   (`tile = (all rows, width)`). Small: 12 heads on 6 threads is even. Medium: 16 heads on 6 threads
   leaves the last round two-thirds busy (89% use). Large: 20 heads leaves 2 of 6 busy (83%). Split
   each head's positions into fixed blocks (say 256) with a merge of partial softmaxes, the same
   machinery as item 2. The result is balanced, and still independent of the thread count. The
   kernels sibling owns it, and the decoder should ask for it.

9. **A step as one pool program, not about 240 loops.** For rows = 5 every op is tiny (about 10 to
   40 microseconds of work). Each `Pool::run` pays an open, a cache-line handoff and a `close` with
   spin, about 1 to 3 microseconds on a two-socket-era Xeon, plus load imbalance. That is about 0.5
   to 1 ms a step by my estimate. A persistent step program would run one `run` per layer, or per
   step, with fixed column slices of every matrix per thread and a spin barrier between dependent
   ops. It would remove the caller-only gaps: the serial `Part::write` scatter into the caches, the
   serial input quantisation in `products::linear`, and `finish_some`. Idle workers in the serial
   gaps could also prefetch the first layer's weights into L3 (layer 0 of medium, about 10 MB, fits
   in the Xeon's 12 MB). That way the search's serial tail (item 6) overlaps with the memory
   stream. This is the kernels and pool sibling's change. The decoder's side is to expose a layer
   as one ordered list of ops.

10. **Per-candidate `Text` clones in `Search::run`.** `live[candidate.parent].clone()` clones the
    token vector for each surviving candidate on every step. That is O(len x width) a step, small
    next to the model but pure waste: with parent indices and a shared token arena (or `Rc` chains),
    a text is materialised only when it ends. Do it on the way past, as part of item 3.

---

## Where the decoder meets the siblings

- **Encoder** (owns the cross K/V): produce the cross K/V in the decoder's final format (bf16 or
  int8, the attention chunk layout) straight from its last block, so it is not projected as
  f32 then rounded. `next_window` today projects 1500 x 1024 to 2048 per layer with `project`.
  `spread` makes one batch per 16-position chunk, so the 1.5 MB key-value matrix is re-read and
  re-unpacked about 94 times per layer at 16 rows a pass. That is encoder-sized work (about 75 G
  multiply-adds for medium at full context), done per window and per live job. It should run at
  the encoder's 48-row blocks or more.
- **Kernels**: grouped attention with `T > 1` over a shared prefix, partial-softmax merge,
  position-split attention (items 2 and 8), a fused logits epilogue with reductions over fixed
  tiles (item 6), and a pool that runs one program per step (item 9).
- **Whole pass**: keep decoder buffers across calls (item 1). Ask for batched fallback and
  recovery decodes (item 3). Choose greedy with a draft for tentative live jobs (item 4). Make
  `audio_cache: Bf16` the default if accuracy holds (item 5). `stt.rs`'s second full-context
  transcription of an "impossibly long" text also re-pays item 1's allocation.

## Other findings

- `Random` is one stream across all fallback temperatures (`Random::new(0)` before the loop). That
  makes each temperature's draws depend on how many tokens the earlier ones took, and blocks running
  them in parallel (item 3).
- `Buffer::zeros` and `vec![Half::default(); n]` look like cheap zeroed allocations, but they are
  full memsets. See item 1. The same pattern costs encoder and mel buffers wherever `Buffer::zeros`
  is used for large sizes.
- `BeamCache` capacity is always the model's full text context, while `TranscribeOptions::max_tokens`
  and the actual text lengths are far smaller. Sizing to what is used is part of item 1.
- `Decoder::next_window` keeps the cross caches when a shorter window comes, but rebuilds every
  layer's cache when a longer one comes. Fine, but with item 1's long-lived buffers it should
  simply allocate at full context once.

## Order I would do it in

1. Item 1 (allocation): local, no accuracy risk, likely large on short clips and live.
2. Item 5's bf16 default: measure, then decide.
3. Item 2 (tree self cache plus bf16 self K/V) and item 7 together: the main per-step rewrite.
4. Item 3 (streams), then fallback batching, then item 4 with the whole-pass sibling.
5. Item 6 (fused head) and item 9 with the kernels sibling.
