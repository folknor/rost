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

- *Final norm.* The last band could carry its rows into the final norm and a packed input for all audio
  projections. Today a projection uses a head per task on ordinary models. A window can be encoded without
  projecting it, and the weights of each stack determine the input format.
- *Packing.* Kernels read strided rows directly. Try grouping the activations by K block, for example
  24 positions by 32 channels, 960 bytes with scales and corrections included. Account for reuse across
  audio heads and for bands that already fit in cache.
- *Shared cache lines.* Neighbouring quantized blocks of 40 bytes can share a line when helpers write them.
- *Sums.* The last K slice could deliver the result directly. Today the epilogue gathers a strip of 32
  from two float panels or four groups after the last slice.
- *Hidden slabs.* A band keeps all its hidden channels between expansion and contraction. A slab of them at a time
  would bound that to L2, at the price of a wait per slab.
- *Placement.* Nothing keeps a band and its helpers in one L3 group. That belongs to PERF-024.
- *The Xeon.* Every band unpacks all the weights of its products. Its 12 MB L3 and six cores have not been measured. If
  bands lose there, a larger `band_rows` or weight panels owned across bands are the first things to try. The longest time
  between two cancellation checks has not been measured there either.

**Risks.** Trading activation traffic for repeated weight traffic. Small's two q5 matrices are 3.09 MiB per layer.

## PERF-002 - Encoder arithmetic on the Xeon E5-1650

On kdbrain, compare the AVX integer kernel with expanding compact q5_0 panels to floats in scratch.
The integer kernel takes two positions at a time and runs each byte dot and saturating add on two
128-bit halves. The Xeon has neither AVX2 nor F16C. Forcing AVX on a Ryzen cannot settle this.

Pair adjacent packed groups into the float kernel's 16-column lines. Decode signed coefficients and
apply each scale once per K panel, outside the position loop. Feed it unquantized norm, GELU and
attention outputs. Start with `float_tile` and specialize for separate multiply and add. Check for
spills with 6 x 16 (12 accumulators) and a narrower tile. Compare short and long windows. Permanent
`WeightFormat::F32` is an arithmetic control that takes 128 bytes per block instead of 22.

Include the final audio projection. In `loader.rs`, `Weights::audio` uses the decoder weight policy,
so setting only the encoder to f32 misses it. Keep the token decoder compact. Verify text because
skipping activation quantization changes the arithmetic. Select only by CPU class and matrix or
window shape, independently of worker count, cache warmth and preview history.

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

## PERF-007 - Remaining local encoder work

Reported by encoder, threads and live.

- The first convolution still writes all rows of the shortened input before the second starts.
  Measure the remaining traffic before carrying the overlapping row between bands. Keep the cancellation
  check between products. Positional addition runs by blocks of rows and restores the repeated positions
  there. Compare with adding in the output strip if that pass still costs enough.
- Inspect generated code for the 32 floats between GELU and quantization in `micro/finish.rs`.
  Keep the finite check and the existing order if keeping them in registers helps.
- Measure descriptor allocation in `layers/encoder.rs` and `kernels/window.rs`. The descriptors borrow
  the window, so reusing their storage must preserve the checks on ownership and completion.
- Measure contention on ordinary loop claims before batching adjacent tasks, especially four-row
  normalizations. Check whether claims and membership actually share a cache line.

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
and long prompts.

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

## PERF-014 - Carry raw proposals across preview rolls and into finals

A draft belongs to one engine and start in `GrowingClip`. A rolling preview can get another clip in
`roest/src/live/inputs.rs`, and finals get no draft. Measure how many tokens would still match across
those boundaries. Keep the raw token proposals with their sample ranges separate from the audio snapshot.
Shown text is filtered and untimed words have no exact sample positions. Recheck every proposal against
the receiving search, including its timestamps and branches. A missing or late preview must give the same
final.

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

## PERF-021 - Copies of samples and spectrogram rows within a piece

Reported by live, always-on and threads. The remaining work is within a bounded piece.

- The mailbox owns a copy, the listener appends to a contiguous recording and `Input::through` copies
  into growing clips. A seal can now extend a clip while a shorter preview still holds it. This rebuilds
  the prefix and loses the cached frames. Measure how often before introducing immutable sample blocks
  with cheap frozen views. The engine also needs contiguous samples for pauses and recovery.
- `Spectrogram::section` copies shared rows out of the prefix, computes the edge and rescales.
  `MelSection::copy_to` copies again. Without previews a final starts cold. Measure whether publishing
  raw tiles before a request, or scaling them directly into the convolution input, pays. On a Ryzen
  5900X a repeat request near 28 s including the edge takes about 36 us with synthetic filters.
- Reuse across starts would change the single-start cache. Detector frames of 512 samples against a
  hop of 160 give five phases. Only interior rows on the same grid can be shared. Rebuild the reflected
  and padded edges and take peaks over the requested range only, even after a longer preview. With an
  unchanged clamp, interior scaled rows and convolution outputs could be shared up to self-attention.
  Check the memory traffic on the Xeon before caching wide intermediates.

File input still loads a whole WAV before feeding the driver.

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
- *Search:* PERF-014, PERF-015, in that order.
- *Live:* PERF-017, PERF-021.
- *Threads:* PERF-008, on the runtime of PERF-024.
- *Always-on:* PERF-031.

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
