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

## PERF-008 - The caller still packs three decoder inputs and writes text history

**Bottleneck.** For a short step with q5_0 matrices and whole blocks per head, the caller
normalizes and quantizes the inputs of self QKV, cross Q and the feed-forward expansion.
That is 3D values per row per layer, or 368,640 at five medium rows across 24 layers.
It also writes each stream's K/V in `Step::layer` and builds the runs.

**Coordination.** In `decoder/activations.rs` a layer of a short step still has six dense
product phases, two attentions and sometimes a merge per attention. Even an empty range
owes a response. Measure scheduling complete rows of normalization and packing on workers
without adding a phase at every norm. Compare greedy and beam separately. A fixed subset
of the pool and the lifetime proof for borrowed jobs belong to PERF-024.

**Head ownership.** Try projecting a head's Q, K and V together across beams and attending
as soon as its visible history is ready. It needs a scoped writer and a read view of that
head alone, including all visible K/V during causal prefill. A whole immutable `Run` cannot
borrow history still being written. For immutable audio, try releasing helpers per finished
query head and merging the pieces on the last arrival. Keep `Split::of`, query groups and
merge order independent of the team. Measure uneven head counts and mixed histories, where
only piece zero does whole groups, against the cost of synchronization and broken weight streams.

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

## PERF-010 - Work left in long prompts and paired recovery

Reported by decoder step and threads. On plantasjen the medium model with 12 threads and 192 prompt rows
took 188.58 ms with strips against 183.01 ms with independent blocks, four faster pairs in ten. See
`reference/performance.md`. Measure the cost of the team waiting after every attention tile and of keeping
the hidden rows for a whole pass. Try grouping tiles of a head to reuse audio across the 24-query boundary.
Keep the split and merge order for each query and never multiply by a masked future value. Measure the
Xeon too.

In `decoder/activations.rs`, all positions still go through the whole last layer even when only a few need
scores. After writing self K/V, try carrying only the requested rows with their original histories and audio.
Account for repeated and out-of-order requests and unscored windows. Also measure sharing the first layer
through cross Q for identical prompts in recovery, or caching that part for a static prompt.

## PERF-011 - Traffic and packing for long, distinct text histories

On medium, five independent histories of 100 positions read 93.8 MiB per step.
Even in parallel `BeamCache::begin` still writes 15 MiB every 16 steps before
the layer work starts, about 1 ms on plantasjen (see `reference/performance.md`).
Once a panel has been packed, a sole survivor still takes the branching path.

Measure packing during the head work and retiring unused panels on long runs.
Keep the retained prompt available for rewind and abandoned steps inaccessible.
Compare with the short histories too. Any trial of bf16 must round on the first
write in every layout and check accuracy. Recent values still look up the row
again after scoring the key.

# Search

## PERF-015 - Reuse failed beam work and measure parallel draws

Within one retry batch the search submits one row per distinct prefix. Across batches and after the
initial beam, only the prompt survives. Measure how often retries stay on an evaluated path and for
how long. Ranked candidates cannot supply a draw. Saving normalized states for lazy reprojection costs
about 4 MiB per 1000 rows at width 1024, but gives no keys or values to continue a branch that leaves
the saved path. Include the cost of rebuilding or retaining those histories and the cost on successful
windows. Keep the 32-token repetition check.

Each distinct row is still copied and masked on the caller. Try parallel draws if the remaining
softmax work warrants it. Preserve the per-attempt streams, cancellation checks and ladder order for
successes and errors. Compare whole windows on `counting` with the same text and fallback counts.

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

## PERF-017 - Shorter revision windows during continuous speech and catch-up when behind

With live text enabled, `Boundary::preview` still refreshes a growing window after as little as one
frame of new speech. Until it rolls at 6 to 8 s, refreshing every 256 ms for 8.192 s encodes
135.168 s of prefixes plus 64 s of margin. Try revising 2 to 3 s with a short overlap. Sweep margin
and agreement wait on kdbrain first (see `notes/todo.md`). Judge by time to a correct stable word,
churn and omissions. A shorter context can lose words and the margin and prompt cost work each time.

A cut still waits for its final. When speech between the cut and the first surviving window
cannot stand alone, or a long pause prediction straddles the cut, several windows may need
rebuilding in order. A worker far behind the speaker also starts with the oldest missing window.
Try showing the newest speech first and filling holes later. Distinguish a pending hole from a
failed preview, keep the latest requested end and let useful work finish. Untimed previews need
alignment evidence or a timestamped bridge to divide a window. Never drop repeated words on
spelling alone. Keep all final searches independent of previews.

# From audio to jobs

## PERF-021 - Cold finals and reuse across starts

Without previews a final starts cold. Measure whether preparing stable raw mel rows ahead of
the first request pays for work lost on cancellation. A repeated 28 s section on the 5900X now
takes 26 to 28 us including scaling. The separate copy to the convolution input in `encoder.rs`
takes 16 to 20 us for 3000 frames. Compare direct scaling there including recovery, which can
read several windows at the scale of one clip.

Before expanding the single-start cache, measure how much overlap has the same grid. Detector
frames of 512 samples against a hop of 160 give five phases. Only interior rows on that grid
can be shared. Rebuild reflected and padded edges and use only the requested range for peaks,
even after a longer preview. Check traffic on the Xeon before caching wider intermediates.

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

## PERF-024 - Placement under load and admission to the pool

**Placement and waking.** Measure end-to-end speech on a busy desktop. Compare unbound workers
with L3 groups and a representative for the second group. Include longer windows and record
the gaps between decoder regions, especially those between 250 us and 2 ms, and the tail of
the first phase after a gap. The synthetic comparisons in "Waiting in the thread pool" in
`reference/performance.md` cover only 180 positions and artificial pauses. Keep the caller
unbound, respect quotas and partial masks and fall back to unbound workers. A permanent
affinity interface must fit the engine's dependency and unsafe code rules.

**Admission.** Measure how long an urgent call waits for a normal one in `engine/turns.rs`
and how much of that time the normal caller works alone. Only one run may compute between
cancellation checks. Lending a second run the idle workers needs a change there before it
can pay. Compare a width cap for normal runs under contention, including the effect of
longer stretches between checks.

**Workspaces.** Count misses at `Engine::run` across repeated pairs of overlapping runs.
One long run interrupted by successive urgent calls can reuse the same spare for all those
calls after the first. When both finish only one workspace survives for the next pair.
Measure the cost of that second allocation against the memory retained by a second spare.

# Always on

## PERF-031 - Measure the packed word classifiers

Compare `brokkr bench wake` with 3722c6e on plantasjen. Check the digest, `word_us` for the 32-output panels
in `wake/classifier.rs` and `front_end_us` for the cost of checking for digital silence on ordinary audio.
The whole classifier for `hey_jarvis` cost about 0.13 ms of one core per second of audio. Drop the packing
if it does not pay. The sandbox could not prepare the model files warm.

# What the hunters would do first

- *Encoder:* PERF-002 on the Xeon, then what is left of PERF-001.
- *Decoder step:* The dense products of PERF-008 and PERF-009, PERF-010,
  then PERF-011.
- *Search:* PERF-015.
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
