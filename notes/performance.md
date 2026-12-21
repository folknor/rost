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

## PERF-013 - The context margin is a direct multiplier on the encoder

Reported by the encoder hunter for the whole-pass scope.

The encoder's cost is linear in P for short clips. `CONTEXT_MARGIN = 100` positions in `src/stt.rs` is 2 s of
silence: a 3 s dictation encodes 250 positions instead of 150, so 40 % of its encoder is margin. Any change
must be measured for accuracy. In the same spirit, the impossibly-long re-transcription in `src/stt.rs` encodes
at P 1500, about 5 times a Fit encode plus a quarter of attention on top; it is rare. Recovery's two pieces
could share the encoder GEMMs (rows of both, attention block-diagonal) to reuse weights across pieces.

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
- The encoder collects cache chunks into a `Vec` per layer in `store_window`.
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
