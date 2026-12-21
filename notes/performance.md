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

## PERF-013 - The context margin is a direct multiplier on the encoder

Reported by the encoder hunter for the whole-pass scope.

The encoder's cost is linear in P for short clips. `CONTEXT_MARGIN = 100` positions in `src/stt.rs` is 2 s of
silence: a 3 s dictation encodes 250 positions instead of 150, so 40 % of its encoder is margin. Any change
must be measured for accuracy. In the same spirit, the impossibly-long re-transcription in `src/stt.rs` encodes
at P 1500, about 5 times a Fit encode plus a quarter of attention on top; it is rare. Recovery's two pieces
could share the encoder GEMMs (rows of both, attention block-diagonal) to reuse weights across pieces.
