# Bugs in the Whisper engine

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

From a reading of the source. Nothing was run, and the examples are constructed inputs: no hunter has evidence that
the released models produce the extreme values. Each entry names the scopes that reported it. Paths without a crate
are relative to `crates/roest-whisper/src`. T40 is the timestamp at 40 frames of 10 ms, EOT the end token. More engine
findings are in `notes/bugs.md`.

## ENG-026 - Packing the weights cannot fail politely

The loader plans a model's memory from its header and reserves fallibly, but the constructors in `kernels/matrix.rs` and
`kernels/buffer.rs` still allocate infallibly. If memory runs out there, the program aborts.

## ENG-023 - Comments and documents that do not match the engine

Reported by the scopes in parentheses.

- `reference/whisper-tunables.md` does not say that the one-second cap of `LATEST_FIRST` applies only when the first token is
  a timestamp (encoder, decoder step, search).
- The crate readme says AVX alone. `cpu.rs` also requires SSSE3 and SSE4.1. Without them it falls back to scalar or
  refuses an explicit request (encoder, decoder step, threads).
- `gelu` in `bench.rs` and `kernels/mod.rs` is called exact. It is the erf form by approximation, and vectors return zero
  below a cutoff where the true value is a subnormal, as at -14 (encoder, threads).
- `kernels/micro/mod.rs` says matrices keep LINE rows together. Float panels have 16 and q5_0 groups 8 (encoder).
- `Compute::for_blocks` promises two blocks or more per thread. 37 rows on six threads give ten tasks, and 100 on seven
  thirteen (threads).
- `layers/encoder.rs::audio` says mixed stacks quantize at most once. On the scalar path `Shared::product` never sets its
  flag, and each 16-position chunk is quantized again per stack, 94 chunks at 1500 positions. The output is the same
  (encoder).
- `Matrix::LARGEST_ACTIVATION` says that nothing overflows up to 1e25. That needs a bound on width: 2^21 blocks at scale
  65504 overflow. Bench API only (threads).
- `reference/whisper-tunables.md` says that a window of ten frames or fewer gives no text. `Window::starting_at` tests what
  is left of the clip, so a fixed one-position context decodes two-frame windows (search).
- `every_segment_takes_time` overstates it: a word at 100..100 is expected elsewhere, and an opening at or past the end is
  clamped. Consumers should know that zero-length segments exist (search).
- `Segment::no_speech_prob` says that a window's segments share the score. After recovery they keep their halves' scores,
  and the report does not say where the split was (search).
- `a_full_context_planned_window_cannot_hear_the_later_audio` shows only that later rows are excluded. The edge rows on
  both sides of a cut still read about 200 samples across it (encoder, search).
