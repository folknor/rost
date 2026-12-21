# Bugs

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

Filed from the hygiene hunt (scopes app-host, app-pipeline, wake, whisper-engine,
whisper-kernels, vad-onnx, live, bench-tooling). The hygiene findings are in
`notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md`
and `notes/hygiene-bench.md`. Unverified: hunters read the code and did not run it.

## BUG-175 - AudioContext::positions panics for a zero full context

In `rost-whisper/src/options.rs`, calling the public `positions` with
`full = 0` makes `Fit` call `clamp(1, 0)`, which panics. `Full` returns
zero and `Positions` returns an options error. Loaded models cannot have
this size because the loader checks it, but the public helper accepts a
caller-supplied size without stating a precondition. Reject zero consistently
before fitting, or require a nonzero context in the signature.
