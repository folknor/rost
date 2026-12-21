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

## BUG-002 - Enrollment files do not identify the models that produced them

An enrollment can be recorded with one mel or embedding weight set and used
with another. The format version tracks extractor code. The architecture
checks in `rost-wake::file::fixed` deliberately blank the weights before
hashing, so those checks cannot identify a particular weight set. Record
identities that cover the weights and decide how to handle existing
enrollments without those identities.

## BUG-022 - `score --live --margin` changes only the final decodes

`score --live` builds `rost_live::transcribe` with `score::options`, whose margin
comes from `--margin`, but `rost-live`'s `preview_options` in `job.rs`
hard-codes `margin: 100` whatever the caller passes. If that is intended it is
undocumented. If not, `preview_options` should keep the caller's
`audio_context`. (bench-tooling lateral, live 2.3)

## BUG-115 - A WAV dump write failure leaves the header at zero samples

When a dump write fails, `src/audio.rs` discards the buffer and removes the
writer. The drop path then skips header finalization, even if earlier PCM
already reached the file. Preserve the complete samples already written
where possible, and truncate any incomplete sample before rewriting the
header.
