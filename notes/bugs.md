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

## BUG-050 - Ctrl+C during a successful microphone reopen can wait for first audio

`run_main_loop` in `src/main.rs` calls `recv` before checking shutdown. If
Ctrl+C arrives inside a successful `audio_stream.reopen()`, the loop starts
another blocking receive with shutdown already set. Unparking the main
thread does not complete a channel receive. A silent server can add the
five-second first audio timeout to shutdown. Check shutdown before entering
the next receive as well as after it. Exercise a successful reopen with
shutdown requested before it returns and no first packet.

## BUG-090 - The live benchmark repeats the VAD path on read errors

`crates/rost-bench/src/live.rs` adds the Silero path to every load error.
`rost_vad::Error::Io` already names that path, so a missing or unreadable
file reports it twice. Add path context only to errors that lack it.

## BUG-100 - A blank rolling preview can age visible text from newer audio

In `crates/rost-live/src/preview.rs`, rolling into a new window keeps the
previous words in `prefix`. If the new transcript is empty, `visible_end`
still advances to the end of the new window. `Preview::shown` reports that
end for the older, still-visible prefix. The benchmark therefore ages those
words from audio that produced no text. Keep the end of the visible prefix
separately from the end used to track preview coverage.

## BUG-115 - A WAV dump write failure leaves the header at zero samples

When a dump write fails, `src/audio.rs` discards the buffer and removes the
writer. The drop path then skips header finalization, even if earlier PCM
already reached the file. Preserve the complete samples already written
where possible, and truncate any incomplete sample before rewriting the
header.
