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

## BUG-003 - A manifest cutoff silently overrides the configured wake threshold

`WakeWordConfig.threshold` is documented as a fallback. A user who sets
`threshold = 0.7` for a word whose classifier ships a `.json` sidecar with
`probability_cutoff` gets the manifest value, with no warning. Only the info
line "Wake word detector loaded" reveals it. The sidecar convention, which
derives the `.json` path from the `.onnx` path by `with_extension("json")`, is
not mentioned in the config docs or the README either. Fix: let the config win
when set (`Option<f32>`), or warn when both exist and differ. Enforce with the
`Option` type plus a test. (wake 2)

## BUG-015 - The VAD load error names the model path twice

`rost_vad::Error::Io` carries the path and `Error::Model` does not. `src/vad.rs`
wraps with `with_context("Cannot use {model_path} ...")`, and `rost-bench`'s
`score.rs` with `"cannot load {}"`. So an Io error reads "Cannot use X ...:
cannot read X: ...". The hunter calls this a fact, not a prediction. The same
refusal also points at "README.md has the download command" when the file is
present but the working directory is wrong (see APP-001). Fix: the path either
always goes in the error or never does. (vad-onnx 4.2, 11.1)

## BUG-022 - `score --live --margin` changes only the final decodes

`score --live` builds `rost_live::transcribe` with `score::options`, whose margin
comes from `--margin`, but `rost-live`'s `preview_options` in `job.rs`
hard-codes `margin: 100` whatever the caller passes. If that is intended it is
undocumented. If not, `preview_options` should keep the caller's
`audio_context`. (bench-tooling lateral, live 2.3)

## BUG-045 - Long WAV dumps outgrow the RIFF size fields

`WavDump::write_samples` keeps accepting PCM after the largest data chunk
that a RIFF WAV can represent. `wav_header` saturates its 32-bit sizes and
eventually advertises a size smaller than the payload. At 16 kHz mono
PCM-16, an always-on dump reaches this boundary after about 37 hours.
Stop at the largest whole sample that fits both RIFF size fields, or
choose a format that represents larger recordings.

## BUG-035 - Live benchmark age can use the end of a cut that has no visible text

The benchmarks share a screen observer. With committed text and no tentative
text, it uses the greatest end from Live::pieces(). That iterator includes
cuts whose text is pending or empty. The benchmark can then attribute older
visible text to newer audio. Expose the source range of the newest visible
committed text from rost-live so both benchmarks can age that text directly.

## BUG-050 - Ctrl+C during a successful microphone reopen can wait for first audio

`run_main_loop` in `src/main.rs` calls `recv` before checking shutdown. If
Ctrl+C arrives inside a successful `audio_stream.reopen()`, the loop starts
another blocking receive with shutdown already set. Unparking the main
thread does not complete a channel receive. A silent server can add the
five-second first audio timeout to shutdown. Check shutdown before entering
the next receive as well as after it. Exercise a successful reopen with
shutdown requested before it returns and no first packet.

## BUG-085 - The PCM-16 reader ignores the RIFF container length

The reader shared by the app and benchmarks walks the entire file after the
RIFF header. It can accept a data chunk outside the declared RIFF container,
and a file cut off after a complete data chunk can pass even when the RIFF
size claims more bytes. Bound chunk traversal by the declared size and update
the test fixtures that currently use a placeholder RIFF length.
