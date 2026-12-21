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

## BUG-002 - `enroll` and `detect` ignore `config.wake_word.models_dir`

`./models/wake_word` is spelled in `config::default_models_dir` and again as the
`--models-dir` clap default on both `Enroll` and `Detect` in `src/main.rs`.
`enroll` and `detect` load the config, for audio and VAD, but never read
`wake_word.models_dir`. A user who moves the models and edits `config.toml`
gets a working daemon and failing `enroll`/`detect`. Worse, they can enroll
against one mel/embedding pair and detect live with another, and
`ENROLLMENT_FORMAT_VERSION` does not catch that, because it versions code, not
files. Fix: make the flag an `Option<PathBuf>` that falls back to the config
value. The wake hunter also suggests storing the mel and embedding fingerprints
(already computed by `rost-wake`'s `file::fixed`) in the enrollment file and
refusing a mismatch. Enforce with a test that `Cli` with no flag resolves to the
config value. Reported by three scopes. (app-host 1.8, app-pipeline 1.5, wake 1)

## BUG-003 - A manifest cutoff silently overrides the configured wake threshold

`WakeWordConfig.threshold` is documented as a fallback. A user who sets
`threshold = 0.7` for a word whose classifier ships a `.json` sidecar with
`probability_cutoff` gets the manifest value, with no warning. Only the info
line "Wake word detector loaded" reveals it. The sidecar convention, which
derives the `.json` path from the `.onnx` path by `with_extension("json")`, is
not mentioned in the config docs or the README either. Fix: let the config win
when set (`Option<f32>`), or warn when both exist and differ. Enforce with the
`Option` type plus a test. (wake 2)

## BUG-007 - `ROST_DUMP_WAV` also makes `enroll` and `detect` dump, overwriting the file

`ROST_DUMP_WAV` is read inside `AudioStream::start`, so every command that opens
the microphone, `enroll` and `detect` included, writes to (and overwrites) the
same dump whenever the variable is set. That is probably not intended. Fix:
read it once at daemon startup and hand the dump to the stream. (app-host 2.3)

## BUG-008 - A second Ctrl+C leaves the dump WAV with a zero-length header

`set_ctrlc_handler` exits with `process::exit(130)` on the second Ctrl+C. That
skips `WavDump::drop`, so the header is never sized. AGENTS.md says the dump is
"sized correctly on graceful Ctrl+C shutdown", which is true only of the first
Ctrl+C. Nothing is logged on the second either. Enforce by adding
`std::process::exit` to clippy's `disallowed_methods`, with one allowed site.
(app-host 1.12, 3.4)

## BUG-010 - `read_wav_pcm16_mono_16k` accepts a file with no data chunk

It returns an empty vec, and `run_probe_vad` then divides by zero for
`global_rms`, printing NaN. A missing `fmt ` chunk is caught only because
channels defaults to 0, and the message, "Expected mono, got 0 channels",
misleads. It also truncates a cut-off chunk silently (`.min(bytes.len())`),
accepts `data` before `fmt ` and accepts zero samples, all of which
`rost-bench`'s `wav.rs` refuses (see APP-012). Fix: track "seen fmt" and "seen
data" explicitly. Enforce with a test. (app-host 4.5, bench-tooling 1.10)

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
