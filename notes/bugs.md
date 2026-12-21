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

## BUG-001 - A new wake word discards the previous dictation before it is typed

`Session::handle(Started)` in `src/main.rs` calls `interrupt()`, and that makes
every job of the previous dictation stale. If the user finishes a long dictation
and says the wake word again before the worker has transcribed and typed it (a
28 s piece on medium can take seconds), the earlier dictation is cancelled
mid-transcription and never typed. The only trace is a debug line ("Interrupted
while transcribing" or "Skipping audio of an interrupted dictation"). The `Job`
doc ("Once another interrupt has come, the job is stale") agrees with the code,
but a finished dictation is not one the user cancelled. Ctrl+C likewise cancels
a finished dictation that is still being typed, and the process may exit with
`ydotool` running. That part is probably acceptable, but it is undocumented.
Fix suggested: a cancel token per dictation, created on `Started` and carried
by its jobs, so starting a new dictation does not cancel one that has finished
(see APP-008 in `notes/hygiene-app.md`). Enforce with a worker test once the worker
can be tested. (app-pipeline 13.1, 13.2)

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

## BUG-004 - Enrollment calibrates its threshold on a different measure than detection uses

`enroll.rs` calibrates the threshold as the worst DTW distance between one whole
take and another, plus 0.05 (capped at 2.0). `detect.rs` takes the minimum over
every suffix length from `min_len - 3` to `max_len + 3` of a sliding window. A
minimum over many candidate windows is systematically lower than the single
comparison the threshold was measured on, so in use the saved threshold is
looser than calibrated, which means more false accepts. Fix: one function for
both calibration and matching. Enforce with a test that calibrates from takes
and then detects held-out takes with the same code. (wake, "the big one")

## BUG-005 - `enroll --name` is used as a path component unvalidated

`--name ../../x` writes outside `enrollments/`, and `--name a/b` creates
subdirectories. A refusal is owed. Fix: a `WordName` newtype that parses
`[a-z0-9_-]+`. (wake 4)

## BUG-006 - `enroll` loses takes silently, never stops the stream on error, and can loop forever

- A take with zero embeddings prints a warning and `continue`s. That is very
  possible for a short word, because the extractor is reset before each take
  and needs about 0.83 s of audio. So fewer takes are kept than were requested.
  If fewer than two survive, `from_arrays` fails only after all recording is
  done, and every take is lost. The warning text also gives the wrong cause.
  Fix: retry the take, as for no speech, or keep audio history across takes.
- `enroll::run` calls `audio_stream.stop()` only on success. Errors from the
  stdin read, the recording or the save skip it, and `detect::run` has no exit
  path except an error. Cleanup should be `Drop`.
- The outer loop retries "No speech detected" forever. With a dead microphone
  that gives silence, enrollment spins and keeps printing.

Enforce with a test over `record` with a fake audio source. That needs an
injection point, since `record` takes a concrete `AudioStream` today. (wake 4, 8)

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

## BUG-009 - A `WavDump` write failure leaves data and header out of step, silently

On a failed write, `WavDump::write_samples` returns early without updating
`samples_written`. Later calls keep writing after the partial chunk, so the data
and the count disagree from then on. Errors are never reported. The
`is_err() { return }` pattern escapes the `let_underscore_must_use` lint. Fix:
on the first failure, log once and disable the dump. (app-host 4.3, 3.6)

## BUG-010 - `read_wav_pcm16_mono_16k` accepts a file with no data chunk

It returns an empty vec, and `run_probe_vad` then divides by zero for
`global_rms`, printing NaN. A missing `fmt ` chunk is caught only because
channels defaults to 0, and the message, "Expected mono, got 0 channels",
misleads. It also truncates a cut-off chunk silently (`.min(bytes.len())`),
accepts `data` before `fmt ` and accepts zero samples, all of which
`rost-bench`'s `wav.rs` refuses (see APP-012). Fix: track "seen fmt" and "seen
data" explicitly. Enforce with a test. (app-host 4.5, bench-tooling 1.10)

## BUG-011 - The wake sound warns about ambiguous devices on every wake, and plays where nothing vetted

`playback::play` calls `choose_device` on every sound with `previous = None`.
When `output_device` is ambiguous, the "Several devices match" warning is logged
on every wake word, forever, from the `wake-sound` thread. The capture path
avoids this by passing `previous`. `AudioPlayer::new` resolves the sink only to
validate it, then throws the result away, so if devices change in between, the
sound goes to a sink `new` never checked. Fix: resolve once in
`AudioPlayer::new`, keep the name, and pass it as `previous`. (app-host 3.5, 5.2)

## BUG-012 - A failed speculative recovery retry fails the whole transcription

In `rost-whisper`'s `engine.rs`, `recovery::retry` propagates errors from the
paired decode with `?`. A failure other than cancellation in the speculative
retry, for example the NaN error from `rules::not_numbers()`, therefore fails
the whole transcription, although the original window already decoded fine.
Fix: propagate `Err(Cancelled)`, keep the original on any other error, and
count it in `Work`. Enforce with a test whose scripted decode fails.
(whisper-engine 4.1)

## BUG-013 - `Search::Beam { width }` has no upper bound

`validate` refuses 0 but accepts any width. `Pass::stream` passes it as
`max_beams` to `Decoder::new`, which sizes a cache of
`max_beams * text_context * layers * state`. A width in the thousands allocates
gigabytes, so a value the caller controls aborts the process. The app is
limited by `NonZero<u8>`, but rost-live's second program and other library
callers are not. Relatedly, `Session::new` asserts
`(1..=model.max_beams()).contains(&width)`, and `decode_window` is `pub`, so an
external `TokenModel` with fewer beams panics instead of getting
`Error::Options`. Fix: refuse widths above a named limit in `validate`
(whisper.cpp caps at 8). Enforce with a case in
`impossible_options_are_refused`. (whisper-engine 2.6, 4.2)

## BUG-014 - `rost-vad` reports a diverged network as bad audio

`Stream::push` returns `Error::Audio` for samples outside +-100 or NaN, and
`Network::run` returns the same variant when the network's state becomes
non-finite on in-range input. The Display text, "the audio has samples that are
not finite or far too large", is false in the second case. The endpointer turns
both into `End::Fault`, so the operator cannot tell which. Fix: a separate
variant (`Error::Diverged`). (vad-onnx 4.3)

## BUG-015 - The VAD load error names the model path twice

`rost_vad::Error::Io` carries the path and `Error::Model` does not. `src/vad.rs`
wraps with `with_context("Cannot use {model_path} ...")`, and `rost-bench`'s
`score.rs` with `"cannot load {}"`. So an Io error reads "Cannot use X ...:
cannot read X: ...". The hunter calls this a fact, not a prediction. The same
refusal also points at "README.md has the download command" when the file is
present but the working directory is wrong (see APP-001). Fix: the path either
always goes in the error or never does. (vad-onnx 4.2, 11.1)

## BUG-016 - The endpointer's silence limit is also its fault limit

`Endpointer` uses `silence_limit` both for silence after speech and for
consecutive failed frames (`unknown >= silence_limit` gives `Fault`). A user who
raises `silence_duration_ms` to 10 s also makes the detector tolerate 10 s of
failures. One knob has two meanings. (vad-onnx lateral)

## BUG-017 - `live.lua` fails the run when the live bench has fewer than two updates

In `live.rs`, `json_report` reports `micros(f64::NAN)` for `first_update_us`
when nothing updates while speech is going on, for
`gap_median_us`/`gap_max_us` with fewer than two updates, and for `age_*` when
none are finite. `serde_json` writes these as `null`. `live.lua` requires every
`PASS_FIELDS` entry to be non-nil, and a decoded null is very likely nil. So a
short recording, a large `--slowdown` or a slow host such as kdbrain fails with
"the harness reported no gap_median_us" instead of recording the fact, and the
message blames the harness. Fix: make these fields `Option`, store absent
explicitly, and let the Lua accept null for them. Enforce with a Lua test on a
replay with zero or one update. (bench-tooling 3.2)

## BUG-018 - `rost-bench score` skips a missing clip and scores better for it

A clip in `fasit.json` whose WAV is missing prints `Missing clip: NAME` to
stdout among the results and is left out of the total. A typo or a fixture that
was not regenerated silently improves the score, with fewer words to get wrong.
Only the clip count on the total line hints at it. Fix: fail by default, with
`--allow-missing` if partial checkouts are a real use. (bench-tooling 4.1, 3.3)

## BUG-019 - `score` prints `fasit.json`'s language and then ignores it

`score.rs` deserialises `Key.language` and prints it, then transcribes with
`Language::NORWEGIAN` regardless. A key file for another language would print
its language and be scored as Norwegian. Either use the field or drop it.
(bench-tooling 10.1)

## BUG-020 - The two live replays measure the age of shown text differently

In the unclocked replay, `shown` starts at `0.0`, keeps its value across updates
that change nothing, and after a commit takes the `max` of the piece ends. In
the clocked replay it is `NaN` while the committed text is empty, and otherwise
the end of the `last()` piece. So `age_*` differs between `live` and
`live-clock` for the same screen state, although the two are documented as
having "the same metrics". Fix: one `observe` that both replays use. Enforce
with a unit test that feeds one snapshot sequence through both.
(bench-tooling 5.3)

## BUG-021 - The stored `threads` field means requested in one bench and actual in the others

`transcribe` reports `"threads": args.threads`, the count that was asked for.
`encode` and `live` report `compute.threads()`, the count the engine actually
runs. `brokkr results` compares records across benches under the same field
name. Fix: report both, or always the engine's value for rost.
(bench-tooling 1.5)

## BUG-022 - `score --live --margin` changes only the final decodes

`score --live` builds `rost_live::transcribe` with `score::options`, whose margin
comes from `--margin`, but `rost-live`'s `preview_options` in `job.rs`
hard-codes `margin: 100` whatever the caller passes. If that is intended it is
undocumented. If not, `preview_options` should keep the caller's
`audio_context`. (bench-tooling lateral, live 2.3)

## BUG-023 - `detect` accepts an enrollment with no templates

`detect.rs` uses `min().unwrap_or(1)`, and an enrollment file with zero
templates runs `best_match_distance(query, &[])` on every frame, which
presumably returns infinity, so nothing can ever be detected, with no word said
about it. Fix: refuse to start with "no templates in {path}". (app-pipeline 4.4)

## BUG-024 - `remove_repetition_loops` collapses whitespace even when it removes nothing

`remove_repetition_loops` in `src/stt.rs` rebuilds any text of six or more
words with `join(" ")`, so newlines and double spaces from whisper are collapsed
even when no loop was found. Returning `text.to_string()` when nothing was
removed would make it exact. (app-pipeline 4.5)
