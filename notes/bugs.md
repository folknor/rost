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

The entries from BUG-101 on were filed from the design hunt (scopes
whisper-kernels, whisper-model, vad, wake-listen, live, cli-io, cli-app, bench),
whose structural findings are in `notes/structural.md` and `notes/consolidations.md`.
Each entry names the scope reports it came from, in parentheses. Unverified:
hunters read the code and did not run it.

## BUG-101 - A dictation whose every piece failed types nothing, while live-test shows `[...]`

Two owners decide how piece texts and failures become the typed text.
`roest-cli/src/pipeline.rs` `join` with its `GAP_MARK = "[...]"` joins per-piece
texts with spaces and marks failed pieces, but returns `""` when no piece has
non-empty text, even when pieces failed. `roest::live` `Snapshot::committed_with`
plus `TextState::snapshot` puts a mark in every gap even when the committed text
is empty (the library test asserts `snapshot("", &[0, 0]).committed_with("_") ==
"_ _"`). `live_test.rs` has its own second copy of `GAP_MARK` and calls
`committed_with`. So for a one-piece dictation whose final fails, live-test
prints `[...]` as "the text røst types", and røst types nothing. The
transcription path differs too: røst runs `Cleaner::transcribe` per piece audio
through `engine.transcribe`, live-test runs `Cleaner::final_text` on a
`live::Job` through `transcribe_mel` over the incremental `Spectrogram`, and
nothing holds those to the same text. The pairwise test in
`live/listener/tests.rs` (`final_ranges` vs `live_ranges`) checks only piece
ranges, not text, gaps, failure policy or the mel path.

Suggested owner: one `render(&[PieceText], mark) -> String` in `roest::live` (or
a small `roest::dictation` module), with `PieceText = Text(String) | Failed`
replacing `Snapshot.gaps: Vec<usize>` byte offsets, used by both the pipeline
worker and the live listener, and one library `GAP_MARK`. Both hunters would
rather remove the program's copy entirely by running røst on `LiveListener`
(see STR-040). (live D1, T10; cli-app 2.1, lateral)

## BUG-102 - Enrollment aborts on one VAD frame error and discards a take that dictation would keep

`roest-cli/src/enroll.rs` `record` calls `speech_probability(frame)?` inside
`endpointer.push(Some(...))`, so one NaN or clipped frame (above `MAX_SAMPLE`)
from the microphone aborts the whole enrollment. The listener treats the same
error as an unknown frame, which `Endpointer` was designed to tolerate up to
`FAULT_LIMIT`. Enrollment also keeps a take only on `Some(End::Silence |
End::Limit) if endpointer.qualified()`, while `listen::listener::record` keeps a
`Fault` end when `has_speech()`, so a fault after qualified speech keeps the
dictation but discards the enrollment sample. Whether `qualified()` and
`has_speech()` mean the same thing is not enforced, and enrollment hand-rolls a
frame loop over `Endpointer` plus `FrameBuffer` that `Recording` already owns.

Suggested: `Endpointer` returns a decided `Outcome { Keep(EndKind),
Discard(EndKind) }` so no caller combines `End` with `qualified()` itself;
enrollment feeds `None` on a frame error, or runs on `Recording`. (vad 2.4,
lateral; cli-app 2.3, 3.5)

## BUG-103 - An error after a held, above-threshold score gives the same word a second rise

`RisingEdge` owns "was this word heard", and "a high first score counts as a
rise". Three other sites reset it: `Detector::reset` on a classifier error,
`WakeWords::reset_classifiers` on a front-end error, and `WakeWords::reset` on
lost audio. A transient inference error in the middle of a held score therefore
produces a second rise for one utterance, which during a dictation could be a
second submit or cancel. The window is reset too, so the next score arrives only
after it refills (about 1.3 s), which hides this most of the time. Nothing
states the policy. Decide once whether the first score after an error-reset
counts as a rise (probably not for submit and cancel during a recording).

Related, suspected: when a classifier has a verifier, `score >= threshold` runs
the verifier and returns its score, so the score `RisingEdge` sees jumps between
two networks as the first crosses its cutoff, and a rise can come from the
switch alone. Worth a test with a verifier at the edge. (wake-listen 2.8, other)

## BUG-104 - `AudioError::Open` prints its message twice

`AudioError::Open(e)` displays as the inner error's `Display`, and its `source()`
returns `SharedError::source()`, which is the inner error itself, so `{e:#}`
prints the top message twice ("No device matches ..: No device matches .."). Also
`NotFound` is nested inside `Open` (created by `choose_device` inside
`Capture::start`, then wrapped), which works for `lib.rs::reopen_cause` only
because its chain walk passes through. Suggested: a test that pins the rendered
message, and the typed outcome of STR-049. (cli-io 1.5)

## BUG-105 - Sound server discovery failure, and a missing cookie, are cached for the life of the process

`pulse.rs` `SERVER: LazyLock<Result<Server, SharedError>>` caches discovery,
including the cookie bytes and the failure. If `PULSE_COOKIE` points at a file
that does not exist yet at startup (server not started), the error is cached and
`reopen_until_shutdown` retries forever against it. If no cookie file exists at
startup, a zero cookie is cached even if the server writes one later. Socket
paths are cheap to recompute: run discovery per `open`, or cache only success.
(cli-io 3.2)

## BUG-106 - The wake sound's sink is resolved once at startup and never again

`AudioPlayer::new` resolves the sink once with `previous = None` and stores the
name, and `play` asks the server not to move a named stream. Capture re-resolves
on every reopen, with stickiness. So if a headset is plugged in later, or the
sink name changes after a server restart, the wake sound goes to the stale name
for good. The two halves answer "when is the device resolved" differently; see
CON-037 for the shared owner. (cli-io 2.2)

## BUG-107 - A failed reaper spawn makes every later dictation fail with a message that says "yet"

`Reaper::failed` in `ydotool.rs` is permanent: once spawning the reaper thread
fails, every later dictation fails with "Previous ydotool process could not be
reaped yet", for a state that never clears. Suggested: a typed
`TypeError::Stuck` with an honest message, or a retry of the reaper join.
(cli-io 3.4)

## BUG-108 - `pulse::bytes_in` divides the rate before multiplying

`bytes_in` computes `rate / 1000 * ms * 4`. At 22050 Hz (the shipped tone files)
the prebuffer is computed for 22 kHz, and at rates below 1000 it is zero.
Harmless today. Multiply first, in `u64`. Its private `const BYTES: u32 = 4` is a
second copy of `BYTES_PER_SAMPLE` (see APP-007). (cli-io 1.2, 2.4)

## BUG-109 - `probe-vad` on an empty WAV reports NaN RMS

`run_probe_vad` guards the average against an empty recording but not
`global_rms`, which comes out as 0/0. (cli-app lateral)

## BUG-110 - The subcommand config structs accept typos that `rost` refuses

The main `Config` is `deny_unknown_fields`. The per-subcommand structs
(`EnrollmentVadConfig`, `EmbeddingConfig`, `WakeConfig`, `DictationProbeConfig`)
are not, so a typo in `[vad]` is rejected by `rost` and accepted by `rost
enroll`. See CON-050 for the duplicated section shapes behind it. (cli-app 2.9)

## BUG-111 - The live benches measure raw text through a different cutter than røst

`rost-bench/src/live.rs` runs every job with `Job::run` and hands it back with
`Live::apply(&job, &transcript)`, which passes the model's text "repetitions and
all". live-test and the product run finals through `filter::Cleaner::final_text`
and previews through `filter::preview_text`, then `apply_final` and
`apply_preview` (since 792846c). So the final-text digest (the verdict) is of
unfiltered text and a cleaner change never moves it; `withdrawals`,
`words_erased`, `max_erased` and `revisions` count churn the user never sees; and
the cleaner's `TooLong` full-context retry is never timed, so
`final_after_end_us` and `busy_us` miss the most expensive path. `score --live
--clean` goes through `transcribe_clean`, so scoring and timing look at two
pipelines without saying so.

The replay also goes through standalone `Live`, which cuts on the next whole
frame, while røst's `LiveListener` cuts where the listener does, so pieces and
final text can differ from røst's on the same audio, and nothing benches the
listener path (wake, endpoint, live text). And the human output compares the
piece-joined replay text with one whole-recording `engine.transcribe(...).text()`,
which differs by construction (context per window, join rule), so "differs
from" is the normal output. Suggested: the bench owns no job loop (CON-022); until
then, use `Cleaner` and `preview_text` as live-test does. (bench 1.1, 1.2, 1.6;
live lateral)

## BUG-112 - The whisper.cpp comparison silently drops most of the options

`transcribe.rs::whisper_cpp` maps a `TranscribeOptions` by reading `search`,
`language`, `suppress_non_speech` and whether `fallback_temperatures` is empty.
It ignores `timestamps`, `recover_missed_speech`, `thresholds`, `max_tokens`,
`stop_on_repetition` and the actual temperature ladder (whisper.cpp uses its own
increment); `prompt` is guarded by a separate `ensure!`. If `policy::options`
changes any of these, whisper.cpp quietly runs a different configuration and
the engine comparison stops being fair. `Search::Beam { width: 1 }` maps to
`BeamSearch { beam_size: 1 }`, which is not the engine's `Greedy`. Suggested: an
exhaustive destructure of `TranscribeOptions` in a dedicated `whisper_cpp.rs`,
as `main.rs::work` already does, where every field is mapped, asserted at its
default, or refused with a typed error. (bench 1.3, 2.1)

## BUG-113 - A live job's cancel flag turns true when it completes normally

`Pending(Arc<AtomicBool>, Range)` is both the job's identity and its cancel
flag, and its `Drop` sets "cancelled". So `job.cancelled()` turns true on normal
completion, not only on revocation: "no longer wanted" and "done" are one bit.
The bench's `Err(Cancelled) if job.cancelled()` is correct only because the
order suits it, and a worker that checks `cancelled()` after finishing, to log or
count, would misreport. Also live-test calls `fail_final` on a final that ended
`Cancelled` because `Live` revoked it, harmless only because the revoked pending
no longer matches. Suggested: carry `(DictationId, generation)` and a separate
cancel token. (live T7, lateral)

## BUG-114 - `probe-wakeword` hides the inference failures the main loop warns about

`run_probe_wakeword` discards `WakeFaults` (its comment: "The probe never logged
the failure totals of a window"), so a probe run hides classifier and front-end
failures that the live main loop reports. (cli-app lateral)

## BUG-115 - The bench's kernel noise comment states a PCM reference that is false here

`rost-bench/src/kernel.rs::noise` says "Reference PCM uses a signed 16-bit scale:
-32768 maps to -1.0" and divides by 32768, while `roest::wav::PCM_FULL_SCALE` is
`i16::MAX` (32767). The noise is synthetic, and changing the divisor would rename
every frozen kernel case, so fix the comment, not the arithmetic. See CON-052.
(bench 1.5)
