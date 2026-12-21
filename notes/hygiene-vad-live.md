# Hygiene: rost-vad, rost-onnx and rost-live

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

Filed from the hygiene hunt. This file covers `crates/rost-vad`, `crates/rost-onnx` and `crates/rost-live`, and the values the library crates share with the binary. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## VL-001 - The sample rate, the VAD frame, and seconds from samples are spelled everywhere

- Named constants: `audio::SAMPLE_RATE` (`u32`, private) in `src/audio.rs`,
  `rost_vad::SAMPLE_RATE` and `rost_whisper::SAMPLE_RATE` (both `usize`).
  `rost-live` imports the rost-vad one and `rost-bench`'s `wav.rs` the
  rost-whisper one, so one 16 kHz WAV path reads two owners.
- Bare `16_000`/`16000`/`16000.0` in `src/main.rs` (eight times across the
  probes and the WAV reader's `sample_rate != 16_000` check), `src/pipeline.rs`,
  `src/stt.rs` (`is_impossibly_long` writes `letters * 16_000` although the file
  imports `rost_whisper::SAMPLE_RATE`, plus four times in tests),
  `src/vad.rs` (`synthetic_probe`), `src/enroll.rs`, `src/pulse/tests.rs`, and
  `rost-bench/src/live.rs` (`const RATE: f64 = 16_000.0`).
- Seconds from samples, `x as f32 / 16_000.0`, is written by hand about ten
  times (six in `main.rs`, plus `pipeline.rs` and `enroll.rs`).
- The VAD frame: `run_probe_vad` writes `i as f32 * 512.0 / 16_000.0` twice,
  although `rost_vad::FRAME_SAMPLES` exists. `rost-bench/src/live.rs` advances
  the unclocked replay by a literal `0.032`, while the clocked replay in the same
  file uses `FRAME_SAMPLES`. `rost_vad`'s `lib.rs` defines `SAMPLE_RATE`,
  `FRAME_SAMPLES = 512` and `FRAME_MS = 32` as three independent literals. Prose
  restates the frame in other units: `attempt.rs` `MAX_GAP` ("0.32 s"),
  `cut.rs` `MIN_PAUSE` ("96 ms"), `clip.rs`, the `rost-vad` crate doc ("32 ms"),
  `boundary.rs` `MIN_WORD_GAP` ("320ms"), the `rost-live` doc (256 ms against
  `8 * FRAME_SAMPLES` in `preview.rs`).
- `rost-wake` assumes 16 kHz (HOP 80 ms, stride 160) without a constant saying
  so, and `WakeWords::process` accepts any slice.

None of these has diverged yet. If capture changed rate, the WAV reader would
still demand 16 kHz and the probes would print wrong times. If `rost-vad` ever
reported 256-sample frames, the probe's times would silently be off by 2x. The
duplication between the two library crates is forced, because they may not
depend on each other. What keeps those copies in step is meant to be a
`const _: () = assert!(rost_vad::SAMPLE_RATE == rost_whisper::SAMPLE_RATE)` in
each consumer that sees both (the app and `rost-live`), with the app's
`audio.rs` copy deleted. Suggested fixes: one app-level constant plus a
`seconds(samples)` helper; `FRAME_MS` derived from the other two or asserted;
`Silero::probabilities` returning times so callers have nothing to multiply;
prose reworded into frames. A `Samples`/`Seconds` newtype or an `Audio16k(&[f32])`
type was suggested by several hunters to make the rate explicit across crate
boundaries. Enforcement: the const asserts, plus a brokkr text rule that rejects
`16000`/`16_000`/`0.032` outside the defining files. (app-host 1.1, 1.2, 1.3;
app-pipeline 1.1, 1.6; wake 1, 11; vad-onnx 1.1, 1.2; live 1.6, 1.7, 11;
bench-tooling 1.6)

## VL-006 - rost-live's piece and preview policy are private consts, partly unnamed, and the bench cannot sweep them

- `boundary.rs`: `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP` (a raw 10
  with "320ms" in prose, unlike its neighbours, which are written as
  `seconds * SAMPLE_RATE / FRAME_SAMPLES`), `MAX_WORD_FRAMES`.
- `preview.rs`: `PREFER` (6 s), `ROLL` (8 s) and `LIMIT` (10 s) are named. The
  3-frame pause test, the 10-frame lead-in (`first - 10`), the 4-frame minimum
  job (`4 * FRAME_SAMPLES`) and the 8-frame hold for agreement are not.
- `lib.rs` `prepare`: `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES` is a 2 s
  head start before a forced cut. It equals `MAX_WORD_FRAMES` by coincidence and
  means something else (call it `CUT_HEAD_START`).
- `job.rs` `preview_options` overrides the caller's search, timestamps, fallback
  and audio context with greedy search, no timestamps, no fallback and
  `Fit { margin: 100, minimum: 0 }`.

Only `Threshold` is injected, through `Live::new`. A second program that wants
beam previews or a smaller margin has to fork the crate. `brokkr bench live`
measures exactly the latency and revisions these knobs trade, but cannot sweep
them. The lead-in subtraction cannot underflow only because
`ROLL / FRAME_SAMPLES` (250) is above 10. Lowering `ROLL` or making the lead-in a
tunable would underflow it (a panic in debug, a wrap in release). Suggested: a
`LiveOptions` (piece policy plus preview policy) with documented units, passed
to `Live::new`, and bench flags or a TOML for it. `PIECE_FRAMES` and
`MIN_PIECE_FRAMES` may stay fixed, since they define the rule røst types by. Use
`first.saturating_sub(LEAD_IN)`, or a const assert `LEAD_IN < ROLL / FRAME_SAMPLES`.
Enforcement: the struct, the const assert. (live 1.4, 1.7, 2.1, 2.2, 2.3)

## VL-009 - Verify whole-clip API usage

Confirm whether the second program calls `speech_ranges`, uses `ClipOptions`
or calls `Silero::speech` before changing the whole-clip API.

## VL-010 - rost-live leaves the job-completion protocol to every caller, and its second final-text path is untested against the first

The contract: run the job; on `Ok` call `apply`; on `Cancelled` with
`job.cancelled()` call `abandon`; on other errors, decide. It is written out in
the bench's `Replay::complete`, partly in `rost_live::transcribe` (which returns
the first `Err`, including `Cancelled`, and never calls `abandon`), and
presumably again in the second program. `apply` and `abandon` silently ignore a
job that matches nothing. `Pending` and `Job` use `Ordering::Relaxed` on the
cancel flag, which is fine for a hint, since correctness rests on the
`Arc::ptr_eq` check in `apply`. `rost_live::transcribe` runs jobs in order with
no previews, while `Live` driven live can take its final text from a candidate
job prepared earlier. The crate claims both give identical text, and nothing
tests that a candidate-sourced final equals `transcribe` for the same audio and
detector. The bench's `--json` checks only that passes agree. Cut placement is
chosen at three sites that share `cut_point` but pick "earliest" and the window
ad hoc: `Boundary::proposed_cut` (earliest `MIN_PIECE_FRAMES`), `preview.rs`
(`ROLL / FRAME_SAMPLES`) and `rost-vad/src/clip.rs`. `push` accepts any
`&[f32]` with no rate parameter, so audio at the wrong rate gives a wrong answer
silently.

Items with no caller in the repo: `with_submit_word` and `end_before_submit`
(tests only; `end_before_submit` works without `with_submit_word`, whose flag
changes only the head start in `prepare`, so the builder is an optimisation
switch, not the mode its name suggests); the `pub use` of `MIN_PIECE_FRAMES`
(the binary gets it through the path include); `Snapshot::received` and
`Job::samples`. They may serve the second program, which this repo cannot
confirm. The bench's human output compares the live text with one
`engine.transcribe` of the whole recording and prints "differs from", which for
recordings over 28 s must differ by contract, and the output does not say so.

Suggested: `Live::finish(job, Result<Transcript>) -> Result<()>` owning the
decision, with `Job` consumed by value so it cannot be applied twice, or both
applied and abandoned; a test that a candidate-sourced final equals
`transcribe`; a rate checked at `Live::new`, or a 16 kHz mono buffer type.
Enforcement: the single entry point. (live 4.4, 5.1, 5.2, 7.2, 10.1 to 10.4, 11,
lateral)

## VL-131 - Silero::speech documents a return value it cannot produce

The rustdoc in `crates/rost-vad/src/silero.rs` says `None` means nobody
spoke. The method returns `Result<Vec<Range<usize>>>` and
`speech_ranges` returns an empty vector for a clip without speech.
Describe the empty vector in the method's rustdoc.
