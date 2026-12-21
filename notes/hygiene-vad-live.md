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
- `transcribe::policy::preview_options` overrides the caller's search, timestamps, fallback
  and audio context with greedy search, no timestamps, no fallback and
  `Fit { margin: 100, minimum: 0 }`.

None of it is injected: `Dictation::start` takes a `Source`, the `Decoders` and
`Settings`, and the threshold comes with the source. A second program that wants
beam previews or a smaller margin has to fork the crate. `brokkr bench live`
measures exactly the latency and revisions these knobs trade, but cannot sweep
them. The lead-in subtraction cannot underflow only because
`ROLL / FRAME_SAMPLES` (250) is above 10. Lowering `ROLL` or making the lead-in a
tunable would underflow it (a panic in debug, a wrap in release). Suggested: a
`LiveOptions` (piece policy plus preview policy) with documented units, passed
in `Settings`, and bench flags or a TOML for it. `PIECE_FRAMES` and
`MIN_PIECE_FRAMES` may stay fixed, since they define the rule røst types by. Use
`first.saturating_sub(LEAD_IN)`, or a const assert `LEAD_IN < ROLL / FRAME_SAMPLES`.
Enforcement: the struct, the const assert. (live 1.4, 1.7, 2.1, 2.2, 2.3)

The design hunt (live T4, D10; vad 2.1) found the same constants from the unit
side: `preview.rs` writes durations in samples, then converts with `ROLL /
FRAME_SAMPLES` and `LIMIT / FRAME_SAMPLES` (312.5 truncated to 312) beside bare
`8 * FRAME_SAMPLES`, `4 * FRAME_SAMPLES`, `first - 10` and `through >= 3`, and
`preview_options` forces `policy::fit(policy::CONTEXT_MARGIN)` whatever the
final options are. The rounding is CON-002 and the margin's readers CON-008 in
`notes/consolidations.md`.

## VL-009 - Verify whole-clip API usage

Confirm whether the second program calls `speech_ranges`, uses `ClipOptions`
or calls `Silero::speech` before changing the whole-clip API.

## VL-010 - The driver's job completion keeps live-test's policy, which never retries a final

The dictation driver (`live/dictation.rs`, `Owner::complete`) now owns how a job
comes back, with live-test's policy as it was: a failed preview is retried, and
every failed final, a `Cancelled` from shutdown included, is `fail_final`, a gap.
`TextState`'s `RETRIES = 2` budget for interrupted finals is therefore never
used, and nothing tells a transient engine error from a permanent one. Decide
whether a final that fails once should run again before it leaves a gap.
`Pending` and `Job` use `Ordering::Relaxed` on the cancel flag, which is fine
for a hint, since correctness rests on the `Arc::ptr_eq` check in `apply_final`.

Cut placement is chosen at three sites that share `cut_point` but pick
"earliest" and the window ad hoc: `Boundary::proposed_cut` (earliest
`MIN_PIECE_FRAMES`), `preview.rs` (`ROLL / FRAME_SAMPLES`) and `vad/clip.rs`.
`Dictation::push` accepts any `&[f32]` with no rate, so audio at the wrong rate
gives a wrong answer silently: a rate checked at `Dictation::start`, or a 16 kHz
mono buffer type (CON-001). The job kind behind it is STR-018, the flag that
turns true on completion BUG-113. (live 4.4, 5.1, 7.2, 11; live T2, D2, S4)
