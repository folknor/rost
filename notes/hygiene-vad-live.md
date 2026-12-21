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

- `segmentation.rs` sets the piece limits, submit word gap and length,
  the 2 s head start for a speculative cut and the preview window. Preview
  rolls at a pause of at least 3 frames after 6 s or unconditionally after 8 s,
  covers at most 10 s, keeps 10 frames of lead-in after long silence and
  needs at least 4 frames of audio.
- `live/preview.rs` holds a guess for agreement for up to 8 frames.
- `transcribe::policy::preview_options` overrides the caller's search, timestamps, fallback
  and audio context with greedy search, no timestamps, no fallback and
  `Fit { margin: 100, minimum: 0 }`.

None of it is injected: `Dictation::start` takes a `Source`, the `Decoders` and
`Settings`, and the threshold comes with the source. A second program that wants
beam previews or a smaller margin has to fork the crate. `brokkr bench live`
measures exactly the latency and revisions these knobs trade, but cannot sweep
them. Consider passing
`LiveOptions` (piece policy plus preview policy) with documented units
in `Settings` and adding bench flags or a TOML for it. `PIECE_FRAMES` and
`MIN_PIECE_FRAMES` may stay fixed, since they define the rule røst types by.
(live 1.4, 1.7, 2.1, 2.2, 2.3)

The design hunt (live T4, D10; vad 2.1) also found that
`preview_options` forces `policy::fit(policy::CONTEXT_MARGIN)` whatever the
final options are.

## VL-009 - Verify whole-clip API usage

Confirm whether the second program calls `speech_ranges`, uses `ClipOptions`
or calls `Silero::speech` before changing the whole-clip API.

## VL-010 - Whether a failed final should run again

A failed preview can run again. A failed final of a cut piece leaves a gap
regardless of the cause. Decide whether a transient engine failure should
get another attempt before the piece is lost.

Cut placement is chosen at three sites that share `cut_point` but pick
"earliest" and the window ad hoc: `Boundary::proposed_cut` (earliest
`MIN_PIECE_FRAMES`), `Boundary::preview` (`ROLL`) and `vad/policy/clip.rs`.
`Dictation::push` accepts any `&[f32]` with no rate, so audio at the wrong rate
gives a wrong answer silently: a rate checked at `Dictation::start`, or a 16 kHz
mono buffer type (CON-001). (live 4.4, 5.1, 7.2, 11; live T2, D2, S4)

## VL-362 - After a gap a `Source::Whole` driver takes audio and makes nothing of it

Once a driver started with `Source::Whole` has got its first sample,
`Dictation::lost`, or a `push` refused for lack of room, ends its only dictation.
The caller gets `Ended`, but the driver goes on accepting audio without a word,
and still needs `end_of_input`. The rustdoc of `Listener`
says so for `open_ended`, but `Source::Whole` and `Dictation::lost` in
`crates/roest/src/live/dictation.rs`, which is what a caller sees, do not. Say it
there. `Dictation::feed` waits for room, so files are not affected. (lateral)
