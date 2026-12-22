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

## VL-006 - Measure whether slower machines need shorter preview windows

First sweep `brokkr bench live` with `--preview-margin` and `--preview-wait`.
Compare ages and gaps alongside words erased and final latency. If the
worker still falls behind, try a shorter window in `Boundary::preview`.
Keep the pause, roll and catch-up limits ordered so every window can
advance. Use `npsc-long` to see whether the two-second speculative head
start in `Boundary::candidate` helps enough to justify interrupting previews.

Keep piece cuts and submit-word removal fixed in those comparisons. They
change the audio that gets typed, and a whole-file replay has no submit word.
Making them settings needs accuracy measurements first.

Keep the defaults until then. The one round measured so far, in
`reference/performance.md`, says the wait for agreement pays for itself, but it is
one recording on bygg and says nothing about kdbrain. A 50-position margin gave the
same final text there.

Previews with beam search would need another decoding strategy: the engine checks a
preview against its draft, which requires greedy decoding without timestamps or
fallback.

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
