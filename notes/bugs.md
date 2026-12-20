# Bugs

Defects the performance hunt of `crates/rost-whisper` and `crates/rost-live` at a97b676 met on the way. Read
from the code, not run.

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

## BUG-001 - `Live::apply` after the end clears the tentative text when any piece matches

Reported by the whole-pass hunter. For an ended recording, `apply` clears `tentative` whenever any piece
matches the result's range, even a cut piece that is not the last one. Harmless today only because after `end`
the tentative is shown until the final arrives. Worth a test.

## BUG-002 - The engine's doc does not say that recovery is off without timestamps

Reported by the whole-pass hunter. The `Engine::transcribe` doc says recovery is disabled by an explicit token
limit. It is also disabled when timestamps are off, which the doc does not say.

## BUG-003 - The encoder's reference layer norm hard-codes the width

Reported by the encoder hunter. `normalize` in `crates/rost-whisper/src/encoder/reference.rs` uses
`count = 64.0` instead of `STATE`. Correct today, wrong as soon as `STATE` changes.

## BUG-004 - Live text and røst each define the piece length, and nothing ties them

Reported by the whole-pass hunter. `crates/rost-live` computes `PIECE_FRAMES` as `28 * 16000 / FRAME_SAMPLES`,
`src/dictation.rs` as `LONGEST_CLIP / FRAME_SAMPLES`: equal today (875), independent in the code. They also
differ in behaviour: `Live::cut` keeps the speech-heard flag per piece, while `Dictation` tracks `quiet_before`
for the submit word, and `Live` has nothing like `remove_last_word` or `finish` dropping quiet pieces.
Afterwards, if live text replaces `Dictation`, one owner.

## BUG-005 - The bench's live replay never cancels, so it measures the stale-job penalty

Reported by the whole-pass hunter. `crates/rost-bench/src/live.rs` pushes audio only between jobs and never
cancels a job, so its final-latency numbers include a whole stale transcription. Once `Live` can cancel jobs,
the replay should model it.
