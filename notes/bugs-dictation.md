# Bugs from recording to typed text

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

From a reading of the source, with no program run. The examples are traces through the code. Each entry names the scopes
that reported it and the weight the hunter gave it. Library paths are under `crates/roest/src`, program paths under
`crates/roest-dictation/src`. A frame is 512 samples, 32 ms. More on the driver is in `notes/bugs.md`.

## DICT-001 - The submit word can take the dictation with it

Reported by live and always-on. Both: high.

**Claim.** The program readme says that without a pause the submit word is typed too. `Kept::SubmitWord` says it stays.

**Failure.** `Boundary::new` in `segmentation.rs` gives the recording ten imagined quiet frames in `quiet_before`.
`last_word_start` scans back for ten quiet frames, adds the imagined ones if it reaches the start, and needs one speech
frame and at most 62 frames in all. Nothing shows where in that run the command began.

- 20 frames of dictation followed directly by 20 of the submit word: everything is removed, no final is asked for, and the
  driver can give a successful empty `Done`. The same with 15 and 15. At 63 continuous frames everything stays.
- 50 speech, 10 quiet, 15 of dictation, 15 of submit: frames 60 to 89 are all discarded, though the pause was not before
  the command. Unsure or failed frames in the run go too.
- The opposite: 50 speech, 10 quiet, 20 of submit and a classifier rise after 10 more quiet frames. The scan stops in the
  trailing quiet, and the word stays despite the pause. The program logs "No clear pause" for every such case.

`the_submit_word_can_be_all_there_is` expects the first behavior for a command alone, which looks the same.

**Direction.** Separate the decision to submit from the decision to discard samples. To protect dictated words, keep
ambiguous runs unless there is independent evidence of where the command began. Otherwise document exactly what can be
lost. Report reason and range of a trim. Test both intentions on the same scores, also across a cut.

## DICT-002 - A final can still be delivered after shutdown has begun

Reported by live. High.

The library readme and `Drop for Dictation` promise that everything outstanding is abandoned, also when a thread panics.
`Owner::drive` checks shutdown once after receiving a message, and not during listener processing, publishing, finishing
or scheduling. Pause the owner in the `RecordingEnded` callback with a matching predicted final ready, drop the handle
from another thread until the flag is set, and release: the final is sent. One large chunk can even start and end new
dictations after the flag. A worker panic can lose the same race and escape `WorkerDied`. There are never two endings.
The program's typist checks shutdown separately, but library clients have no such protection.

Let shutdown take part in the same ending decision as cancellation, check it between frames and before publishing, and
stop scheduling. Test drop and worker panic while the owner is in a callback. The same race for cancel is in `notes/bugs.md`.

## DICT-004 - A failed piece can be invisible, and live-test misreports what was shown

Reported by live and always-on. Both: medium. Failures in the final itself are reported correctly.

- *Driver.* If the first sealed final fails, the snapshot has a gap and no text. `Owner::publish` suppresses the first
  view when both strings are empty, so the gap stays invisible until a word succeeds or `Done`. `Done.shown` can be `None`.
- *Readme.* The microphone example in the library readme prints raw committed text, without a mark for a gap. live-test
  now draws gaps whenever it gets an update.

Use one visible representation to decide on publishing, drawing and comparing. Test failures first, between, consecutive,
last and alone.

## DICT-016 - Words from a preview that was passed over are missing without a mark

When a preview that is catching up fails, its stretch of audio is passed over so that later speech still shows. The live text
then lacks those words until the final, and nothing shows that something is missing. The final text is not affected.

## DICT-005 - Text can be shown before any speech was detected

Reported by live and always-on. Both: medium.

`live/mod.rs` promises that nothing is shown before the detector has heard speech. `Boundary::preview` requires it, but a
cut accepts any frame that is not quiet, unsure and failed ones included. 875 unsure frames give a forced piece, and any
text from it is published as committed, with or without previews. A wake listener with a long onset timeout can show text
and then abandon the recording for lack of speech. A high configured threshold does it with real speech. Gate the display
separately from the decision to decode, or limit the promise to previews. Keep the final either way.

## DICT-009 - A rolling preview fixes a correction nobody confirmed

Reported by live. Medium. No effect on the final text.

`PreviewPolicy::agreement` waits for agreement, except for a window's first guess. With text A at 249 frames, a differing B
at 250 and a new window over 250 to 254 giving C, the screen becomes B C: B was seen once, C heard none of B's audio, and
only five frames have passed since A. Even an empty C does it. B is then frozen until the piece is replaced. Freeze the
visible guess, or settle the correction before rolling. If intended, document it as a second exception. Test just before
both kinds of rollover.

## DICT-010 - Dropping the driver from its own callback hangs

Reported by live. Medium.

`Settings::notes` runs on the worker thread and has no documented limits. If it takes the shared handle and drops it, for
example to stop after a retry failure, `Dictation::drop` joins the owner, which joins the worker, which is still in the
callback. An observer that drops it on the owner thread tries to join itself. Separate asking to stop from joining, or
document the limits.

## DICT-011 - Less than a frame at the very end can be dropped after a cut

Reported by always-on. Medium.

`live/mod.rs` says that less than a frame at the end goes with the last piece. For a whole file of 875 speech frames with
the lowest score at the last, plus 511 samples, `Boundary::cut` seals all 28 s. The new piece has no scores, so
`Boundary::finish` marks the 511 samples quiet and `TextState::seal` drops them. Defer a cut exactly at the current end
until the next frame or the end of input, or state the exception. Test the ranges given to jobs.

Related, documentation (live): `reference/whisper-omissions.md` and the comment at `PIECE_FRAMES` say that a partial frame
can eat into the margin. An open piece has at most 447,999 samples, so it cannot.

## DICT-013 - The live line can leave or erase text when redrawn

Reported by live. What remains concerns resizing: a terminal that reflows the live line when it is made narrower can leave a
fragment above the cursor.

## DICT-015 - Guides that promise more than the program does

Reported by live and always-on.

- The program readme promises a mark for a failed part. When every piece failed or was empty, nothing is typed.
- It promises to type what was heard when the microphone disappears. A recording without enough speech is abandoned, even
  with six clear frames of the seven it needs.
- The readmes say that long speech is cut wherever there is a pause. The pause must be three frames and in the allowed
  range, so a single early pause can still lead to a forced cut.
- A listener observer sees `RecordingStarted` without a `RecordingEnded` on explicit cancel or consumer lag, and sees events
  before the driver publishes them. Consumers should follow the updates for lifecycle.
