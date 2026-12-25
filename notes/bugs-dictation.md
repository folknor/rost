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

## DICT-003 - A second cut blanks the text held over the first

Reported by live. High.

`live/mod.rs` says that text crossing a cut stays until it has been replaced or the recording ends. `TextState::cut` has
one `held` slot and always overwrites it from the current preview, even one that was never shown.

With a whole file of equal speech scores, preview through frame 800 and then stop completing jobs. The cut at 875 frames
falls at 313 and holds the text. At 1188 frames a second cut falls at 626, still inside the text on screen, and the empty
new preview overwrites the slot. The screen goes blank with nothing answered. A partial replacement can likewise put in
text that never reached the screen. Fast file input can do it on a fast CPU.

Keep the last published text and its coverage apart from the rolling preview. Test two or more cuts with a blocked worker,
the updates and `Done.shown`, and a quiet cut.

## DICT-004 - A failed piece can be invisible, and live-test misreports what was shown

Reported by live and always-on. Both: medium. Failures in the final itself are reported correctly.

- *Driver.* If the first sealed final fails, the snapshot has a gap and no text. `Owner::publish` suppresses the first
  view when both strings are empty, so the gap stays invisible until a word succeeds or `Done`. `Done.shown` can be `None`.
- *live-test.* `Display::show` compares and draws only the strings, ignoring gaps, so a change only in gaps is not drawn.
  At the end `Screen::handle` rebuilds the earlier display with `committed_with(GAP_MARK)`, and can claim that the reader
  saw a mark, or hide a real difference. If every piece fails it prints the marks, while `output.rs` and
  `probe-dictation` check `has_text()` and type nothing. The microphone example in the library readme also prints raw
  committed text.

Use one visible representation to decide on publishing, drawing and comparing. Test failures first, between, consecutive,
last and alone.

## DICT-005 - Text can be shown before any speech was detected

Reported by live and always-on. Both: medium.

`live/mod.rs` promises that nothing is shown before the detector has heard speech. `Boundary::preview` requires it, but a
cut accepts any frame that is not quiet, unsure and failed ones included. 875 unsure frames give a forced piece, and any
text from it is published as committed, with or without previews. A wake listener with a long onset timeout can show text
and then abandon the recording for lack of speech. A high configured threshold does it with real speech. Gate the display
separately from the decision to decode, or limit the promise to previews. Keep the final either way.

## DICT-006 - Røst keeps listening after the output or typing thread has died

Reported by live (medium) and always-on (high impact, only if a thread fails). Moved here from `notes/todo.md`: røst can
keep listening and discard the text until shutdown.

`output.rs` logs that the text was queued and then calls `typing.send(...).ok()`. If the typist panics, queued entries
vanish and every later send is ignored, while the success line continues. The join is checked only when updates end. If
the output thread itself dies, `Owner::send` treats the lost receiver as an intentional hangup, and `commands/run.rs`
waits for the microphone to stop before it looks. The panic hook can print once, but later lost dictations are not
reported.

Extend the shared shutdown and wakeup to these threads, treat a lost receiver as a failure, and check each handoff before
logging success. Never retype text whose typing may have begun.

## DICT-007 - Ctrl+C can be followed by a new ydotool

Reported by live (medium) and always-on.

The program readme excepts only a ydotool that has already started. `output::typist` checks shutdown before
`Typist::type_text`, which then logs, checks a reaper, fills a memory file, clones its descriptor and starts the process.
Ctrl+C in between still starts it, and `output.join` waits for the whole typing. Move the decision next to the start of the
process, define its order against shutdown, and document it. Test with a pause before the start.

## DICT-008 - Two short labels erase the words between them

Reported by live. Medium.

`reference/dictation-filtering.md` drops segments that are entirely in brackets. `is_short_sound_label` in
`transcribe/filter.rs` checks only length and the first and last characters, so `[a] keep me [b]` and `(a) keep me (b)`
disappear whole, in finals and previews. Three separate segments keep the words. Require the outer pair to enclose the
whole segment. Test early closing, nested and ordinary labels.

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

## DICT-012 - The warm-up does not try previews

Reported by live and search. `stt.rs::decoders` says that it tries finals and the requested previews on silence. It
prepares both but transcribes only with the final options. No preview, draft check or growing clip is tried, so a good
start says nothing about them.

## DICT-013 - The live line can leave or erase text when redrawn

Reported by live. `Display::show` promises to redraw in place even after wrapping, but counts Unicode scalar values.
Combining marks, double-width characters, newlines and resizing break the count, so the next redraw can leave old text or
clear earlier output.

## DICT-014 - The loop filter does more than its comment says

Reported by live. The comment says that shorter phrases are left alone. Nine equal one-word tokens form three equal
trigrams and collapse to three words. An eleven-word phrase repeated three times passes the ten-word cap. Once a loop is
removed, `result_words.join(" ")` normalizes spaces in the whole piece, where the documented spacing rule stops at the
loop. Document the bounds if intended.

## DICT-015 - Guides that promise more than the program does

Reported by live and always-on.

- The program readme promises a mark for a failed part. When every piece failed or was empty, nothing is typed.
- It promises to type what was heard when the microphone disappears. A recording without enough speech is abandoned, even
  with six clear frames of the seven it needs.
- The readmes say that long speech is cut wherever there is a pause. The pause must be three frames and in the allowed
  range, so a single early pause can still lead to a forced cut.
- A listener observer sees `RecordingStarted` without a `RecordingEnded` on explicit cancel or consumer lag, and sees events
  before the driver publishes them. Consumers should follow the updates for lifecycle.
