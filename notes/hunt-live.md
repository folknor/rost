# Live dictation review

Static reading only. I did not build the workspace, run tests or replay recordings. The examples below are traces through the source, including the scripted listener and job interfaces already used in tests. Detector frame numbers are zero based, ranges exclude the end, and each frame is 512 samples or 32 ms. Unless specified otherwise, speech, unsure and quiet mean scores of 0.9, 0.4 and 0.1 at the default threshold.

## 1. High - Submit without a pause can delete the entire dictation

The program README says that without a pause the submit word is typed too. `listen::Kept::SubmitWord` says it stays. This is especially dangerous for short commands.

In `crates/roest/src/segmentation.rs`, `Boundary::new` gives the recording ten fictional quiet frames in `quiet_before`. Feed 40 continuous speech frames after a wake, with the submit rise on the last one. Let the first 20 be dictation and the next 20 the command. No frame separates them. In `last_word_start`, the reverse scan ends with both `gap` and `start` zero. Equality adds the fictional pause. All 40 frames fit under the 62-frame maximum and include positive speech. `remove_last_word` truncates the recording to zero. `listen/recording.rs` reports `removed: true`, the rest is quiet, and the driver can give a successful empty `Done` without ever asking Whisper. The same thing happens after a few initial quiet frames. At 63 continuous frames all of it stays.

There is a second version after a real pause. Feed 80 speech, 10 quiet, 20 dictated speech and 20 command frames without a pause between those last two groups. The final ends at 90. The code takes the last short speech run as a unit. The classifier rise supplies no onset that distinguishes the command from the preceding dictated words. The test `the_submit_word_can_be_all_there_is` deliberately allows removal from offset zero. It cannot distinguish the two cases either.

The converse wording is also too strong. For 50 speech, 10 quiet, 20 command speech and 10 quiet with a late classifier rise, the backward scan stops in the trailing quiet and finds no speech after it. The word stays despite the preceding pause. A run longer than 62 frames also stays. The program logs "No clear pause" for every `removed: false`, including these cases.

Treat command location separately from command detection. A policy that protects dictated audio must preserve ambiguous runs or get independent evidence of onset. At minimum document exactly what can disappear, distinguish actual silence from the recording boundary and report the reason and range of a trim. Test the short mixed case alongside the existing command-only case.

## 2. High - Cancellation can lose before Done is even possible

`crates/roest/README.md` says cancellation works until `Done` is sent. `Dictation::cancel` and `Update::Ended` make the corresponding promise in `live/dictation.rs`. In fact the deadline is when the owner starts handling the message that will make the dictation complete, possibly much earlier.

Start a dictation and receive its ID. Have an exact speculative submit final already complete for 50 speech and 10 quiet frames followed by a few speech frames. On the submit frame, pause the owner in the listener's `Observation::RecordingEnded` callback. Call `cancel(id)` from the handle thread and let it return, then release the callback. At cancellation time even `Ended` has yet to be sent. The callback returns to `Listening::end`, the matching candidate is confirmed, and the owner drains the event, calls `publish` and then `finish` before checking the mailbox. The consumer gets `Ended` and `Done` including the text. The queued cancel subsequently finds nothing. A quiet or fully trimmed recording needs no speculative job to demonstrate the ordering. An ordinary completion already waiting in the mailbox can win the same way.

The problem is observable even with a single producer and no channel reordering. An entire audio chunk, potentially 30 seconds, is one owner operation. There is no acknowledgement of which side won. Give each open ID a cancellation and terminal decision shared with the handle, and serialize publication against that decision. Alternatively define a weaker acknowledged cancellation operation and document its actual deadline. Check the trace with a barrier, including a completion that releases several finished IDs at once.

## 3. High - Shutdown during an owner operation can still deliver successful finals

The library README and `Drop for Dictation` promise to abandon everything outstanding. `live/mod.rs` promises abandonment on thread panic too. `Owner::drive` checks shutdown once after receiving a message. It never checks again during listener processing, event publication, finishing all ready IDs or scheduling.

Use the barrier in finding 2, but start dropping the handle on another thread. Wait for the shared shutdown flag to become true before releasing the callback. The owner still sends the successful final and removes the ID from `open`. The next iteration stops, and `abandon_all` cannot see that ID. A single large chunk can even generate new starts and ends after the flag was set. The same ordering is possible when a worker panics during an active preview, sets shutdown and sends its wakeup while the owner is processing a submit with an already cached final. The worker panic is propagated, but the completed ID escaped `WorkerDied`.

This is a wrong terminal outcome, not evidence of two terminals for one ID. The production typist has a separate shutdown check. Library clients acting on `Done` do not get that protection automatically. Make shutdown participate in the same terminal decision as cancellation, check it between frames and before publishing, and stop scheduling work once it wins. Exercise both drop and worker panic while the owner is inside a callback. The existing panic tests have the other thread effectively idle.

## 4. High - A second cut destroys the display held across the first

`live/mod.rs` says that when a cut falls inside tentative text the display holds it until the cut and remaining speech have replacements or recording ends. `TextState::cut` in `live/text.rs` has just one `held` slot and always replaces it from the current preview, even when that preview has never been displayed.

Use `Source::Whole` with equal speech scores. Complete previews through frame 800 with nonempty text, then stop completing jobs. At 875 frames the forced cut is at 313, the first eligible equal minimum plus one. The displayed preview crosses it and is held. The new preview is empty. Keep the first final busy and feed another 313 frames. At 1188 frames there is a second cut at absolute frame 626. Both cuts are inside the original display. The second assignment to `held` now writes `None`. The first piece is pending, so `snapshot` returns empty strings and `Owner::publish` sends a withdrawal to blank. No replacement job has answered and the recording continues. Fast file input can do this even on a fast CPU. A partial replacement can likewise replace the hold with text that never made it to the screen.

Keep the last published display and its audio coverage independently of the rolling decoder. Track which sealed results and open speech still have to be accounted for before swapping it out. Test two or more cuts with a blocked worker and compare the actual `Update::Text` stream and `Done.shown`, including a quiet cut.

## 5. Medium - An audible piece can go through the entire driver without a single decoder window

The live documentation says audible pieces are transcribed independently and the project promises to account for lost audio. The engine explicitly documents that it opens a window only with more than ten complete 10 ms frames. The handoff violates the live expectation even on long input.

Take 875 speech frames with a unique lowest score of 0.6 at index 871 and 0.9 elsewhere, then end input. There is no pause. `vad/policy/cut.rs` cuts after index 871, at 872. `Boundary::finish` seals three positive speech frames as an audible final. The last 1536 samples contain nine whole mel frames. `engine/windows.rs` and `token_model/window.rs` run zero windows. The mel transform still runs. `Cleaner::clean` accepts an empty string and `Piece::complete` records `PieceText::Text("")`. No failure, warning or gap results. These samples were outside the preceding independent clip as well. A standalone one to three frame audible recording has the same result. The exact lower limit is 1760 samples.

This differs from explicitly skipping known quiet audio and from a decoder choosing silence. Even a perfect recognizer never gets the audio. Preserve the fixed cut policy and give short audible finals a defined engine path, or explicitly represent and report pieces too short to decode. Test the last job's window count and outcome. The scripted jobs currently return text for ranges the real engine cannot decode.

## 6. Medium - A failed preview can run forever on identical audio

The driver describes previews of a growing piece and the code explicitly permits a retry. There is no bound or requirement for any change between attempts. This is a liveness and CPU problem under partial failure.

Feed 20 speech frames and leave the input open with no new samples. Have the preview return `Error::Scores` every time. `TextState::complete` erases the error with `result.ok()`. `Preview::complete` clears pending and returns without advancing its range. In the same owner iteration `schedule` asks for the identical range. Repeat indefinitely. The test `a_failed_preview_is_asked_for_again` demonstrates the first turn. The same codebase relies on deterministic failure to avoid retrying sealed finals. With default settings or the CLI, diagnostics are disabled and no error reaches the user. With diagnostics enabled the only detail is `JobOutcome::Failed`. This does not prevent a later end or cancel from being processed.

Keep a failed range and cause, bound immediate retries, and wait for new input or a different range after exhaustion. Test that job count settles without audio and that a final still takes precedence. A failed preview need not put a gap in the final.

## 7. Medium - The driver suppresses an initial committed failure, and live-test misreports what was shown

`live/dictation.rs` promises updates when the text changes. The public `Snapshot::gaps` and `committed_with` make failures visible even when no successful word exists. With previews disabled, fail the first sealed final while recording continues. The snapshot has gaps `[0]` and renders as `[...]`. `Owner::publish` explicitly compares gaps for changes but suppresses the first view whenever both strings are empty. Even several consecutive failures can be invisible until a successful word or `Done`. `Done.shown` can be `None`. Final failure reporting itself survives.

There is a second discrepancy in `crates/roest-dictation/src/live_test.rs`. After a successful committed piece A, fail piece B while keeping tentative text unchanged. A gaps-only update can now reach `Display::show`, which compares only the strings and draws raw `committed` even on a redraw. At `Done`, `Screen::handle` reconstructs the prior display with `committed_with(GAP_MARK)`. It can claim the reader saw a mark they never saw, or suppress a difference between the actual display and the final. The microphone README example also prints raw committed text.

Use the same visible representation for deciding whether to publish, drawing, and comparing with the final. Include initial, consecutive and trailing gaps in consumer tests.

## 8. Medium - Committed words can appear before the detector has heard speech

`live/mod.rs` promises nothing is shown before the detector has heard speech. `Boundary::preview` enforces that rule, but the committed path never checks it. Feed a whole source 875 unsure frames, with no positive speech. A forced audible cut is made, since unsure is not quiet. Let the final return any nonempty surviving text while the input remains open. `TextState::snapshot` joins it and `Owner::publish` sends it, with or without previews. Detector failures can do the same. A wake listener with a long enough onset timeout can display text and later abandon the recording for no speech.

Keep the decision to decode uncertain audio separate from the decision to show it. If the promise applies to the whole view, track positive evidence over the recording and gate publication. If it is only a preview policy, narrow the documentation. Preserve the final in both cases.

## 9. Medium - The file example can silently lose the whole result to consumer lag

The `roest` README feeds the entire file before reading updates and says a long file is not refused. `feed` waits only on the audio counter. Disabling previews still publishes cumulative committed snapshots. Every unread snapshot is charged against 8 MiB. For example, 300 successive publications adding 200 bytes each cost at least 9,030,000 bytes just for committed strings. A producer paced so that the worker completes each cut before the next can hit this, whereas feeding the same data ahead of a slow worker can move completions past `Ended`, avoiding the charges entirely.

At the limit the owner cancels the only recording with `ConsumerLag`. The whole listener cannot restart, `feed` can carry on, and the example ignores `Abandoned` and returns success without output. `rost-bench/src/windows.rs` also feeds first, though it reports abandonment. The CLI's `stt::run_file` and the score path already drain concurrently. Use that pattern in the example and handle abandonment. Document the consumer obligation and the single-view size limit. A view larger than the budget fails even with an empty queue, making the description "the updates were not read" inaccurate.

## 10. Medium - A dead output thread can leave an apparently running dictation service

The root README promises ordered typing and the program reports when typing fails. In `roest-dictation/src/output.rs` the output thread logs that text was queued before calling `typing.send(...).ok()`. If the typist panics, queued entries vanish and every later disconnected send is ignored. The panic is checked at join only after updates end. A panic in the output thread itself drops the receiver. `Owner::send` treats that as an intentional hangup, while `commands/run.rs` waits for microphone shutdown before inspecting the output join. Neither failure initiates shutdown. A panic hook can print the original panic but subsequent lost dictations get no failure report.

The shared shutdown flag and immediate wakeup used for the STT worker should extend to these consumers. Treat disconnection as failure and distinguish queued, dispatched and possibly typed entries. Do not replay an entry whose typing may already have begun.

## 11. Medium - Ctrl+C can be followed by a new ydotool process

The program README allows an already started ydotool to continue. `output::typist` checks shutdown before calling `Typist::type_text`. In `ydotool.rs` the code still has to log, check a reaper, create, fill and rewind a memory file, clone its descriptor and spawn the process. If Ctrl+C occurs during that preparation, the child is still launched. `output.join` can then wait for the whole new typing operation. This is observable by suspending the typist during preparation and setting shutdown before resuming it.

Pass cancellation through preparation and arbitrate shutdown at dispatch. Document the actual irrevocable decision point. A check outside the entire operation leaves a much larger interval than the README suggests.

## 12. Medium - Two short labels can erase the words between them

`reference/dictation-filtering.md` says fully bracketed or parenthesized segments are dropped. `Cleaner` describes a short label in brackets. In `transcribe/filter.rs`, `is_short_sound_label` only tests byte length and the first and last characters after trimming. A single segment `[a] keep me [b]` is removed in its entirety, as is `(a) keep me (b)`. The intervening words are outside both labels. The same input split into three segments retains the words. Both finals and previews use this path. This is independent of whether any particular model commonly makes such segments.

Require the outer pair to enclose the entire segment before applying the short-label rule. Include an early closing bracket, nested labels and ordinary standalone labels in the cases. The ASCII-only comparison of listed phrases is explicitly documented and is a separate rule.

## 13. Medium - Rolling a preview promotes an unconfirmed correction

`PreviewPolicy::agreement` promises to wait for agreement until a result covers the configured additional audio. The first guess of a new window is exempt. `Preview::complete` also bypasses the wait for the last guess of the old window.

Let the first result at 249 speech frames read A, then the overlapping result at 250 read incompatible B. With the default wait of eight, `visible` stays A and `tail` becomes B. At 254 frames a new window covering only 250..254 can return C. The roll appends `tail` to `prefix`, making the display B C. B was seen once, C covered none of B's audio, and only five frames have elapsed since A. Even a blank C does this. B is now frozen in the tentative prefix until replacement at a piece boundary or the end. This has no effect on final search.

Freeze the visible guess with its own range or explicitly resolve the outstanding correction before rolling. If unconditional promotion is intended, document this second exception and its effect on display age. Test a disagreement just before both the pause and length rollovers.

## 14. Medium - A worker callback can deadlock driver destruction

`Settings::notes` is a public callback on the worker thread. There is no restriction on handle ownership there. A program can put the handle in a shared slot and take and drop it in response to a cleaner note, for example to stop on a retry failure. No application lock needs to be held during drop. `Dictation::drop` sets shutdown, wakes the owner and joins it. `Owner::run` closes the job sender and joins the worker. The worker cannot leave the callback until the owner exits. The owner cannot reach `abandon_all` or close updates. A listener observer dropping the handle on the owner itself instead attempts to join the current thread.

Separate requesting stop from owning the join, and ensure driver threads cannot synchronously join themselves even indirectly. Document the callback restrictions if they remain. This is distinct from a user callback that independently blocks forever.

## 15. Low - Public speech-rate arithmetic overflows

`roest_whisper::transcript::fits_speech_rate`, used by `Cleaner::clean`, multiplies both sides in `usize`. Its contract says text without letters always fits. With overflow checks, even `fits_speech_rate("", usize::MAX)` panics. On 32-bit targets, 214,748,365 samples (about 3 h 44 min) times 20 wraps to 4 in unchecked arithmetic. One letter then fails the rate test. Independently, 268,436 letters times 16,000 wraps to 8704, passing for one second. This affects the public helper and potentially whole-clip cleaning. The bounded live pieces on the named 64-bit machines are well below these limits.

The exact current comparison is `letters(text) <= samples / 800`. Wider arithmetic also preserves the comparison if either constant changes. Test both products independently at the type boundary.

## Additional observations and documentation discrepancies

### Backpressure ends at the mailbox

The counters in `live/dictation.rs` bound waiting audio samples and the estimated cost of `Update::Text` only. They give no bound on work waiting for STT or memory retained for it. Block the decoder on one job and continue feeding qualified wake, speech and end cycles. The owner subtracts the audio before processing it. Each `Finished` retains the entire `Boundary`, including all samples, and waits in the unbounded `Sessions::finished`. The active recording can keep ending before any text is published. Reading updates promptly does nothing to bound this queue. In the opposite direction, leave updates unread and complete many short dictations with previews disabled. Every `Done` including its final strings and possible `shown` snapshot can remain queued indefinitely at zero budget charge. Dropping the receiver after a successful charge also strands that charge, and further failed sends still add to it.

This is a resource risk for always-on use. The documented 30 seconds is specifically a mailbox limit. The 8 MiB should not be interpreted as a bound on all queued text. A structural solution would account for audio until its last required decode, release sealed audio once resolved, reserve terminal delivery independently and propagate a failed consumer or explicit overload outcome. In whole-file mode `Listener::open_ended` already discloses full retention. A further cost there is that `Owner::publish` rebuilds the committed string from every piece on every audio message, even without a completion or display change. The CLI sends a message per 32 ms. Retaining a committed prefix and publishing only on display state changes would avoid quadratic copying over long files.

### Live-test and output comments disagree with actual delivery

- `roest-dictation/src/output.rs` says live-test drains finals at end of input. `live_test::run` only polls between microphone receives and in reopen handling. On shutdown it stops capture, drops the driver and returns without draining. An already queued final can go unseen. While capture is stalled the driver can deliver a final promptly but the screen can wait for a watchdog or reopen. The printed "final in" interval starts and ends at consumption, so a delayed batch can also show nearly zero waiting time. Keep display consumption independent of capture if this is to measure the actual wait.
- `Display::show` estimates rows by counting Unicode scalar values. Combining marks, double-width characters and embedded newlines break that count. Resizing also invalidates the stored row count. The next erase can leave old text behind or clear earlier output. The code promises an in-place redraw even after wrapping.
- `roest-dictation/src/stt.rs` describes warming finals and previews. `decoders` prepares both options when requested but calls only `Engine::transcribe` with final options. Startup success says nothing about a preview pass or draft verification.
- The program README promises typing a gap for a failed part and typing what was heard on microphone disappearance. The more precise rules in `reference/dictation-filtering.md`, `output.rs` and `Listening::lost` matter. When every piece failed or was empty, nothing is typed, even if the rendered string contains marks. A microphone interruption before qualification abandons the recording, even with some positive speech. The README should state both exceptions.
- A listener observer sees `RecordingStarted` but no corresponding `RecordingEnded` for active explicit cancellation or consumer lag. `Listening::cancel` takes the active value directly. The public updates do contain `Abandoned`. Consumers should use that stream for lifecycle accounting. Similarly, the observer runs within chunk processing whereas the owner buffers all events until the chunk returns. A panic later in the same chunk can leave an observed start with no public start. I found no double terminal from this buffering for IDs actually published.

### Mel, clip reuse and small boundary discrepancies

- `Engine::preview` remembers a draft even when the range has no window. For a successful preview at start zero, then a range of 100 samples at start 512 in the same sufficiently long clip, `draft` supplies an empty draft for 512, `run` never calls `Pass::window`, and `remember` evicts the useful draft for zero. A concurrent short request can instead put an older draft back after a newer real decode. The comment in `engine/tests.rs` says a clip without a window does not take the words away. Its test uses the same start sequentially, so it writes the same words back. Skip publication when there was no first window. This affects reuse only. Also, the remembered candidate is at most 32 leading text tokens from one engine and start, as defined in `decoding/draft.rs`.
- `reference/whisper-omissions.md` and the comment at `PIECE_FRAMES` say a final partial detector frame can eat into the default margin. At 16 kHz, 28 seconds is exactly 875 detector frames. When a frame fills the piece it either ends immediately with no partial tail or triggers a cut. At a later input loss the open piece has at most 874 complete frames plus 511 samples, or 447999 samples. It cannot consume any of the 100 reserved positions. The program and library README wording about cutting wherever there is a pause also omits the three-frame minimum and eligible midpoint. A sole early pause can still lead to a forced cut.
- The loop filter comment says shorter phrases are left alone. Nine identical one-word tokens form three identical trigrams and collapse to three words. Conversely an eleven-word group of distinct words repeated three times passes the ten-word cap. Once a loop is removed, `result_words.join(" ")` normalizes whitespace throughout the piece, even far from the loop. The durable spacing rule explicitly stops at loop removal. Document the actual bounds and grouping if this behavior is intended.

### Checks that did not yield a text mismatch

I traced the 400-sample reflected window, FFT, sparse filters, prefix peaks, scaling and the two engine entry points. Frame zero reflects index 200 and later frames read through index `160*i + 199`. The stable-prefix test accounts for that exception. Shorter requests read only their own stable peak, recompute the padded edge and rescale the entire requested range. A changed start or filter bank invalidates reuse, contention computes a fresh input, and a poisoned cache is rebuilt. The final passes no draft. I found no evidence here of a preview peak, draft, thread partition or samples beyond a trimmed endpoint changing a successful final.

I also traced request identity, confirmation during a running prediction, cancellation of discarded requests, and completion in recording order. The allocation identity prevents an old reply from filling a newer identical range. A failed speculative result is retried on confirmation on either side of the race. The timing problems above concern whether a result is delivered, what the reader sees, and whether an audible range reaches a decoder. I found no case of a later successful snapshot rewriting already committed words.
