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

Found while reading the code for performance, and extended by the defect hunt where it found the same problem. None was
reproduced. Each entry names the scopes that reported it. The rest of the defect hunt is in `notes/bugs-engine.md`,
`notes/bugs-dictation.md` and `notes/bugs-listening.md`.

## BUG-001 - A preview that fails can be retried forever on the same audio

Reported by live, and already in `notes/todo.md`: a failed preview can be retried on the same audio over and over
while no new audio comes.

`TextState::complete` maps the error to `None`. `Preview::complete` clears the pending request and returns without
advancing the range. `Owner::drive` schedules again right after `Completed`, and with no new audio the same range
qualifies. A deterministic error then spins indefinitely. The listener test explicitly asks again after a failure.
Proposed: record the failed generation and require changed input, or a bounded retry for a transient cause. Keep
handling of failed finals separate.

Defect hunt, live, medium: 20 speech frames, no more input, and a preview that returns `Error::Scores` every time is
enough. `a_failed_preview_is_asked_for_again` shows the first turn. With default settings diagnostics are off, so no
error reaches the user, and with them on the only detail is `JobOutcome::Failed`. A later end or cancel is still
processed. Test that the job count settles without audio and that a final still goes first.

## BUG-002 - Cancel and finished text can wait behind queued audio

Reported by live.

`Owner::drive` processes one whole audio vector and buffers its events before it publishes or dispatches. `Completed`
and `Cancel` can sit behind up to 30 s of queued audio plus the chunk already taken, even with an idle worker. That is
audio duration, not wall time. A large push can pass several events without starting a final that is ready. Proposed:
split owner work at groups of frames, make revocation visible to the executor at once, and dispatch ready work at
events. Keep the order of accepted audio, loss, end and cancel. A completion must not pass an already ordered cancel.
Keep a wakeup for completions when no more input comes.

Defect hunt, live, high: this breaks a promise. The readme of `roest` says that cancellation works until `Done` is sent,
and `Dictation::cancel` and `Update::Ended` say the same. The real deadline is when the owner starts on the message that
completes the dictation. With a matching predicted submit final ready, pause the owner in the `RecordingEnded` callback,
call `cancel(id)`, let it return, and release. `Ended` was not yet sent when cancel returned, but the consumer still gets
`Ended` and `Done` with the text, and the queued cancel finds nothing. A quiet recording, or a completion already in the
mailbox, does the same. The caller is not told which side won. Proposed: a cancel and ending decision per open dictation,
shared with the handle, or a weaker documented operation that is acknowledged. Test with a barrier, also when one
completion releases several dictations.

## BUG-003 - A slow display can cost the dictation

Reported by live.

When the 8 MiB text budget is full, the driver calls `live.cancel` and ends the dictation as
`Abandoned(ConsumerLag)`. A slow consumer with previews can lose a dictation that would have finished without them.
Proposed: separate reliable lifecycle events and finals from tentative views that can be merged. Preserve committed
text, gap markers and the last snapshot delivered before the end, so that `Done.shown` never names a dropped view.

Defect hunt, live, medium: the file example in the `roest` readme hits this. It feeds the whole file before it reads
updates and says that a long file is not refused. Turning previews off does not help, since each snapshot carries all
committed text: 300 updates that each add 200 bytes cost at least 9,030,000 bytes. Whether it happens depends on how fast
the pieces finish. The example ignores `Abandoned` and reports success without text. `rost-bench/src/windows.rs` also feeds
first but reports it, while `stt::run_file` and the score path read at the same time. Use their pattern in the example,
handle abandonment, and document the consumer's duty and the limit for one view. A view larger than the budget fails even
with an empty queue, so the description "the updates were not read" is not accurate.

## BUG-004 - live-test shows updates only when microphone audio arrives

Reported by live and always-on.

`crates/roest-dictation/src/live_test.rs` drains updates from the refresh callback of `microphone::listen`, which runs
between receives or reopen attempts. The light, bell and final text can wait another packet, the two-second reopen
sleep, or a watchdog interval when the microphone stalls. Always-on calls it a local fix with a visible payoff.
Proposed: give the display its own receiving loop, as `output.rs` has. This says nothing about how the second program
draws.

Defect hunt, live and always-on, medium: `Screen` takes the time when it reads the updates, so `Ended` and `Done` read
together show almost no waiting even if the transcription took seconds. A replacement server that stalls can hold the
thread for five seconds in authentication and five more for the first audio. On shutdown, live-test stops capture and drops
the driver without reading what is left, although a comment in `output.rs` says that it drains finals at the end. Take times
where the events happen, and keep the intended abandonment on Ctrl+C. Test a finished job while a new server holds back its
first packet.

## BUG-005 - Diagnostics cannot tell useful work from wasted work

Reported by live.

`Completion::diagnostic` has range, preview flag, elapsed worker time and outcome. It cannot tell a discarded
successful prediction from a useful final (a wrong guess counts as a completed final job), nor repeated offsets in
different recordings, nor partial work before a cancellation. `Work.overlap_frames` counts windows within one report
and not audio repeated across previews. Cleaner notes can be emitted for predictions that never become final.

## BUG-006 - A gap in the sound server's stream would go unseen

Reported by always-on.

`take_frame` in `crates/roest-dictation/src/pulse/wire.rs` reads length and channel and ignores the other header
bytes, offset and flags among them. `Recording::next` joins payloads and ignores unknown commands, and the command
table has no overflow. The hunter could not establish from the code what either server sends on an overrun, only that
an offset showing a gap would be discarded. Proposed: validate contiguous framing, surface loss signals and test
noncontiguous packets, before relying more on server buffering.

Defect hunt, always-on, medium, for unexpected server data: a second frame with its relative offset changed to four bytes
gives output identical to no gap, an unsupported flag is accepted, and `Recording::decode` even joins half a float across
the frames. `dictation.lost()` is never called. Reject unsupported offsets and flags before decoding, also while waiting for
the uncork reply. The hunter read the servers' sources: PulseAudio's normal sender uses offset zero, and there is no sign that
it routinely sends such frames. PipeWire's PulseAudio server skips to the latest fragment on an overrun, logs it locally and
sends ordinary audio, so the client cannot see that gap at all. The promise of continuity should be limited to losses that
can be observed.

## BUG-007 - Up to 511 accepted samples can vanish at an interruption

Reported by always-on.

At a gap `read_audio` sends the partial frame with `try_send(frames.tail().to_vec()).ok()`. If the channel is full the
tail is dropped, and only the original interruption is reported, not the exact loss. Proposed: reserve storage for the
tail and the reason independent of queue capacity. The listener already knows how to append an unjudged tail to a
qualified recording.

## BUG-008 - Capture starts before the models are loaded

Reported by always-on.

Both microphone commands start capture before they load the listener and decoders. If loading outlasts the 256-frame
queue, 8.192 s, capture can have ended with `TooSlow` before the first receive. Below that limit, a wake word can be
acted on well after it was spoken. Proposed: separate checking the device from starting the stream, or let a ready
listener drain while the decoder loads.

Defect hunt, always-on, medium: the program then says that it is listening although capture has already died, drains the old
queue into the new driver, and only afterwards sees the error and reopens. Speech right after the message can be lost, and a
dictation spoken while loading can be acted on after it. Even with a fast start, the first Jarvis score needs 32480 samples,
2.03 s, so a very early wake word can go unscored. The overflow itself is reported. Tie the ready message to capture and
detectors as they are now, also after a reopen. Test a delayed start with numbered frames on both sides of the message.

## BUG-009 - Two engines whose cancel callbacks use each other can deadlock

Reported by threads as a latent lock-order hazard, not an observed failure.

`OWNER` avoids nesting a region on its own thread. But if two threads each hold a different engine's region and their
callbacks synchronously transcribe through the other engine, the nested region bodies run directly, and ordinary
dispatch on the other pool can block on its turn: a possible cycle. `Cancel` asks for quick, nonblocking callbacks, and
the live closures only check flags. Still, `engine/tests.rs` explicitly exercises reentry. Proposed: hold no scheduler
lock across callbacks, and provide an inline reentrant path that cannot queue behind the work it interrupted, across
pools too. Keep the `IN_TASK` protection.

Defect hunt, threads and search: two engines with at least two threads each are enough, with no shared lock or panic. Each
caller holds its own pool's turn in `Decoder::advance`. A check between phases has `IN_TASK` false, and `Pool::region` skips a
second region when any owner is set, but `Pool::run` tests only for its own pool and waits in `dispatch`. A nested input of
2560 samples already asks for two spectrogram tasks and gets there before any decoder. Neither owner can return, their workers
spin, further cancellation is not seen, and other users of those pools stop too. The existing overlap test can enter before a
region exists, and the sharing test checks only `Send` and `Sync`. Proposed: a thread that owns a region runs work for any other
pool inline, or callbacks are inline-only everywhere. Test with two owners each running a loop in the other's pool, with a
timeout outside the process, and a panic from a callback in the same engine followed by a new region.

## BUG-010 - Merged endings can hide missed speech from recovery

Reported by search as a blind spot worth a scripted test.

After `Last::Closing`, `Rules::merge_endings` treats end-of-text and a near-end opening timestamp as the same for
words and advance. They differ later: with an early close and active sound left, end-of-text can trigger
`Split::find`, while the opening gives `ClipEnd`, which cannot. Do not assume that merged endings are equally eligible
for recovery.

The merge can also throw away the only ending that passes the loop test (defect hunt, search). `Text::counted` leaves out
end-of-text but counts a clip-ending timestamp, and `Thresholds::entropy` exempts 32 counted tokens. With width 2, 32 copies of a
word, the word at 0.50, the timestamp at 0.30 and end-of-text at 0.20, the merge removes end-of-text. The word stops as a
repetition and the timestamp makes 33, so both fail, while end-of-text would have passed with the same words. The engine then
starts sampling. The same happens beyond 32 when a dropped token crosses the threshold. `Search::best` says that a loop wins
only against other loops. Proposed: judge each ending, with its counted tail and quality, before choosing one to represent
equals. Keep one per outcome, so that many timestamps cannot end a beam. Test 32 and 33 tokens with retries on and off.

That merged endings can also render differently is in `notes/bugs-engine.md`, with segment cutting, and that two endings take
candidate slots is its first entry.

## BUG-011 - A tiny audible remainder after a cut gets an empty transcript

Reported by live.

`Window::can_start` requires more than ten whole 10 ms frames. An audible remainder of one to three detector frames
after a cut can get a successful empty transcript without any window being decoded. Proposed: keep enough uncommitted
lookback to include the remainder in a real decode, particularly at end of input, interruption or limit, and do not
silently declare it transcribed.

Defect hunt, live, medium: 875 speech frames with a single lowest score at index 871 and no pause are cut at 872. The last
1536 samples are sealed as audible but hold nine whole spectrogram frames, so no window runs, and `Piece::complete` records an
empty text with no failure or gap. A recording of one to three frames alone does the same. The exact lower limit is 1760
samples. Either give short audible finals a defined path in the engine, or report them as too short. Test the window count of
the last job: the scripted jobs return text for ranges that the engine cannot decode.
