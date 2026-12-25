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

Found while reading the code for performance. None was reproduced. Each entry names the scopes that reported it. The
encoder hunter found no definite transcription correctness bug.

## BUG-001 - A preview that fails can be retried forever on the same audio

Reported by live, and already in `notes/todo.md`: a failed preview can be retried on the same audio over and over
while no new audio comes.

`TextState::complete` maps the error to `None`. `Preview::complete` clears the pending request and returns without
advancing the range. `Owner::drive` schedules again right after `Completed`, and with no new audio the same range
qualifies. A deterministic error then spins indefinitely. The listener test explicitly asks again after a failure.
Proposed: record the failed generation and require changed input, or a bounded retry for a transient cause. Keep
handling of failed finals separate.

## BUG-002 - Cancel and finished text can wait behind queued audio

Reported by live.

`Owner::drive` processes one whole audio vector and buffers its events before it publishes or dispatches. `Completed`
and `Cancel` can sit behind up to 30 s of queued audio plus the chunk already taken, even with an idle worker. That is
audio duration, not wall time. A large push can pass several events without starting a final that is ready. Proposed:
split owner work at groups of frames, make revocation visible to the executor at once, and dispatch ready work at
events. Keep the order of accepted audio, loss, end and cancel. A completion must not pass an already ordered cancel.
Keep a wakeup for completions when no more input comes.

## BUG-003 - A slow display can cost the dictation

Reported by live.

When the 8 MiB text budget is full, the driver calls `live.cancel` and ends the dictation as
`Abandoned(ConsumerLag)`. A slow consumer with previews can lose a dictation that would have finished without them.
Proposed: separate reliable lifecycle events and finals from tentative views that can be merged. Preserve committed
text, gap markers and the last snapshot delivered before the end, so that `Done.shown` never names a dropped view.

## BUG-004 - live-test shows updates only when microphone audio arrives

Reported by live and always-on.

`crates/roest-dictation/src/live_test.rs` drains updates from the refresh callback of `microphone::listen`, which runs
between receives or reopen attempts. The light, bell and final text can wait another packet, the two-second reopen
sleep, or a watchdog interval when the microphone stalls. Always-on calls it a local fix with a visible payoff.
Proposed: give the display its own receiving loop, as `output.rs` has. This says nothing about how the second program
draws.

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

## BUG-009 - Two engines whose cancel callbacks use each other can deadlock

Reported by threads as a latent lock-order hazard, not an observed failure.

`OWNER` avoids nesting a region on its own thread. But if two threads each hold a different engine's region and their
callbacks synchronously transcribe through the other engine, the nested region bodies run directly, and ordinary
dispatch on the other pool can block on its turn: a possible cycle. `Cancel` asks for quick, nonblocking callbacks, and
the live closures only check flags. Still, `engine/tests.rs` explicitly exercises reentry. Proposed: hold no scheduler
lock across callbacks, and provide an inline reentrant path that cannot queue behind the work it interrupted, across
pools too. Keep the `IN_TASK` protection.

## BUG-010 - Merged endings can hide missed speech from recovery

Reported by search as a blind spot worth a scripted test.

After `Last::Closing`, `Rules::merge_endings` treats end-of-text and a near-end opening timestamp as the same for
words and advance. They differ later: with an early close and active sound left, end-of-text can trigger
`Split::find`, while the opening gives `ClipEnd`, which cannot. Do not assume that merged endings are equally eligible
for recovery.

Related: `RankRequest::count` allows one extra candidate, but after words following a finished segment, end-of-text and
a late closing time may stay distinct endings, so six candidates need not give five live children. An exact
reimplementation must replay the actual truncation.

## BUG-011 - A tiny audible remainder after a cut gets an empty transcript

Reported by live.

`Window::can_start` requires more than ten whole 10 ms frames. An audible remainder of one to three detector frames
after a cut can get a successful empty transcript without any window being decoded. Proposed: keep enough uncommitted
lookback to include the remainder in a real decode, particularly at end of input, interruption or limit, and do not
silently declare it transcribed.
