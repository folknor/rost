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
reproduced. The later entries come from the hygiene hunt. Each entry names the scopes that reported it. The rest of the
defect hunt is in `notes/bugs-engine.md`, `notes/bugs-dictation.md` and `notes/bugs-listening.md`.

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

That merged endings can also render differently is in `notes/bugs-engine.md`, with segment cutting. The search now supplies
enough candidates for two distinct endings and one repetition stop per parent.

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

## BUG-013 - Joining the driver, or only setting its shutdown flag, can wait forever

Hygiene hunt: live, threads, program.

The owner and worker both hold a sender to the mailbox. `Dictation::join` before `end_of_input` waits without closing the input.
Setting `Settings::shutdown` does not wake an idle owner, even if it was set before the start. Drop does wake it, as the
documentation of the flag says. Proposed: a finishing call that closes the input itself, and a stop handle that wakes. Test idle, already stopped and busy.

## BUG-014 - Too few threads on the machine is a panic, not an error

Hygiene hunt: live, threads, always-on, program, files, tooling.

`Dictation::start_with` and `Owner::run` expect both threads to start, the second after `start` may already have returned.
`run_file` in `stt.rs` and `transcribe` in the bench's `score/run.rs` start theirs with `scope.spawn`, which also panics. The
engine's pool, capture and output return errors. In `output.rs`, if the second thread fails to start, the first is not joined.
Proposed: fallible start with the role and the system's reason, a ready signal, and cleanup of a partial start. Test a failure at each.

## BUG-016 - The roest readme's examples do not build with only the live feature

Hygiene hunt: live, files, tooling.

The readme's examples now run as doctests only when `live` and `wav` are both on, since gating each one would show in the published
page. What remains is that CI builds the docs only with all features. In the feature loop of `.github/workflows/linux.yml`, after
`cargo check`, add `cargo doc --locked -p roest --no-deps --no-default-features --features "$feature"`.

## BUG-023 - A dump can replace a file before the program has checked anything

Hygiene hunt: files, always-on, program.

`ROST_DUMP_WAV` is opened after capture starts and replaces whatever is at that path, such as a recording, config or model, before
models and settings are loaded. A failed start leaves an almost empty file. A test expects the replacement. It then records everything heard,
cancelled speech included, across gaps. Proposed: refuse existing files unless told otherwise, check against the inputs, and start after
everything else is ready.

## BUG-024 - A recording that never had enough speech can be kept

Hygiene hunt: always-on, program.

With a shortest speech longer than the longest recording, which the config accepts, `Limit` keeps the recording without the
speech check. So does a submit word at any setting. Faults and a lost microphone do check it. Refuse contradictory settings, and
decide what submit should do. Test limit, submit, cancel and loss on the same frame.
