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

## BUG-012 - After an internal failure, the first Ctrl+C counts as the second

Hygiene hunt: live, always-on, program.

`set_ctrlc_handler` in `crates/roest-dictation/src/lib.rs` takes an already set shutdown flag to mean a second Ctrl+C and exits with
130. The microphone's stopped path, the driver's drop, its owner and a panicking worker set the same flag. The user's first Ctrl+C
during a failure can thus skip all cleanup, such as finishing a dump, and leave child processes. `eprintln!` comes before the exit
and can block. Proposed: count signals in the handler alone. Test a fault followed by one signal, and two signals.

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

## BUG-015 - live-test can remove the wrong dictation from the screen

Hygiene hunt: live, program.

`Screen` keeps one display without a number. `Text` and `Cut` ignore the number, and `Ended` and `Abandoned` take whatever is
shown. If an older dictation is abandoned after a newer one has started, the newer text is cleared. The driver abandons older ones
first. Proposed: remember which one is active. Test started A, ended A, started B, abandoned A, text B.

## BUG-016 - The roest readme's examples do not build with only the live feature

Hygiene hunt: live, files, tooling.

`lib.rs` in `roest` includes the whole readme as doctests when `live` is on, but two examples use `roest::wav`, which `live` does
not bring. Links in the crate documentation also point to features that are off. CI runs doctests only with all features. Proposed:
gate each example by what it uses, and run docs and doctests per feature.

The same examples (live, files, program): the file example ignores `Abandoned`, and the microphone example discards the display
thread's failure.

## BUG-017 - Odd requests from the sound server can break playback

Hygiene hunt: always-on, program. Needs unusual server data.

`send_and_drain` in `pulse/play.rs` adds every requested byte count without a limit, also after the sound is finished. On 32-bit
that can overflow. A request that is not a multiple of four splits a sample. A sample rate of zero would panic in
`Duration::from_secs_f64`, though the decoder prevents that today. Proposed: count whole samples, capped by what is left, and a nonzero
rate type. Test zero, odd, huge, repeated and late requests.

## BUG-018 - probe-vad understates volume and mean on long files

Hygiene hunt: program, files.

`run_probe_vad` sums squares and probabilities in `f32`. At full scale the sum stops growing after 2^24 samples, about 17.5
minutes, so RMS is too low. Sum in `f64`, and compare with an exact answer.

## BUG-019 - Probes can report success when every inference failed

Hygiene hunt: always-on, program.

`probe-wakeword` drops the failure totals from `WakeDiag`, and `observe_scores` leaves failures out, so a failing model looks like zero confidence. The
VAD summary prints nothing when all frames in a window failed. `notes/todo.md` had noted that `probe-wakeword` does not say
how many inferences failed, as `rost` does. Proposed: print failures with the result, and fail if nothing succeeded.

## BUG-020 - transcribe succeeds when nothing was transcribed

Hygiene hunt: live, program, tooling.

`commands/transcribe.rs` fails only on `Abandoned`. If every piece failed, or `Done` never came, it exits with success. Failures go
to the log, which may be off. Proposed: a result with separate empty, partial and failed outcomes. Keep useful partial text. Test output,
log and exit status together.

## BUG-021 - The WAV writer can hide why a write failed

Hygiene hunt: files, always-on, program.

`write_samples` in `crates/roest/src/wav/writer.rs` runs `finalize(true)?` before it returns the original error, so a failed repair
replaces it. `finalize` removes the writer first, so a later write or finish after a failure can return success. Dropping ignores
errors. A file opened for appending gets a second header at the end, and a cursor that is not at the start gives a damaged file. In the program, a
failed dump is only a warning. Proposed: explicit open, full and failed states, both errors kept, and an exclusive new file. Test failing
write, flush, truncate, seek and header.

## BUG-022 - The general WAV header function overflows and accepts nonsense

Hygiene hunt: files, always-on, program.

The public `pcm16_header` multiplies any rate and channel count. The largest rate, or 32768 channels, panics with overflow checks and
wraps without. Zero rate and zero channels pass, and too many samples are cut silently. The program uses fixed safe values. Its only other caller is a test. Return an
error, or keep it for tests.

`parse` in the same module (files, program): byte rate and block alignment are ignored, so a header that claims one byte per frame is
read in pairs, and nothing after the first data chunk is checked, although `Truncated` promises more.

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

## BUG-025 - ydotool could write the dictation to røst's own output

Hygiene hunt: program, tooling.

`Typist::run` lets the child inherit both output streams, although a comment says its output goes to the log. A program named `ydotool`
that echoes its input would put the dictation in the terminal or journal. The hunters have no evidence that any real version does.
Discard the output, or read it with a limit and without the text. Test a child that echoes.

## BUG-026 - An error in the config can print the word list

Hygiene hunt: program, files.

`toml::from_str` puts the offending source line in its error, and `main` prints the error whatever the log level. A mistake in the vocabulary
line prints the user's names and words. Show the key, position and reason only. Test with a made-up private word.

## BUG-027 - Turning on previews can refuse settings that work for finals

Hygiene hunt: files.

The prompt has different room with and without timestamps: `prompt` in `decoding/plan.rs` allows it to fill the context, and
`check_contexts` in the loader wants a free place. With a context of six and a two-token text, the timed prefix fits exactly and
the untimed one fails. `Decoders::new` prepares previews first. Real models have far more room. Compute the capacity in one place,
and name the mode in the error.

## BUG-028 - Bench times are cut to milliseconds and can overflow

Hygiene hunt: live, search, files, tooling.

`items` in the bench's `score/run.rs` and `at` in `windows.rs` turn seconds into whole milliseconds, though the help says exact
seconds, and multiply by the sample rate in `usize`. On 32-bit that overflows after about 268 seconds. `windows` also adds before it
limits. Convert once with wide arithmetic. Test one sample, 300 s and very large values.

## BUG-029 - score can compare nothing, or the same thing twice, without saying so

Hygiene hunt: tooling, live, search.

- An empty answer key gives zero errors and never opens a model. A join length that fits no clips disappears.
- `--tail` with `--live` changes nothing, since pieces are at most 28 s. `reference/whisper-omissions.md` says so. In `windows`, the
  pieces run under the last tail setting only.
- A word ignored in one clip and required in another is removed from a correct joined text. The present key has no ignored words.
- `--clean` and live runs hide that a retry failed.

Refuse or label such runs, and print coverage. Test a correct text scored against itself.

## BUG-030 - The encode bench can time quantized work when f32 was asked for

Hygiene hunt: encoder.

The final audio projection follows the decoder's weight format, and `encode` includes it, but the bench sets only the encoder's
format. `--encoder-weights f32` on a q5_0 model thus still times a quantized projection, and the report names neither. Set or name
both, and test the report.

## BUG-031 - A diagnostic window is not the length it says

Hygiene hunt: always-on, program.

The three-second summaries in `vad.rs` and `wakeword.rs` always report 48000 samples. Whole frames straddle that, so the first covers
48128. Partial windows vanish at a reset or the end. A maximum of zero can also mean that nothing was classified. Report what was
covered, tried and failed.
