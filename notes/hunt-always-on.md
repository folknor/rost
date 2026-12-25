# Always-on review

Static reading only. I traced capture through the listener, piece selection and the consumers of those decisions. The examples below are deductions from the code and existing fixtures, not results of running the program. Paths starting with `wake/`, `listen/`, `vad/`, `onnx/` or `live/` are under `crates/roest/src`. Program paths are under `crates/roest-dictation/src`. A frame here is 512 samples or 32 ms. In score examples S is 0.9, Q is 0.1 and U is 0.4 with the default threshold.

The highest impact cases are loss of dictated words on submit, loss of a cancel at the end of input, and capture accepting discontinuous audio. All three can produce an apparently successful final. There is no evidence in these cases that Whisper got the wrong answer for the samples it was actually given.

## 1. Submit can erase the dictation it was supposed to send

**High.** The program README says that without a pause the submit word stays in the text. `Kept::SubmitWord` and `Boundary::remove_last_word` also describe keeping uncertain audio. The code can delete everything even with perfect VAD scores and a correct submit detection.

In `segmentation.rs`, `Boundary::new` invents ten quiet frames before the recording. `last_word_start` scans backwards for ten quiet frames, adding `quiet_before` if it reaches the start of the open piece. It requires just one speech frame in the suffix and at most 62 total suffix frames. It has no evidence about where within the suffix the command began.

- After wake, give it 15 frames of dictated speech followed immediately by 15 of submit speech. On the last frame let submit rise. All 30 scores are S. The search ends with start and gap both zero, adds ten, and returns start zero. The recording has already qualified. `Recording::push` reports a successful removal, the audio is truncated to zero, `finish` returns Quiet and `TextState::seal` schedules no final. The user gets nothing. The existing test `the_submit_word_can_be_all_there_is` explicitly expects this for the indistinguishable 30-frame sequence.
- Even removing the synthetic initial gap would leave the same problem inside a longer recording. With 50 S, 10 Q, 15 S of dictation and 15 S of submit, frames 60 through 89 are all discarded. The pause separated two parts of the dictation. No pause separated the last part from submit. The two-second guard limits the amount lost, but does not identify a word. A failure or unsure frame inside that suffix can be deleted too.
- The converse also occurs. After 50 S, 10 Q and 20 S of submit, let the rise arrive after 10 more Q. The scan stops in trailing quiet with start still at the end. There is no speech after it, so the command stays despite the preceding pause.

The test establishes that the first behavior is deliberate. That makes the unconditional user instructions especially important to correct. Separate the decision to submit from a decision to destroy samples. If protecting dictated text is required, retain ambiguous suffixes unless there is independent evidence locating the command. With the current signals alone, document exactly what can be lost. Test both distinct intentions with the same score trace and check the actual final ranges, including across a cut.

## 2. A complete cancel or submit score can disappear in the last partial VAD frame

**High for cancel.** `WakeWords` says every detector gets all audio. The program says cancel discards the current dictation. The listener documents that an unfinished frame is not judged on loss, which is reasonable for Silero. That policy also suppresses a fully computable word decision, even at normal file EOF.

`Listening::process` calls `Models::frame` only on complete VAD frames. `Listening::lost` resets the words before taking the partial frame. It can append those samples to the final audio, but never gives them to the word detectors. `run_probe_wakeword` feeds the last short chunk directly, so two probes on the same WAV can disagree about a rise. This is independent of how the file was chunked.

For the 16-embedding window in `word_scores_do_not_depend_on_how_the_audio_is_cut`, scores end at 32480 + 1280*k samples. At k = 10 the end is 45280, with 45056 samples in whole frames and 224 left. Start the recording at the first wake, qualify it with speech, and put a cancel rise at 45280. End the file there. The listener keeps the recording as EndOfInput and can transcribe the command. Append 288 zero samples and the exact same embedding now cancels it. An interruption after the capture thread sends a tail has the same problem. There is no need to synthesize a single sample to compute the missed score.

Use independent clocks for the word and VAD decisions. At a minimum consume the real tail for words before resetting, apply the active command priorities, and leave Silero unpadded. Specify the outcome for a last wake with no following speech. Check the same trace at EOF, loss and with the frame completed. In ordinary full frames I found the intended order of cancel, submit, endpoint, then piece cut. A wake while active does not replace the recording.

## 3. Suspend can silently join two recordings

**High.** `audio.rs` promises contiguous audio between errors and says suspend breaks continuity. `Watchdog` uses CLOCK_BOOTTIME only as another deadline. It never measures how much of an interval was spent suspended.

- Send 300 samples, suspend for one second, resume on the same socket without a server suspension message and send 212 samples. Both timestamps can be comfortably inside the two-second idle budget. `read_audio` emits a single frame comprising both sides. The detector windows, speech evidence and recording all survive.
- There is also an unbounded blind interval. `Connection::record` allows audio before the uncork reply, saving it in `pending`. The first BOOTTIME reading is inside the newly spawned capture thread. Suspend after that early packet and before the thread takes its first reading. Even a long suspend can pass because setup uses Instant and the capture baseline is taken after resume. The pre-suspend packet is delivered as fresh. The existing queued-suspend test starts its clock before the jump and covers neither case.

Track suspend separately from packet starvation, starting before uncork. Compare elapsed boot and awake times with allowance for reading the clocks, or handle explicit system sleep notifications. Carry the continuity decision through setup, buffered messages and sample assembly. Exercise both examples with separately controlled clocks. Keep the existing behavior for a server that explicitly reports suspension.

## 4. A trickle of samples can stall capture and graceful shutdown

**High under partial failure.** `Capture::recv` says the wait is bounded by the capture thread ending when audio stops. The watchdog watches individual decoded packets, while its consumer waits for a complete frame. The two definitions of progress differ by a factor of up to 512.

A server delivering one float every 1.9 seconds keeps renewing the idle deadline. The capture thread can go over 16 minutes without sending one frame. The 5-minute recording cap and silence timeout count samples, so they give no wall-clock protection. Even if the short packets are followed by normal service, the stream joins the two sides without reporting a loss. Empty packets and control chatter alone do not do this.

The first Ctrl+C sets the flag and unparks the main thread. It does not close the capture socket or send to the crossbeam receiver. `receive_until_shutdown` checks the flag only outside the blocking receive. The socket shutdown in `Capture::drop` comes after that loop returns. A second Ctrl+C exits without normal dump finalization. With a completely silent server the ordinary delay is bounded by the first or idle timeout.

Give the capture owner a stop signal that can interrupt the wait independently of the next frame. Bound time to deliver usable audio, including cumulative shortfalls, while allowing normal server buffering and bursts. Test a trickle with the fake server and a shutdown between the first two samples.

## 5. The Pulse reader discards continuity information in frame headers

**Medium, unexpected server data.** `pulse/wire.rs::take_frame` reads only length and channel from the 20-byte header. It silently consumes the other twelve bytes. The writer itself specifies zero offset and no flags for ordinary contiguous data. `Recording::decode` even joins leftover bytes of a float across such a frame.

For a deterministic check, use two ordinary audio frames for the same channel and change the second header's relative offset to four bytes. The output remains bit-for-bit identical to appending those payloads with no gap. An unsupported payload flag is likewise accepted as ordinary float data. No error reaches `dictation.lost()`. Reject unsupported offsets and flags before decode, including while waiting for the uncork reply. This needs no new transport support.

The scope of this check matters. [PulseAudio's normal record sender](https://github.com/pulseaudio/pulseaudio/blob/master/src/pulsecore/protocol-native.c) uses zero relative offsets. I found no evidence that it routinely sends the example. Nor can checking headers establish end-to-end continuity. [PipeWire's Pulse server](https://github.com/PipeWire/pipewire/blob/master/src/modules/module-protocol-pulse/pulse-server.c) has a record overrun path that skips to the latest fragment, logs locally and queues ordinary audio. If no explicit indication reaches the client and its deadlines are met, this client cannot identify the exact gap. Limit the unconditional continuity claim to observable losses and distinguish a server limitation from ignoring an observable header.

## 6. Startup can announce readiness with an already dead capture and replay stale speech

**Medium.** Both `commands/run.rs` and `live_test.rs` open and uncork the microphone before loading the listener and loading and warming Whisper. The program README tells the speaker to wait for the ready message. Nothing drains the capture queue during initialization.

At 256 frames the queue holds 8.192 seconds. If initialization takes nine seconds with a working source, the next frame after capacity ends the thread with TooSlow. The program then announces listening, drains the old queue into the fresh driver and only afterwards observes the error and reopens. Speech immediately following the prompt can be lost. A wake and dictation recorded during initialization can be acted upon after the prompt. Even with fast startup, a fresh detector needs 32480 samples for the first Jarvis score, and the prompt does not mean it is warm. A very early phrase can leave the useful window before it is ever scored.

The overflow itself is reported. The defect is the readiness indication and the time interval it represents. Prepare the models first or keep capture corked until a consumer exists. Tie readiness to the current capture and detector state, also after reopening. Test with a delayed initialization and numbered frames on both sides of the prompt.

## 7. Classifier recognition checks a sequence of names but can accept a different model

**High for unexpected files.** Both crate READMEs promise refusal of a different network. The fixed front ends and Silero fingerprint the file with selected weights blanked. The variable classifier uses `wake/classifier/read.rs` instead. Several facts necessary to that decision are lost before or during matching.

- `onnx/graph.rs::value_name` discards the entire input and output type and shape. The installed Jarvis file declares x.1 as FLOAT [1,16,96]. Change 16 to 15 in that declaration, leaving the matrix intact. The same classifier still loads and reports a 16-embedding window. A declaration of [1,96,16] even keeps the flattened size but describes different axes. Changing the input element type has no effect either. The reader infers a window from the weights without checking the interface it claims to implement.
- `Model::read` collects opsets, but `Classifier::read` never consults them. Removing the final opset import from the installed Jarvis export (its last four bytes are 42 02 10 0d in hex) leaves the entire consumed graph intact and still succeeds. The reader also accepts duplicate attributes. For example two transB attributes with conflicting values can both pass the Gemm whitelist and `Node::attribute` silently picks the first.
- `Reader::take` checks domain, but `Reader::new` first removes every node spelled Constant regardless of domain. `Node::constant` treats any such node with a tensor value and one output as an ordinary constant, even with inputs. A different-domain operation supplying the normalization epsilon this way is silently replaced by its attribute. This is a path to different computation, beyond accepting irrelevant metadata.
- Nested verifier lookups are inconsistent. Matrices, offsets and gains always come from the outer graph, scalars and reshape shapes from the local graph. A duplicate local matrix under an outer name is ignored. `Graph::read` checks duplicate definitions only within each graph and omits graph inputs. The [ONNX IR rules](https://onnx.ai/onnx/repo-docs/IR.html) prohibit nested shadowing. Such a damaged file should fail instead of having its ambiguity resolved by the category of the weight.

Validate the supported export forms into one typed representation before constructing a native network. Check declared interfaces against inferred dimensions, operator versions, domain and attributes, and resolve names through one scope-aware lookup. Keep any allowed dynamic dimensions explicit. Use one changed property per negative fixture. This does not require implementing additional ONNX operators.

## 8. Invalid protobuf field numbers pass as unknown extensions

**Medium.** `onnx/mod.rs` says damage gives an error. `Fields::next` in `onnx/wire.rs` checks varint length and wire type but returns key shifted right three without checking the field number. The [protobuf field number range](https://protobuf.dev/programming-guides/proto3/#assigning) begins at one and ends at 2^29 - 1.

Append two zero bytes to a valid classifier. The first becomes field zero with wire type zero, the second its value. The model reader skips it and the classifier loads normally. The same two bytes in a nested message with adjusted length are also skipped. Fixed-network fingerprints usually catch the changed bytes separately. Check the key in the common field iterator before dispatch and preserve the byte offset. Test both invalid bounds alongside a legal unknown field.

## 9. A bad sample can suppress arbitrarily much good audio in standalone word detection

**Medium.** `WakeWords::process` promises to feed the detectors and report each score and failure. Its tests pin independence from chunk size on clean input. `FrontEnd::extract` validates the entire slice before consuming any hop and `process` resets on error. The caller advances its clock by the entire length regardless.

Use the existing Jarvis threshold-zero fixture. Pass 32480 zeros followed by one NaN in a single call. There is no rise and no score. Pass the exact same sequence split just before the NaN and the caller sees the first rise and then the failure. A bad first sample similarly erases a long valid suffix. A later mel or embedding error also discards earlier results accumulated in the local vector. The error reports no position within the failed chunk. The listener bounds this effect to a VAD frame, so this is principally a standalone API defect. Even there a bad sample after a complete hop can mask that hop.

Report successful hops as they complete, then the failing interval, reset the windows and resume on valid audio. Preserve the documented rule that an inference fault by itself does not rearm a held word. Compare positions, rises and failures across different partitions of the same damaged stream.

## 10. Clip splitting can return a one-sample last part

**Medium.** `vad/policy/clip.rs` promises parts at least a third of the maximum. `scored_ranges` reserves a number of frame slots, then shortens the last slot to the real sample count only after cutting.

Use `ClipOptions::new(96 ms)`, four speech scores [0.9, 0.9, 0.8, 0.9] and 1537 samples. The maximum is three frames and the minimum one. The only stretch qualifies. The search considers the first three frames, skips index zero and selects the lowest score at index two. The result is 0..1536 and 1536..1537. A split at 1024 would meet both bounds. All samples are accounted for, but the last part cannot provide the promised context. Independently, integer division rounds a nonmultiple of three down, which should be explicit if intended.

Compute how late the penultimate cut can be from the actual remaining samples, then align the cut. Include partial tails in the length property test, especially one sample and 511 samples. This is the public whole-clip path, separate from live piece cutting.

## 11. A forced cut at the very end can orphan the partial frame

**Medium contract mismatch.** `live/mod.rs` says less than a frame at the end goes with the last piece. In whole-input mode feed 875 whole speech frames with the unique minimum at the last frame, still above threshold, then 511 more samples and EOF. `Boundary::cut` seals the entire 28 seconds as forced. The new open piece has no scores. At EOF `Boundary::finish` appends 511 samples but marks their range Quiet because there are no whole scores. `TextState::seal` drops that range. The preceding request remains exactly 448000 samples long. The tail exists in memory but no decoder receives it.

This differs from the ordinary partial frame extending an audible piece. The code explicitly considers a tail alone too short. If the public promise is retained, defer confirmation of a cut exactly at the current end until the next frame or EOF disambiguates it. Otherwise state the exception. Test the ranges actually handed to jobs, since inspecting only the retained audio vector misses it.

## 12. The no-speech timeout consumes another frame and can change the outcome

**Medium at short configured times.** `EndpointOptions` specifies whole frames rounded down with a minimum of one. `Endpointer::advance` checks for an expired onset limit before counting the next frame. `Recording::push` has already appended that next frame and will honor a command on it.

Set no-speech timeout to 32 ms and give one Q. The endpointer returns None. If input stops there the listener reports loss or EOF instead of NoSpeech. On the next frame a submit rise wins and can keep a recording that should already have ended. With no command the default takes 157 quiet frames (5024 ms), although the converted limit is 156. The existing test expects 157. An expired attempt that loses its last evidence similarly waits another frame. This is distinct from intentionally allowing an attempt already under way to qualify.

Evaluate expiry after counting the last allowed frame and after deciding whether an attempt is still alive. Test the exact boundary, a start on the last allowed frame, a lapsed attempt and a command on the following frame. If the extra frame is intentional, specify that timing and priority explicitly.

## 13. Committed text can appear before any positive speech decision

**Medium.** `live/mod.rs` says nothing is shown before speech is detected. `Boundary::preview` requires Speech, but `Boundary::cut` accepts any non-Quiet score, including Unsure and Failed, and `TextState::snapshot` publishes a completed cut without checking for speech.

In whole-input mode or with a long onset timeout, give 875 U frames and keep the input open. There is no Speech verdict, yet a forced piece is submitted. If the decoder returns nonempty cleaned text, the owner publishes it as committed, even with previews disabled. This can also occur with actual spoken audio and a high configured threshold. This is a difference between evidence required to display and evidence required to retain for finals. Gate display separately if that guarantee is wanted, or restrict the statement to tentative previews. A scripted successful cut reply is enough to test it.

## 14. Live-test can hide failed pieces and describe text it never displayed

**Medium.** `live_test.rs` promises the final text that production types. `Display::show` compares and draws only committed and tentative strings, ignoring `Snapshot::gaps`. A failed cut between two successes is invisible while speaking. A gap-only change does not redraw at all. At Done the comparison reconstructs the earlier display with `committed_with(GAP_MARK)`, which can say the user already saw a marker or suppress a real difference. The driver also suppresses a first snapshot consisting solely of gaps in `Owner::publish`.

If all pieces fail, `Screen::handle` prints the result of render, including markers, while `output::spawn` and probe-dictation check `has_text()` and type nothing. Production does log the failures. The program README's promise to type a marker needs that exception. Use the same rendering decision for the real display, its later comparison and the production summary. Test success, failure, success and failure alone.

## 15. Live-test ties final delivery and reported latency to microphone reads

**Medium.** The root README describes handing over completed work while no audio comes. The driver does so, but `live_test::run` only polls updates from the refresh closure in `microphone::listen`. On interruption it sends lost and immediately calls reopen. A server that accepts but stalls authentication can hold that thread for five seconds. A successful reopen can also wait five seconds for first audio. During the wait an Ended and Done pair can sit unread. `Screen` timestamps Ended when drained, so both can be shown together with a reported final delay near zero even if transcription took seconds. Shutdown can leave both unread. The comment in `output.rs` saying live-test drains finals at end of input is inaccurate. It stops capture and drops the driver without a final drain.

Use a screen consumer independent of capture and retries, with timestamps at the events being measured. Retain intentional Ctrl+C abandonment. Test a completed job while the replacement server withholds its first packet. Production already has an independent output thread.

## 16. A dead typing thread is silently treated as a working one

**High impact, conditional on thread failure, outside the listener.** `output::spawn` logs that the dictation was queued before calling `typing.send(...).ok()`. If the typist unwinds, its only receiver disappears. Every subsequent send fails immediately, and capture, recognition and the success log continue indefinitely. The join reporting the panic occurs only after the updates stream ends. If the output thread itself exits, the driver's update sends also discard disconnection and the program checks the join only after capture stops. This concerns an actual thread failure, not a normal ydotool error, which is logged.

Make loss of either required consumer visible to the main loop immediately and stop accepting dictations that cannot be delivered. Check every handoff before reporting it as successful. Inject a receiver exit before the next Done and check for a visible terminal error. Do not automatically retype work whose delivery is uncertain.

## Smaller discrepancies and operational observations

- **Microphone loss.** The program README says it types what it heard. `Listening::lost` abandons a wake-based recording below the qualification minimum, even with six clear speech frames and a nearly complete seventh. Only whole frames count. The library README and listener tests describe this correctly. The program guide should state the condition. The default 250 ms minimum becomes seven frames or 224 ms, so its config comment that anything shorter than 250 ms does not count is also inaccurate.
- **Device matching.** The program README says the first match wins and the others are logged. `devices::matching` prefers an exact internal name and otherwise promotes the previous match. After a list changes from [A,B] to [B,A], a shared substring still selects A without a warning. An exact name also suppresses the alternatives. An empty configured string matches every device, selecting the first usable one even when the server default differs. Document the precedence and decide whether an empty pattern should be accepted.
- **Classifier paths.** The program README's general rule puts relative paths beside the config. `WordConfig::path_in` always resolves a relative model path under models_dir and always appends .onnx, including for absolute paths already ending in .onnx. The test for custom/thank_you explicitly pins the different base. Give the path exception and extension convention in the guide.
- **Zero threshold.** The guide describes 0 to 1 and says lower triggers more easily. At exactly zero every successful score is high. The first after warm-up rises even on silence, then there is no second rise until a stream reset. A submit or cancel word whose first rise happened while idle is effectively disabled thereafter. This follows the tested edge rule. Call out this exceptional setting.
- **Time conversion.** `vad/frame.rs` saturates a large frame count, then `Frames::samples` multiplies it unchecked. On 32-bit targets even a representable 75-hour duration (8437500 frames) needs 4320000000 samples. `Frames::duration` panics with overflow checks or wraps, though Duration can hold the answer. On 64-bit targets `audio::duration` and `StreamPosition::time` overflow the nanosecond product for durations beyond about 585 years, including conversions of public extreme inputs. These are arithmetic API cases, not an imminent failure of a normal microphone session. Compute duration using seconds and remainder and make unrepresentable sample counts explicit.
- **Very low VAD thresholds.** `Threshold::new(f32::from_bits(1))` succeeds. Half that value rounds to zero. The strict comparison in `verdict` then makes even probability zero Unsure. This contradicts the comment that low thresholds still admit quiet. It affects quiet-piece skipping and pause selection. Compare twice the probability with the threshold in the low range or exclude that endpoint.
- **Diagnostics and backpressure.** The program writes the WAV dump synchronously inside recv before pushing audio, runs live-test terminal output on the same thread, and logs listener observations synchronously on the owner. A stalled sink can fill the capture queue or driver budget. The ordinary overflow paths do report loss. A dump includes refused chunks and joins across interruptions without reset metadata, so replay cannot reconstruct live decisions in these cases. The CLI guide should qualify the replay comparison. If isolating capture, give optional sinks their own bounded handoffs and make their losses explicit.
- **Reopen churn.** The two-second retry wait applies only to failed opens. A server that acknowledges every uncork and immediately kills each stream drives an unlimited open, success log, interruption and reopen cycle with no wait and no useful samples. Count recovery as successful after audio progress and back off repeated empty sessions. This is an operational observation, not a request to change the retry interval for an ordinary unplug.
- **Shutdown window.** The production shutdown check in `output::typist` precedes command construction, logging, memory-file preparation and descriptor cloning in `ydotool.rs`. A Ctrl+C during that work can still be followed by a new spawn even though the README limits the exception to a command already begun. Move the dispatch decision next to spawn and define how it is ordered against shutdown. A controlled pause before spawn exposes the difference.

## Boundaries checked

The shared front end advances by 1280 samples with 480 retained, skips four initial mel rows and first emits at 13280 samples. The 16-frame classifier then reaches 32480. On clean full frames the listener's one-bit-per-role summary cannot merge two embeddings. Ordinary loss resets edge state, whereas inference failure retains the last successful edge and clears the affected window. The Silero stream resets recurrent state on a rejected frame. Its network fingerprint deliberately excludes selected raw weights and the file fingerprint includes them. I did not count acceptance of different finite trained weights alone as a defect. The two silence passes check for inference errors, not model accuracy.

I found no need to combine the wake and VAD networks or alter Whisper's algorithms to address the principal losses. The important separation is between audio continuity, evidence available at each sample position, and permission to discard recorded audio. Those decisions currently depend on packet arrival, VAD frame completion and an inferred command boundary in ways the public descriptions do not expose.
