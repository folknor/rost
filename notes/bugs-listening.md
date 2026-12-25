# Bugs in capture, wake word and speech detection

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

From a reading of the source by the always-on hunter, with no program run. The weights are the hunter's. Paths under
`wake/`, `listen/`, `vad/` and `onnx/` are in `crates/roest/src`, the others in `crates/roest-dictation/src`. A frame is
512 samples, 32 ms. More on capture is in `notes/bugs.md`.

## LIS-001 - A cancel or submit word in the last partial frame is ignored

High for cancel.

**Claim.** `WakeWords` says that every detector gets all audio, and cancel discards the dictation.

**Failure.** `Listening::process` runs the models only on whole frames. `Listening::lost` resets the words before it takes
the partial frame, so those samples can join the final audio but never reach the word detectors, even though the score
could be computed. `run_probe_wakeword` feeds the last chunk directly, so two probes can disagree on one file.

**Witness.** The 16-embedding window scores at sample 45280, with 45056 in whole frames and 224 left. Put a cancel rise
there and end the file. The recording is kept as `EndOfInput` and the command can be transcribed. With 288 zero samples
added, the same embedding cancels it. An interruption has the same problem.

**Direction.** Separate clocks for words and speech. Give the real tail to the words before the reset, with their
priorities, and leave Silero unpadded. Decide what a last wake word without speech means. Test end of file, loss and a
completed frame.

## LIS-002 - Sound from before and after a suspend can be joined

High.

`audio.rs` promises contiguous audio between errors and says that suspend breaks it. `Watchdog` uses the boot clock only
as a deadline and never measures the sleep.

- 300 samples, one second of suspend, then 212 samples on the same socket: both are inside the two-second limit, and one
  frame joins them.
- `Connection::record` accepts audio before the uncork reply and keeps it in `pending`. The first boot clock reading is in
  the capture thread. A suspend between them, however long, passes, and the old packet is delivered as fresh.

Track suspend apart from missing packets, from before the uncork: compare boot and awake time, or handle the system's
sleep notifications. Carry it through setup, buffers and frame assembly. Keep the handling of a server that reports
suspension.

## LIS-003 - A trickle of samples keeps capture and Ctrl+C waiting

High under partial failure.

`Capture::recv` says that the wait is bounded, since the capture thread ends when audio stops. The watchdog counts packets,
while the consumer waits for a whole frame. One sample every 1.9 seconds renews the deadline, so more than 16 minutes can
pass without a frame. The recording limits count samples and do not help. If normal service follows, both sides are joined
without a report.

The first Ctrl+C sets the flag and unparks the main thread, but neither closes the socket nor wakes the receive.
`receive_until_shutdown` checks the flag only outside it. A second Ctrl+C exits without finishing a dump. With a silent
server the delay is bounded by the timeout.

Give capture a stop signal that interrupts the wait, and bound the time to usable audio while allowing normal bursts. Test
with the fake server and a shutdown between the first two samples.

## LIS-004 - A different wake word model can be accepted as a known one

High for unexpected files.

Both crate readmes promise that a different network is refused. The front ends and Silero are fingerprinted, but the
classifier uses `wake/classifier/read.rs`.

- `value_name` in `onnx/graph.rs` drops declared types and shapes. Jarvis with its input changed from [1,16,96] to 15 still
  loads and reports a window of 16. [1,96,16] or another element type does too.
- `Model::read` collects operator versions that `Classifier::read` never checks. Removing the last import (bytes 42 02 10 0d)
  succeeds. Duplicate attributes are accepted, and `Node::attribute` takes the first.
- `Reader::new` removes every node named Constant whatever its domain, before `Reader::take` checks the domain. A foreign
  operation supplying the normalization epsilon is replaced by its attribute, which is a different computation.
- In a nested verifier, matrices come from the outer graph and scalars from the local one, so a duplicate name is resolved
  by kind. ONNX forbids such shadowing, and `Graph::read` checks duplicates only within each graph and omits inputs.

Validate the supported export into one typed form before building the network: interface, versions, domain, attributes, and
one scope-aware lookup. Keep allowed dynamic dimensions explicit. One changed property per negative test. No new operators
are needed.

## LIS-005 - Invalid protobuf field numbers are skipped as unknown

Medium. `onnx/mod.rs` says that damage gives an error. `Fields::next` in `onnx/wire.rs` does not check the field number,
which must be 1 to 2^29 - 1. Two zero bytes added to a classifier become field zero, and the file loads. The same happens in
a nested message. Fingerprints usually catch it for the fixed networks. Check in the shared iterator, keep the offset, and
test both bounds beside a legal unknown field.

## LIS-006 - One bad sample hides the good audio around it

Medium. Mainly the standalone `WakeWords` API: the listener limits it to one frame.

`WakeWords::process` promises to report each score and failure, and its tests say that chunk size does not matter.
`FrontEnd::extract` checks the whole slice first and `process` resets on error, while the caller's clock moves by all of it.
With the threshold-zero Jarvis test, 32480 zeros and one NaN in a single call give no score. Split before the NaN, the rise
comes and then the failure. A bad first sample erases a long good rest. A later failure in the mel or embedding step
discards earlier results, and the error has no position. Report hops as they complete, then the failing interval, reset,
and resume. Keep the rule that a fault alone does not rearm a held word.

## LIS-007 - Splitting a clip can leave a last part of one sample

Medium. The whole-clip path, not live cutting.

`vad/policy/clip.rs` promises parts of at least a third of the maximum. `scored_ranges` reserves frames and shortens the last
one to the real samples only after cutting. With `ClipOptions::new(96 ms)`, scores 0.9, 0.9, 0.8, 0.9 and 1537 samples, the
parts are 0..1536 and 1536..1537, where a split at 1024 would meet both limits. Separately, the division rounds down when the
maximum is not a multiple of three, which should be said if intended. Compute the last allowed cut from real samples, and
test tails of 1 and 511 samples.

## LIS-008 - The no-speech timeout takes one frame too many

Medium at short settings.

`EndpointOptions` rounds down to whole frames, at least one. `Endpointer::advance` checks the limit before counting the next
frame, and `Recording::push` has already added it and honors a command on it. With a timeout of 32 ms, one quiet frame gives
no end. If input stops there, the reason is loss or end of input, and a submit on the next frame can keep a recording that
should be over. The default takes 157 frames, not 156, and a test expects 157. An attempt that loses its last evidence waits
one more too. Count first, then decide, still letting a started attempt finish. If intended, specify timing and priority.

## LIS-009 - At a tiny speech threshold even zero probability is not quiet

`Threshold::new(f32::from_bits(1))` succeeds, half of it rounds to zero, and the strict comparison in `verdict` then makes
probability zero unsure. This contradicts the comment that low thresholds still allow quiet, and affects skipping quiet pieces
and choosing pauses. Compare twice the probability instead, or refuse that end of the range.

## LIS-010 - Time conversions overflow for extreme values

`vad/frame.rs` limits a large frame count but `Frames::samples` multiplies it unchecked: 75 hours do not fit on 32-bit targets,
and `Frames::duration` panics or wraps. On 64-bit, `audio::duration` and `StreamPosition::time` overflow beyond about 585
years. These are API limits, not a risk to a normal session. Use seconds and remainder.

## LIS-011 - A stream that opens and dies at once is reopened without a pause

An operational observation. The two-second wait applies only to failed opens. A server that accepts each stream and then kills it
gives an endless loop of open, success line, interruption and reopen. Count a reopen as successful once audio arrives, and slow
down after repeated empty sessions.

The hygiene hunt adds a host without `CLOCK_BOOTTIME`: opening succeeds, the reading thread fails, and the same loop follows.
Check the clock at startup.

## LIS-012 - Slow logging, dump or screen can hold back capture

The program writes the WAV dump inside the receive, before the audio is passed on, live-test draws on the same thread, and
listener observations are logged on the driver's owner thread. A stuck disk or terminal can fill the queues. The overflow is
reported. A dump also contains refused chunks and joins audio over interruptions without marks, so a replay cannot always
repeat the live decisions, and the guide should say so. If capture is isolated, give each sink its own bounded queue and
report its losses.

## LIS-013 - The guide and the settings disagree

- *Device.* The program readme says that the first match wins and others are logged. `devices::matching` prefers an exact
  internal name and then the previous match. If [A,B] becomes [B,A], A is still chosen without a warning, and an exact name
  hides the others. An empty string matches every device, also when the default is another. Document the order and decide
  whether an empty string is allowed.
- *Model paths.* The general rule puts relative paths beside the config. `WordConfig::path_in` puts them under `models_dir`
  and always adds `.onnx`, even to an absolute path that has it.
- *Threshold zero.* The guide says that lower triggers more easily. At exactly zero every score is high, so a word rises once
  after warm-up, even on silence, and not again until a reset. A submit or cancel word is then in effect disabled.
- *Shortest speech.* The default of 250 ms becomes seven frames, 224 ms, but the comment in the config says that anything
  shorter than 250 ms does not count.
