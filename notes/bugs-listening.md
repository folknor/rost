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

## LIS-006 - One bad sample hides the good audio around it

Medium. Mainly the standalone `WakeWords` API: the listener limits it to one frame.

`WakeWords::process` promises to report each score and failure, and its tests say that chunk size does not matter.
`FrontEnd::extract` checks the whole slice first and `process` resets on error, while the caller's clock moves by all of it.
With the threshold-zero Jarvis test, 32480 zeros and one NaN in a single call give no score. Split before the NaN, the rise
comes and then the failure. A bad first sample erases a long good rest. A later failure in the mel or embedding step
discards earlier results, and the error has no position. Report hops as they complete, then the failing interval, reset,
and resume. Keep the rule that a fault alone does not rearm a held word.

## LIS-008 - The no-speech timeout takes one frame too many

Medium at short settings.

`EndpointOptions` rounds down to whole frames, at least one. `Endpointer::advance` checks the limit before counting the next
frame, and `Recording::push` has already added it and honors a command on it. With a timeout of 32 ms, one quiet frame gives
no end. If input stops there, the reason is loss or end of input, and a submit on the next frame can keep a recording that
should be over. The default takes 157 frames, not 156, and a test expects 157. An attempt that loses its last evidence waits
one more too. Count first, then decide, still letting a started attempt finish. If intended, specify timing and priority.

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

## LIS-014 - A stuck log can delay shutdown through the player

`AudioPlayer::drop` in `playback/player.rs` joins its worker. The worker no longer logs while it holds the stop lock, so the
sound stops, but a log writer that blocks still holds up the join.

## LIS-015 - The gap counter of an attempt never stops growing

`gap` in `vad/policy/attempt.rs` keeps counting after the speech is reset. On 32-bit targets it could overflow after about
4.4 years of silence in one attempt.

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
