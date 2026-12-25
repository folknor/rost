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

## LIS-012 - Slow logging, dump or screen can hold back capture

The program writes the WAV dump inside the receive, before the audio is passed on, and listener observations are logged on the
driver's owner thread, as is live-test's line that it is waiting for the wake word. A stuck disk or terminal can fill the queues. The overflow is
reported. A dump also contains refused chunks and joins audio over interruptions without marks, so a replay cannot always
repeat the live decisions, and the guide should say so. If capture is isolated, give each sink its own bounded queue and
report its losses.

## LIS-016 - Ctrl+C can wait while a microphone is reopened

Ctrl+C now interrupts the wait for sound, but opening a microphone is synchronous. During a reopen, shutdown can wait until the
sound server's own time limits run out.

## LIS-014 - A stuck log can delay shutdown through the player

`AudioPlayer::drop` in `playback/player.rs` joins its worker. The worker no longer logs while it holds the stop lock, so the
sound stops, but a log writer that blocks still holds up the join.
