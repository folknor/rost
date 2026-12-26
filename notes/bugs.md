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
reproduced. The later entries come from the hygiene hunt and from later work. Each entry names who reported it.

## BUG-032 - A crash of the driver throws away finished texts that wait to be typed

Reported by the work on stopping the driver.

`typist` in `crates/roest-dictation/src/output.rs` skips every text once a stop is requested, and a panic of either driver
thread counts as one. The texts in its queue are complete and were spoken before the crash. `rost` then ends with the
panic, and they are gone with only "Interrupted before typing" in the log. It takes a panic in the listener or the decoder
while an earlier text is still being typed, which can take minutes for a long one. For Ctrl+C the program's readme promises
this. For a crash the root readme says only that `rost` stops with the panic. The behavior was kept on purpose when the
shared stop flag was replaced, and `nothing_that_waits_is_typed_after_the_driver_stopped_by_itself` holds it. Proposed:
type what waits before ending, since losing what the user said is ruled the worst this program can do.

## BUG-033 - After a crash of the driver the main loop can stay parked for up to 16 seconds

Reported by the work on stopping the driver.

The driver's stop is seen at once by whoever looks, but only `Stop::request` in `crates/roest-dictation/src/lib.rs` wakes
the main thread. After a crash that call comes from the output or display thread, when it has read the last update. If
the display of `live-test` is stuck writing to a blocked terminal it never comes, and the main loop finds out when its own
wait ends: 2 seconds while receiving or opening the microphone, up to 16 seconds in the pause of `Recovery::reopen` for a
flapping microphone. It takes a crash, a blocked terminal and a missing microphone at once. Found by reasoning in review,
not seen. Proposed: register the thread to unpark with the driver's stop state.
