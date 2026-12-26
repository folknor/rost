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

## BUG-033 - After a crash of the driver the main loop can stay parked for up to 16 seconds

Reported by the work on stopping the driver.

The driver's stop is seen at once by whoever looks, but only `Stop::request` in `crates/roest-dictation/src/lib.rs` wakes
the main thread. After a crash that call comes from the output or display thread, when it has read the last update. If
the display of `live-test` is stuck writing to a blocked terminal it never comes, and the main loop finds out when its own
wait ends: 2 seconds while receiving or opening the microphone, up to 16 seconds in the pause of `Recovery::reopen` for a
flapping microphone. It takes a crash, a blocked terminal and a missing microphone at once. Found by reasoning in review,
not seen. Proposed: register the thread to unpark with the driver's stop state.

## BUG-035 - The `live` benchmark can print a busy share above 100 percent

Reported by the work on clocks and waits.

`report` in `crates/rost-bench/src/live/mod.rs` divides the time of all transcription jobs by the time until the final text
was there, or by the length of the recording if that is longer. `replay` in `live/clock.rs` waits for the driver before it
adds up the jobs, on purpose, so that a preview that is still stopping is counted too. Such a job can go on after the final
text, and its time is then in the sum but not in the span it is divided by. It takes a preview that is cancelled late and is
slow to stop, close to the end, on a machine that is busy nearly all the time. Found by reading in review, not seen. Only the
line printed without `--json` has the share; the JSON record gives `busy_us` alone, which is right. Proposed: measure the
span until the last job has ended.

## BUG-036 - A piece with only very soft speech is dropped without being transcribed

Reported by the work on starting the final in the pause.

`Boundary::finish` and `Boundary::cut` in `crates/roest/src/segmentation.rs` give a piece no transcription if every
frame of it is clearly quiet (`Verdict::Quiet`, below 0.35 at the default threshold). Whisper sometimes hears words that
the detector scores between 0.1 and 0.35, as measured with last words turned down by 25 dB. At the end of a piece that
has other sound such a trace is now kept (`TRACE`), but a piece that has nothing else is still dropped whole. It takes a
recording that is cut in a pause and followed only by very softly spoken words, or a dictation that is whispered from
start to end. Whether transcribing such pieces brings more words than made-up text is not measured. Whisper invents
text for room sound, so it needs a trial.
