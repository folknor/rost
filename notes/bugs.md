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

## BUG-002 - Finished text can wait behind queued audio

Reported by live.

A cancel now works until `Done` is sent, however much is queued. What remains is finished work: `Owner::drive` processes one
whole audio vector and buffers its events before it publishes or dispatches. `Completed` can sit behind up to 30 s of
queued audio plus the chunk already taken, even with an idle worker. That is audio duration, not wall time. A large push can
pass several events without starting a final that is ready. Proposed: split owner work at groups of frames and dispatch
ready work at events. Keep the order of accepted audio, loss and end, and a wakeup for completions when no more input comes.

## BUG-003 - A slow display can cost the dictation

Reported by live.

When the 8 MiB text budget is full, the driver calls `live.cancel` and ends the dictation as
`Abandoned(ConsumerLag)`. A slow consumer with previews can lose a dictation that would have finished without them.
Proposed: separate reliable lifecycle events and finals from tentative views that can be merged. Preserve committed
text, gap markers and the last snapshot delivered before the end, so that `Done.shown` never names a dropped view.

Turning previews off does not help, since each snapshot carries all committed text: 300 updates that each add 200 bytes cost
at least 9,030,000 bytes. `Dictation::run` reads while it feeds, so files no longer hit this. A view larger than the budget
fails even with an empty queue, so the description "the updates were not read" is not accurate.

## BUG-013 - Joining the driver, or only setting its shutdown flag, can wait forever

Hygiene hunt: live, threads, program.

The owner and worker both hold a sender to the mailbox. `Dictation::join` before `end_of_input` waits without closing the input.
Setting `Settings::shutdown` does not wake an idle owner, even if it was set before the start. Drop does wake it, as the
documentation of the flag says. Proposed: a finishing call that closes the input itself, and a stop handle that wakes. Test idle, already stopped and busy.
