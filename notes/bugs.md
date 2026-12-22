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

Filed from the hygiene hunt (scopes app-host, app-pipeline, wake, whisper-engine,
whisper-kernels, vad-onnx, live, bench-tooling). The hygiene findings are in
`notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md`
and `notes/hygiene-bench.md`. Unverified: hunters read the code and did not run it.

The entries from BUG-101 on were filed from the design hunt (scopes
whisper-kernels, whisper-model, vad, wake-listen, live, cli-io, cli-app, bench),
whose structural findings are in `notes/structural.md` and `notes/consolidations.md`.
Each entry names the scope reports it came from, in parentheses. Unverified:
hunters read the code and did not run it.

## BUG-107 - A failed reaper spawn makes every later dictation fail with a message that says "yet"

`Reaper::failed` in `ydotool.rs` is permanent: once spawning the reaper thread
fails, every later dictation fails with "Previous ydotool process could not be
reaped yet", for a state that never clears. Suggested: a typed
`TypeError::Stuck` with an honest message, or a retry of the reaper join.
(cli-io 3.4)

## BUG-109 - `probe-vad` on an empty WAV reports NaN RMS

`run_probe_vad` guards the average against an empty recording but not
`global_rms`, which comes out as 0/0. (cli-app lateral)

## BUG-114 - `probe-wakeword` leaves out the failure totals

`WakeDiag::observe` logs the first failure in each run of failures, also in the
probe. But `run_probe_wakeword` discards `WakeFaults`, so it never says how many
there were, as the main loop does. A diagnostic improvement that can wait.
(cli-app lateral)
