# Hygiene: the røst binary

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

Filed from the hygiene hunt. This file covers `src/`: the audio host layer, config, the pipeline, wake words. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## APP-015 - Typing failures and a dead worker are told only to the journal

The typist thread in `output.rs` logs `Failed to type the dictation` at error
level and moves on. The user is looking at a window, not the journal, and gets
no sound or notification, and the text is not kept anywhere. The doc is right
that it must not be retyped, but it could be saved. If the dictation driver's
owner or worker thread panics (an engine bug, say), the driver panics at drop
and the program ends, but until then `push` keeps accepting audio that nobody
reads and the output thread sees the updates stop, with nothing said. A
dictation abandoned because audio was refused (`OVERFLOW`) does not say how
much audio was thrown away. Suggested: write lost text somewhere the user owns
(`$XDG_STATE_HOME/rost/lost.txt`) or play an error sound; have the driver report
a dead thread as a terminal update and refuse `push`. (app-pipeline 3.4, 4.1)

## APP-018 - Verify the ydotool CLI and typing budget

The output worker polls child status against a deadline every 10 ms. A
child-exit notification could remove that polling. The byte-based budget
is calibrated for ydotool 1.0.4 defaults. Confirm supported versions and
choose whether to pass timing explicitly or detect it at startup. Verify
that `ydotool type --file -` works with the required keyboard layouts and
Norwegian letters. The test suite exercises stdin and deadlines with shell
commands. It does not exercise the installed ydotool CLI. The memfd
capability is checked when typing begins. Consider startup validation if
unsupported kernels are in scope. Audio deadlines live in W7 paths.

## APP-051 - Decide whether finished dictations can be withdrawn

Finished dictations are queued in FIFO order and the app logs when one is
queued for typing. Window focus can change before or during typing. Decide
whether the user should be able to withdraw a finished dictation and how to
identify it. Exercise any new policy with two dictations and a delayed worker.
