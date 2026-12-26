# To the fylgja developers: long dictations

Written on 2026-12-24 against røst 0.1.0 and fylgja at about `c2f4f35`.

## Why the text comes late

Previews and pause drafts stop at 28 s (`policy::LONGEST_CLIP`). A longer dictation is transcribed from
the start once he stops, all of it. About 3.5 s of the 20 to 28 s is the silence wait and the send
delay. We expect most of the rest to be recognition, but nobody has timed it on the laptop.

The invented endings and, we believe, the broken character come from the same habit: the whole clip is
cut into windows of 30 s, and the last one can be a quarter second of near silence, which the model fills
with words. Claude can mostly see through that. The wait is what he notices.

## 1. Feed the driver while he speaks

`roest::live::Dictation` transcribes finished pieces while he is still talking, so only the last piece is
left when he stops. It gave none of the invented endings on your eight test dictations. It also
gives live text all the way, where yours freezes at 28 s.

- `Source::Whole { vad, threshold }`, one driver per recording. Your `Segmenter` stays in charge of the wake
  word, button, end of speech, calls and TV.
- Use the engine you have. `Decoders::new` wants an `Arc<Engine>`. A second engine brings a second full
  set of threads.
- Start when he qualifies or holds the button. Push the audio kept so far, then only what is new in
  `utterance()`, then the rest from `Frame::Finished`, and call `end_of_input`.
- `push` never blocks, so it belongs on the microphone thread. `feed` and dropping a driver can block, so
  they do not. To cancel, set the driver's own `Settings::shutdown` and drop it on another thread. After
  0.1.0 that flag is gone: take `Settings::stop_handle` before the start, call `stop`, and drop as before.
- Pass the text from `Done` through `apply_final`, once, with today's generation check. Reserve its place
  among the queued finals before listening closes, or an older text can be sent first.
- If a piece failed or sound was refused, send what there is and tell Claude that some is missing. It can
  ask him. Do not hide it with `render("")`.
- Turn off your own rolling previews for these, or the same sound is transcribed twice. Keep the pause
  drafts for short utterances, or those will feel slower than today.

## 2. Keep "stopp" fast

`Monitor::start` gives the stop checks two threads of their own beside dictation, but all three share one
engine, which gives nobody priority. With the driver, finals also run while he speaks, and 0.1.0
cannot pause them. The monitor keeps 1.6 s of sound and starts no new check while one runs, so a slow
check can also mean a "stopp" that is never heard.

Measure it before the change and after: during a long dictation and with a final running, in quiet and
over TV. Count the missed ones, and note the slowest. It did get worse (fylgja#61). After 0.1.0 the engine has
priority: give the stop checks `roest_whisper::Run::urgent(cancel)` where they give a `Cancel` today, also to
`Cleaner::transcribe`. Measure again with that.

## 3. Do not send what he has just stopped

The send countdown in `Capture::run`, and `finish`, do not look at whether a stop check is still
running. This is so today. Before sending, wait briefly for checks of sound from before that moment. Do
not wait for the monitor to be idle, which may never happen with a TV on.

## 4. Tell Claude that it reads speech recognition

We did not find it in `system-prompt.md`. One line is enough: his messages are transcribed speech, words
can be wrong or missing, the end can be made up, and it should ask when something important is unclear.

## Later

After the driver change, compare 12 threads with 4 pinned to the fast cores
(`EngineOptions::threads`, affinity set before the engine is loaded). The slow cores may hold the fast
ones back. That is a guess until it is measured.

The next røst release avoids most of the invented endings for whole clips too. You do not need to wait
for it.
