# To do

Findings from the hunts are in `performance.md`, `hygiene.md` and `bugs.md`, each problem in one place. Everything
else is here. Remove an item when it is done. If something is left alone on purpose, say why in a comment
in the code and remove it here.

## Needs the user or a machine

- **plantasjen: does ydotool type æ, ø and å?** By the source of 1.0.4 it does not, and røst would log
  success. Parked by the user.
- **plantasjen: a real microphone.** Unplug it while idle and during a dictation, plug it in again, and check
  that røst types what it heard and hears the wake word. Also suspend the machine during a dictation: the recording
  should end there. That has only been tried on a clock that a test moves.
- **Should bf16 be the audio cache on the Xeon?** It takes 5 to 9 percent off a transcription there, but gave a few more
  invented words on the dialect clips. The user decides.
- **kdbrain, at the next opportunity:** more rounds of `transcribe-rost` with small from `eac3566` to `15a57ac`. The encoder got
  faster there and whole transcriptions seemed 3 percent slower, in one round.
- **Speed still to measure here:** live text with previews across `5600f26`, previews with a draft and `transcribe` with
  small and medium across `ceecb10`, and three rounds of `brokkr bench wake` from `4baa233` to `30e3341`, on bygg too.
- **When comparing versions at the end of the round**, fill these gaps in the measurements:
  - From `eac3566` to `cf65693`, time `encode` on npsc-window and check `transcribe` times and digests on
    npsc-short and npsc-window with 12 threads. Compare `attention-encoder-v2` with AVX and AVX2 at 6 threads.
  - From `15a57ac` to `2e660d9`, store a `brokkr bench vad` comparison on bygg. Include the new Fourier test in the
    browser run and check both x86-64 and sandybridge builds in the release workflows.
  - From `2e660d9` to `45cb46e`, compare preview ages, gaps and `final_after_end_us` in `brokkr bench live`
    here. The timing of urgent calls on one engine did not exercise the driver.
- **bygg: `rustup target add wasm32-unknown-unknown`**, which `brokkr check` needs since `f8ff4d2`. Not checked there.
- **The answer keys** in `recordings`, `recordings/second` and `recordings/dialect` have an older form than
  `rost-bench score` reads: the language code `nb`, fields it refuses and no digests. So scoring those folders as
  documented fails, and each run needs converted copies.
- **The customer's delivery** must include `THIRD-PARTY-NOTICES.md` of `roest-whisper` and, if it is used, of
  `roest`. Hey Jarvis is licensed for non-commercial use only.
- **Nordlyd**, the National Library's newer Norwegian model. The user said no to trying it on the recordings on
  20 December. See `research/nordlyd.md`, on bygg only.
- **Accuracy and speed after the nine waves of fixes**, on bygg or plantasjen. Score small and medium with `rost-bench score`, and run the
  `kernel`, `encode`, `transcribe` and `live` benchmarks, against `975440f`, the commit before them. Beam endings, pauses,
  recovery, sums of probabilities and layer normalization can all change words. New checks of broken arithmetic and rewritten
  kernel entries can change speed. The digests of the kernel cases should be the same but for `log-sum-exp`. After those waves
  came `c53e1c4` on cancelling, `e5f5223` on the thread pool, `980adbf` on the decoder's rows, `004fdfd` on the full-context
  retry and `84c2233` on the caches. They were meant to keep every word, so compare the digests of `transcribe` across them, and the speed, which nobody
  has measured. `3a17b24` on bad samples also makes the pause search compute in `f64`, which can change a cut, and so words,
  in rare close cases. `db376ff` on clocks changed the checks in the thread pool's waits, and gave the `live` benchmark a new
  version that measures differently, so its results from before and after that commit are not the same thing. `5600f26`, which
  leaves out silence after the last sound, and `ceecb10`, which rounds probabilities differently, can both change words.
  `975440f`, `790950b` and `37bfd50` have been scored, and `349b74c` against `37bfd50`, see `reference/performance.md`.
- **Three more words missing with medium in the dialect clips**, 7 in place of 4, from `37bfd50` to `349b74c`. Score `5600f26`
  and its parent to see if leaving out the silence loses them, and try a longer end if so.
- **A microphone after `9177af4`**, where the reader feeds the driver without a relay. Dictate, unplug it and plug it in again.
  Only tested against a made-up sound server.
- **Can a full piece and a cut soon after it end a dictation on a slow machine?** Since `964e15a` a dictation ends as overflowed
  when 30 s of sealed sound waits. Both models kept up on kdbrain for 3.5 minutes, but one piece alone was 27 s, and medium
  needs about 7 s for it. A cut with more than 3 s in that time would reach the limit. Not seen, found by reasoning.
- **A real sound server, PulseAudio and PipeWire.** The code that reads its messages was rewritten and has only met the fake
  server. Try `rost devices`, a dictation, the wake sound, a chosen speaker, unplugging the microphone, and restarting the server.
- **The submit word with a live microphone.** Say it after a pause, straight after speech, and alone right after the wake
  word, and see in the log what was removed and why. The check that listens again was tried on seven recordings of one
  person only, the same ones its values were chosen on.
- **A real terminal.** `brokkr run live` with a long dictation, a narrow window and a resize. Ctrl+C once and twice while typing.
- **Before 0.2.0:** run the release workflow, which has new steps that have never run on GitHub, and put the date in the
  changelog.
- **A verified SHA-256 of `20170110-095504.wav`** from NPSC 1.1, to pin in `brokkr.d/speech/npsc.sh`. The script now
  asks for one, since nothing else shows that the source is the right recording.
- **Two compiler bugs on bygg**, rust-lang/rust 165204 and 164295, can hit any project. Drop this when the
  installed nightly has both fixes.

## Maybe later

- Measure words lost to the speech detection, with silence, noise and low volume added to the NPSC clips and
  the user's recordings. As they are, the user's recordings lose no more words through the live driver than as
  whole clips. `.plans/score/rescore.py`, on bygg only, scores them.
- Measure memory and speed of several transcriptions at once on one engine. It keeps one spare workspace.
- A tool that downloads the models into `models/` and checks them. The user: not now.
- ARM kernels only if someone needs them.
- Ending a window early to avoid a scrap can lose words at its start. Decoding it as before first, and
  keeping the earlier end only if no words are lost, would catch that. See "When a scrap is left at the end"
  in `reference/whisper-omissions.md`.
- Ideas from other engines: a token limit from the length of the clip, phrase boosting, showing live words
  only once the beams agree.
- Keep the text of a dictation that could not be typed. Today only the journal says that it failed.
- Diagnostics that tell useful work from wasted work: predictions that were discarded, audio repeated across
  previews, partial work before a cancellation, and notes from the cleaner about text that never became final.
- A plain mode for `live-test`, without colours, bells and redrawing, for redirected output and simple terminals.
- Let a caller of the engine choose the random numbers used in retries, with today's fixed ones as the default.
- An estimate of the engine's memory before loading, a budget, and a limit on concurrent transcriptions. Audio
  caches reserve the model's whole context even for short clips, and each concurrent call can add a workspace.
- A setting for the number of threads in the program, and fuller CPU detection: the count with its source and
  reason, cache groups, core kinds and NUMA, and thread names that tell engines apart.
- Check at startup that `ydotool` exists, which version it is, and that its daemon can be reached.
