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
- **kdbrain, when it is back:** run the `roest-whisper` tests. Then time bf16 against f32 audio caches, medium
  against whisper.cpp, and live text with small and medium. The commands are in `brokkr.d/bench.toml`. Also time
  `transcribe` with small and medium at 6 threads across `ceecb10`, and for `5600f26`: how long a final takes against
  the 0.8 s head start, how much work goes into finals of pauses that were not the end, and how much those delay the
  previews when speech resumes.
- **Speed still to measure here:** live text with previews across `5600f26`, previews with a draft and `transcribe` with
  small and medium across `ceecb10`, and three rounds of `brokkr bench wake` from `4baa233` to `30e3341`, on bygg too.
- **When comparing versions at the end of the round**, fill these gaps in the measurements:
  - From `eac3566` to `cf65693`, time `encode` on npsc-window and check `transcribe` times and digests on
    npsc-short and npsc-window with 12 threads. Compare `attention-encoder-v2` with AVX and AVX2 at 6 threads.
    The encoder change still needs a run on kdbrain.
  - From `15a57ac` to `2e660d9`, store a `brokkr bench vad` comparison. The detector changes have not been
    tried on bygg or kdbrain. Include the new Fourier test in the browser run and check both x86-64 and
    sandybridge builds in the release workflows.
  - From `2e660d9` to `45cb46e`, compare preview ages, gaps and `final_after_end_us` in `brokkr bench live`
    here and on kdbrain. The timing of urgent calls on one engine did not exercise the driver.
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
- **kdbrain: does transcription keep up?** Since `964e15a` a dictation ends as overflowed when more than 30 s of sound waits to
  be transcribed.
- **A real sound server, PulseAudio and PipeWire.** The code that reads its messages was rewritten and has only met the fake
  server. Try `rost devices`, a dictation, the wake sound, a chosen speaker, unplugging the microphone, and restarting the server.
- **The submit word with a live microphone.** Say it after a pause, straight after speech, and alone right after the wake
  word, and see in the log what was removed and why. The check that listens again was tried on seven recordings of one
  person only, the same ones its values were chosen on.
- **A real terminal.** `brokkr run live` with a long dictation, a narrow window and a resize. Ctrl+C once and twice while typing.
- **The next release must be 0.2.0.** The API of the libraries changed, and natle takes any 0.1. Run the workflows, which have
  new steps that have never run on GitHub.
- **A verified SHA-256 of `20170110-095504.wav`** from NPSC 1.1, to pin in `brokkr.d/speech/npsc.sh`. The script now
  asks for one, since nothing else shows that the source is the right recording.
- **Two compiler bugs on bygg**, rust-lang/rust 165204 and 164295, can hit any project. Drop this when the
  installed nightly has both fixes.

## Maybe later

- Measure words lost to the speech detection, with silence, noise and low volume added to the NPSC clips and
  the user's recordings. As they are, the user's recordings lose no more words through the live driver than as
  whole clips. `.plans/score/rescore.py`, on bygg only, scores them.
- Live text on slow machines: sweep `brokkr bench live --preview-margin` and `--preview-wait` on kdbrain before
  shortening the preview window.
- Measure memory and speed of several transcriptions at once on one engine. It keeps one spare workspace.
- A tool that downloads the models into `models/` and checks them. The user: not now.
- Try other kernel tile sizes on kdbrain. They were tuned on the 5900X. ARM kernels only if someone needs them.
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
