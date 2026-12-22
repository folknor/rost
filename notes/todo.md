# To do

The only list. Remove an item when it is done. If something is left alone on purpose, say why in a comment
in the code and remove it here.

## Before 0.1.0

- **A failed final transcription is logged nowhere.** The user gets `[...]` with no cause, and if every piece
  fails the log only says the transcription was empty. `live/text.rs` drops the error. Report it as a `Note`
  from `live/dictation.rs`, and let `stt::log` warn.
- **røst stays up but deaf if a driver thread panics.** `Dictation::push` still says yes, and the microphone
  loop goes on until Ctrl+C. Let `push` say that the driver is gone, and stop.
- **Get the release check green.** `release.yml` ran for the first time on 22 December. The Sandy Bridge jobs
  failed because the runner's own glibc needs AVX2. They now use ubuntu-24.04, untried.
- **Score the private recordings** with small and medium: `rost-bench score` on `.plans/score/first`, `second`
  and `dialect`, on bygg only. Compare with `reference/performance.md`. The mel filters, the AVX sums and the
  listener have all changed since those numbers.
- **Publish** `roest-whisper`, `roest`, `roest-dictation`, in that order, each with a dry run first.
  `repository` points at a private repository, and the README's relative links will not work on crates.io.

## Needs the user or a machine

- **plantasjen: does ydotool type æ, ø and å?** By the source of 1.0.4 it does not, and røst would log
  success. Parked by the user.
- **plantasjen: a real microphone.** Unplug it while idle and during a dictation, plug it in again, and check
  that røst types what it heard and hears the wake word.
- **kdbrain, when it is back:** run the `roest-whisper` tests. Then time bf16 against f32 audio caches, medium
  against whisper.cpp, and live text with small and medium. The commands are in `brokkr.d/bench.toml`.
- **The customer's delivery** must include `THIRD-PARTY-NOTICES.md` of `roest-whisper` and, if it is used, of
  `roest`. Hey Jarvis is licensed for non-commercial use only.
- **A second performance hunt?** The first gave 16 to 18 % on the Xeon. The user decides.
- **Nordlyd**, the National Library's newer Norwegian model. The user said no to trying it on the recordings on
  20 December. See `research/nordlyd.md`, on bygg only.
- **Two compiler bugs on bygg**, rust-lang/rust 165204 and 164295, can hit any project. Drop this when the
  installed nightly has both fixes.

## Maybe later

- Measure words lost to the speech detection, with silence, noise and low volume added to the NPSC clips and
  the user's recordings.
- Live text on slow machines: sweep `brokkr bench live --preview-margin` and `--preview-wait` on kdbrain before
  shortening the preview window.
- Long files and overload: an open-ended dictation keeps all its audio, about 230 MB an hour, a WAV file is
  loaded whole, and finished dictations can pile up if the engine falls behind.
- Measure memory and speed of several transcriptions at once on one engine. It keeps one spare workspace.
- A tool that downloads the models into `models/` and checks them. The user: not now.
- Try other kernel tile sizes on kdbrain. They were tuned on the 5900X. ARM kernels only if someone needs them.
- Ideas from other engines: a token limit from the length of the clip, phrase boosting, showing live words
  only once the beams agree.
- Keep the text of a dictation that could not be typed. Today only the journal says that it failed.
- `probe-wakeword` does not say how many inferences failed, as `rost` does.
