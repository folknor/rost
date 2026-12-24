# To do

The only list. Remove an item when it is done. If something is left alone on purpose, say why in a comment
in the code and remove it here.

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

- If the output or typing thread panics, røst can keep listening and discard the text until shutdown.
- A failed preview can be retried on the same audio over and over while no new audio comes.
- Measure words lost to the speech detection, with silence, noise and low volume added to the NPSC clips and
  the user's recordings. As they are, the user's recordings lose no more words through the live driver than as
  whole clips. `.plans/score/rescore.py`, on bygg only, scores them.
- Live text on slow machines: sweep `brokkr bench live --preview-margin` and `--preview-wait` on kdbrain before
  shortening the preview window.
- Long files and overload: an open-ended dictation keeps all its audio, about 230 MB an hour, a WAV file is
  loaded whole, and finished dictations can pile up if the engine falls behind.
- Measure memory and speed of several transcriptions at once on one engine. It keeps one spare workspace.
- A tool that downloads the models into `models/` and checks them. The user: not now.
- Try other kernel tile sizes on kdbrain. They were tuned on the 5900X. ARM kernels only if someone needs them.
- Ending a window early to avoid a scrap can lose words at its start. Decoding it as before first, and
  keeping the earlier end only if no words are lost, would catch that. See "When a scrap is left at the end"
  in `reference/whisper-omissions.md`.
- Give urgent work priority in the engine's thread pool, if fylgja measures that "stopp" is heard later
  while dictation is transcribed. All callers take turns today.
- Characters: the model can write U+FFFD itself, and a segment that ends inside a character gets one too.
- Ideas from other engines: a token limit from the length of the clip, phrase boosting, showing live words
  only once the beams agree.
- Keep the text of a dictation that could not be typed. Today only the journal says that it failed.
- `probe-wakeword` does not say how many inferences failed, as `rost` does.
