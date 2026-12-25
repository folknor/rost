# Changelog

The three crates share one version. Before 1.0 the API can change in any release.

## Unreleased

### roest-whisper

- A clip just longer than 30 s, or a multiple of it, often ended in made-up words. When the last window
  would hold less than a second, the one before now ends earlier, at a pause. This can change other words in
  that window. `Timing::Timed`, `Timing::Untimed`, fixed contexts and previews are as before.
- Beam search keeps its full number of live texts when some of the likeliest tokens end a text. A pause to cut
  at is also found when a quieter place does not qualify. Both can change words.
- Attention over finite values no longer overflows to infinity.
- Two engines whose cancellation checks use each other no longer wait for each other forever.
- A prompt gets the same room with and without timestamps, so previews no longer refuse one that finals take.
- More threads than the pool can count is `Error::Threads` with `worker: 0`, no longer a panic.
- Probabilities are summed more precisely, and no longer depend on how large the model's scores are. In rare
  close cases this changes words, or whether a window counts as silence.
- A window is no longer replaced by two halves of it if either half was stopped by repetition or a limit.
- The default number of threads follows the CPUs that the thread loading the engine may use, not the main thread.
- `Frames` and `Positions` panic if a sum, difference or conversion does not fit, also in release builds, where
  it used to wrap.
- A very long prompt is refused much faster.
- The engine no longer requires 64-bit atomics. No such target has been tested.

### roest

- `wav::pcm16_header` returns a `Result`, and refuses rates, channels and counts that no header can hold.
  `WavError` has the new variant `InvalidHeader`, which the reader also gives for a byte rate or block
  alignment that does not match the format. A file cut off after its samples is refused as `Truncated`.
- `wav::Writer::new` refuses a file that is not empty. A failed write stays an error for every later call.
- Submit and cancel words are also heard in the last part of a frame before the audio ends.
- Live text stays on screen across several cuts until it has been replaced. A preview that fails is not
  repeated on the same audio.
- A segment that only starts and ends with a bracket, such as `[a] keep me [b]`, is no longer left out.
  Removing a repetition loop keeps the spacing of the rest of the text.
- Wake word classifiers are checked more closely, and files that are built differently are refused.
- `live::Decoders::preview_options` gives the prepared options of the previews.
- A cut leaves at least four detector frames behind, so that what follows it can be transcribed. A final shorter
  than 110 ms is padded with silence instead of always coming out empty.
- No live text is shown before speech has been detected. The final text still has all of it.
- A recording without speech ends one detector frame earlier, exactly at `EndpointOptions::no_speech_timeout`.
- `WakeWords::process` reports one `WordObservation::Chunk` per hop or bad sample, so one call can give several.
  A bad sample no longer hides the scores of the good audio around it.
- `Silero::file_fingerprint` returns a `vad::FileFingerprint`, no longer a `u64`. It and `Fingerprint` print as 16
  hexadecimal digits.
- `wake::ThresholdSource::load` also returns the path of the JSON file it looked for.

### roest-dictation

- `transcribe` prints the text it has and then fails if a part could not be transcribed. `probe-wakeword`
  fails if a configured word never got a score.
- A suspend ends the recording, however short it is, and what comes after it is not joined to it.
- røst stops if the part that types fails, instead of listening on without typing.
- What `ydotool` prints is discarded, since it could contain dictated text. Errors in the config file no longer
  quote the file.
- `live-test` shows the text as it comes also while the microphone is silent or gone.
- røst opens the microphone after the models are loaded, and says that it is waiting for the wake word only when
  the detector has given its first score, also after the microphone has been gone. It no longer says so after
  each dictation.
- `ROST_DUMP_WAV` never replaces a file. røst does not start if the name is taken.
- `probe-dictation` prints what was said only with `--show-text`.
- Ctrl+C in a terminal no longer stops `ydotool` in the middle of a text. A second one exits at once.
- The JSON file beside a wake word model may hold any other fields, but a cutoff that is not a number from 0 to
  1, or that looks misspelled, is an error. So is an empty device name, and a threshold or volume just above 1.
- A microphone that opens but gives no whole frame of sound counts as lost, and is not reopened without a pause.
  Ctrl+C no longer waits for it.
- Up to 32 ms of sound right before an interruption is no longer lost when røst is behind.

## 0.1.0 - 2026-12-22

Initial release.

### roest-whisper

Whisper speech-to-text in pure Rust, on the CPU, with no dependencies.

- Reads Whisper models in whisper.cpp's GGML format, as q5_0 or without quantization.
- Greedy and beam search, with retries at higher temperatures when a result looks bad.
- Kernels for AVX2 with FMA and for AVX alone, chosen at run time, and plain Rust everywhere else.
- Previews of a recording that is still growing, reusing the work of the one before.
- A transcription can be cancelled at any point.

### roest

What a dictation program needs around the engine, in pure Rust. Each part is a Cargo feature.

- `vad`: Silero speech detection, for live audio and whole clips.
- `wake`: openWakeWord models for wake words, read from their ONNX files.
- `listen`: wake word, recording and end of speech, with optional submit and cancel words.
- `transcribe`: Whisper settings for dictation, and removal of known hallucinations and repetition loops.
- `live`: the whole way from audio to text, with text shown while someone speaks and the final text at the end.
- `wav`: reading and writing 16-bit WAV files.

### roest-dictation

The program `rost`, for Linux: say the wake word, speak Norwegian, and the text is typed into the focused
window.

- Audio through PulseAudio, or PipeWire with `pipewire-pulse`, without linking a sound library.
- Dictations of up to five minutes, transcribed while you speak and typed when you are done.
- Picks up again by itself when the microphone disappears and comes back.
- `live-test` shows the text live instead of typing it, and the `probe-` commands help find out why something
  is not heard.

Known limitation: typing goes through `ydotool`, which by its source (1.0.4) has no keys for "æ", "ø" and "å"
and assumes a US keyboard layout. Version 0.1.8, which older Debian and Ubuntu releases have, also drops text
after such a letter.

### Requirements

Rust 1.97 or newer. The models are downloaded separately and have their own licenses. See the README of
`roest-dictation`.
