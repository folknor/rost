# Changelog

The three crates share one version. Before 1.0 the API can change in any release.

## Unreleased

### roest-whisper

- A clip just longer than 30 s, or a multiple of it, often ended in made-up words. When the last window
  would hold less than a second, the one before now ends earlier, at a pause. This can change other words in
  that window. `Timing::Timed`, `Timing::Untimed`, fixed contexts and previews are as before.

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
