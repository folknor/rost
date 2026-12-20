# Work items: pure-Rust speech-to-text engine, and røst fixes

Background and evidence: `notes/pure-rust-deps.md`. Detailed reports per project, and the cloned
sources, are in `research/` (ignored by git, present on the development machine only).

## Goal

One Norwegian speech-to-text engine in pure Rust, as a library crate in this repository, used by:

- røst, on a Ryzen 9 5900X (AVX2, FMA)
- a second program, on a Xeon E5-1650 (Sandy Bridge: AVX and SSE4.2, **no AVX2, FMA or F16C**)

Requirements that hold for every engine item:

- No C or C++ compiled, no native library linked, no `cc`, cmake or bindgen in the crate's tree.
- Runs correctly on both CPUs, with kernels chosen at run time. Each machine builds its own binary from
  source. Binaries are not copied between machines, so `target-cpu=native` is fine.
- The engine knows nothing about audio devices, wake words, VAD or røst's configuration.
- Input is 16 kHz mono f32. The model is the legacy GGML Whisper file røst uses today,
  `models/stt/nb-whisper-small-q5_0.bin`. Other nb-whisper sizes in the same format should load too.
- Code may be taken from the clones in `research/` whose license allows it, with its notices kept.
  webgpu-runtime has no license and may not be copied from.

## Engine

The crate is `crates/rost-whisper`. It transcribes whole clips, with vector kernels for both CPUs, and
the doc comments state what each part promises the others. No item of the engine is open. What is
left to look into is in `notes/findings.md`.

## The rest of the stack

Keep native dependencies out of the `rost` package. Only `rost-bench` builds whisper.cpp.

### P1. What the speech detector costs in words

`crates/rost-vad` detects speech without ONNX Runtime, and `Silero::speech` gives the ranges of a clip to
transcribe. It finds no speech, so nothing to transcribe, in any of the 25 clips without speech of
F190, of which the engine wrote words for 24, nor in 15 others: room sound, hum, typing, brown noise, tones
and a phone ringing, each from three starting points. What is left:

- Measure what speech it loses: transcribe sentences, sentences with silence before or after, quiet and
  noisy speech and short phrases whole and through `Silero::speech`, and count lost and added words. The
  probe that does it is `gate` in `research/swarm/p1-probe`. It was stopped before it ran, since it held
  the build lock too long. Run it outside the busy hours, or make it cheaper first.
- Run `brokkr test -p rost-vad silero` on kdbrain. It compares with ONNX Runtime's numbers, and has only
  run on bygg.

### P6. Words shown while the person speaks

`crates/rost-live` gives the text while someone speaks, and `brokkr run --release rost-bench -- live` replays
recordings through it on a clock. Estimated from bygg, small keeps up on kdbrain and medium does not. What is
left:

- Time it on kdbrain, small and medium, at 6 threads:
  `brokkr run --release rost-bench -- live --model models/stt/nb-whisper-small-q5_0.bin --recording
  recordings/second/20.wav --recording recordings/second/21.wav --recording recordings/dialect/24.wav
  --recording dump.wav`, then the same with `nb-whisper-medium-q5_0.bin`. Slowdown stays at its default of 1.
- Medium on kdbrain, estimated: an update every 2 s, text up to 7 s behind, the final text up to 15 s after
  the end. Try the bf16 audio cache there (F120), or shorter pieces for medium, which changes its final text.
- The final text waits for a running stale transcription and then a whole one, up to 5 s with small on
  kdbrain. Cancelling the stale one at the end would save part of that.
- røst does not use it: `src/dictation.rs` has its own copy of the same piece rule.

`whisper-rs` stays in `crates/rost-bench`, for testing and development, to check our engine against.
