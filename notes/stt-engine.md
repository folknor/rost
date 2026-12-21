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
  NPSC clips in `brokkr.d/speech` with `fasit.json`, and `rost-bench score`, now give a scored input. A
  probe for it, `gate`, exists in the ignored `research/swarm/p1-probe` on bygg; it was stopped before it ran
  because it held the build lock for too long, so make it cheap and parallel before running it again.

`brokkr test -p rost-vad silero` passes on kdbrain since 21 December.

### P6. Words shown while the person speaks

Time live text on kdbrain at six threads, with audio arriving during a job. Compare gaps,
ages, cancellations and final latency across every replay at slowdown 1. Check the final digests
against the ordinary live replay. The Xeon timings before cancellation were estimates from bygg.

```sh
for clip in npsc-short npsc-window npsc-long; do
    brokkr bench --rounds 1 --versus model live-clock --threads 6 --slowdown 1 \
        --recording "$clip" --model nb-whisper-small-q5_0,nb-whisper-medium-q5_0
done
```

`whisper-rs` stays in `crates/rost-bench`, for testing and development, to check our engine against.
