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

The crate is `crates/rost-whisper`. Its shared types, thread pool and scalar kernels are done, and
the doc comments state what each part promises the others. The items below fill in the `todo!()`
bodies. Files per item, under `src/`:

| Item | Files |
|---|---|
| E3 | `kernels/` |
| E7 | `engine.rs` |

The rest is shared: `lib.rs`, `model.rs`, `options.rs`, `transcript.rs`, `token_model.rs`,
`pool.rs`, `cancel.rs`, `error.rs`, `language.rs`. A module can become a directory.

### B1. Benchmarks

Write røst's benchmarks as brokkr script benches, used the way brokkr intends. `brokkr man bench`,
`bench-config` and `results` describe them, and dellingr and pbfhogg, beside this repository, are
working examples.

They answer two questions, on the 5900X and on the Xeon:

- Is our engine faster than whisper.cpp at transcribing the same recording, with the same model and
  settings, and does it give the same text?
- Did a change to our engine make it faster or slower, as a whole and in its kernels?

whisper.cpp must be measurable before our engine is finished. Parts of the engine that are still
`todo!()` get their benches when they land. The model and the recordings are not in git. Recordings are
someone's speech, so their text is not stored with results. The engine crate keeps its empty dependency
list. `brokkr.toml` gets whatever else the project needs for this, and `brokkr run` should start røst
without naming it.

### E3. Kernels

Vector versions of the scalar kernels in `kernels/scalar.rs`, tested against them: matrix products
for f32 and for q5_0 weights, attention, softmax, log-sum-exp, GELU and layer norm. One set for AVX
without AVX2 or FMA (with SSSE3/SSE4.1 integer code), one for AVX2 with FMA. Each can pack `Matrix`
and `KeyValues` as it likes. Speed is measured with the benches from B1, on both target machines.

### E7. Put it together and match whisper.cpp

Wire the parts of the engine into one transcription call, and compare with whisper.cpp through whisper-rs on
identical audio and settings: text, and speed at equal context and thread count. `dump.wav` in the
repository root (ignored by git) is a real recording. The comparison is repeatable with one
command. Switching røst over to the engine is a separate, later item.

Known differences, from reading whisper.cpp: its beam search draws candidates at random, so only
greedy decoding can match token for token. Its no-speech probability is wrong (F1 in
`notes/findings.md`). It approximates GELU. It can move past audio that a short context did not
cover, and allows timestamps there. It counts `(samples - 40) / 160` frames of audio where the engine
counts `samples / 160`, so its clip can end one frame earlier, and it refuses a clip of exactly 100 ms.

Decoding differs on purpose in these ways, so a comparison should look at the first attempt, without
fallback temperatures. The list of the engine has two more non-speech tokens, the halves of split music
notes. A timestamp that ends a segment must be later than its start. A clip whose first timestamp is
in its last 100 ms keeps its text. After an unfinished segment the next window starts where the last
finished one ended, not at the start of the unfinished one. The average log-probability counts the end
token, and at higher temperatures it is still that of the model at temperature 1. A window may use the
whole text context, not half of it. The engine returns the end token and any unfinished text in
`DecodedWindow::tokens`, which whisper.cpp leaves out.

With the q5_0 model, logits are no measure of small errors, and even greedy text can differ where two
tokens are close. Adding 1e-6 to every value of the spectrogram moved whisper.cpp's own logits by up to
0.6, on a scale of 40 to 90. The engine's spectrogram is within 2e-5 of whisper.cpp's on three
recordings, and that alone moved them by 0.3 to 1.1, with the same best first token each time.
