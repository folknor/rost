# Work items: pure-Rust speech-to-text engine, and røst fixes

Background and evidence: `notes/pure-rust-deps.md`. Detailed reports per project, and the cloned
sources, are in `research/` (ignored by git, present on the development machine only).

## Goal

One Norwegian speech-to-text engine in pure Rust, as a library crate in this repository, used by:

- røst, on a Ryzen 9 5900X (AVX2, FMA)
- a second program, on a Xeon E5-1650 (Sandy Bridge: AVX and SSE4.2, **no AVX2, FMA or F16C**)

Requirements that hold for every engine item:

- No C or C++ compiled, no native library linked, no `cc`, cmake or bindgen in the crate's tree.
- Runs correctly on both CPUs from one binary: kernels are chosen at run time, and nothing may
  depend on `target-cpu`.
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
| E2 | `loader.rs`, `vocab.rs` |
| E3 | `kernels/` |
| E4 | `mel.rs` |
| E5 | `encoder.rs`, `decoder.rs`, `beams.rs` |
| E6 | `decoding.rs` |
| E7 | `engine.rs` |

The rest is shared: `lib.rs`, `model.rs`, `options.rs`, `transcript.rs`, `token_model.rs`,
`pool.rs`, `cancel.rs`, `error.rs`, `language.rs`. A module can become a directory.

### E2. GGML loader and vocabulary

Read the legacy GGML Whisper format: header, mel filters, vocabulary and tensors, in f32, f16 and
q5_0. Map tensor names to the model types, derive the special token ids, and turn token ids into
text. Damaged or unsupported files give clear errors.

### E3. Kernels

Vector versions of the scalar kernels in `kernels/scalar.rs`, tested against them: matrix products
for f32 and for q5_0 weights, attention, softmax, log-sum-exp, GELU and layer norm. One set for AVX
without AVX2 or FMA (with SSSE3/SSE4.1 integer code), one for AVX2 with FMA. Each can pack `Matrix`
and `KeyValues` as it likes. Includes a benchmark
command or example that can be copied to the Xeon and run there without a model file.

### E4. Mel front end

Whisper's log-mel spectrogram for clips of any length up to 30 s, without always padding to 30 s.

### E5. Encoder and decoder

Whisper's encoder and decoder forward pass, with a shortened audio context, self-attention and
cross-attention caches, and several beams decoded together in one pass.

### E6. Decoding

Forced language, greedy and beam search, timestamp rules, non-speech suppression, no-speech
probability, average log-probability, a token limit, a stop for repetition loops, and
cancellation. Also retrying a bad window at higher temperatures: røst gets that today from
whisper.cpp's defaults, although `src/stt.rs` does not mention it.

### E7. Put it together and match whisper.cpp

Wire E2 to E6 into one transcription call, and compare with whisper.cpp through whisper-rs on
identical audio and settings: text, and speed at equal context and thread count. `dump.wav` in the
repository root (ignored by git) is a real recording. The comparison is repeatable with one
command. Switching røst over to the engine is a separate, later item.

Known differences, from reading whisper.cpp: its beam search draws candidates at random, so only
greedy decoding can match token for token. Its no-speech probability is wrong (F1 in
`notes/findings.md`). It approximates GELU. It can move past audio that a short context did not
cover, and allows timestamps there.

## røst

### R3. Speech is lost after 30 s, and an unplugged microphone hangs røst

`src/main.rs` discards speech longer than 30 s. If the microphone disappears, `AudioStream::recv`
blocks forever and Ctrl+C stops working. See section 4.4.
