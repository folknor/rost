# Alternatives to whisper.cpp, and ways off ONNX Runtime

Findings from another research session, 2026-12-20, handed over by the user. Two agents surveyed
whisper.cpp alternatives and pure-Rust inference runtimes, newest first. They read code where they
could and never saw our engine's code. Their full reports, stt-engines.md and stt-runtimes.md, are under
`~/Programs/todo/stack-map/candidates/` on the machine where they ran. Nothing here has been checked by
us unless it says so.

## Where our engine stands

- Among pure-Rust engines, only ours and tinyasr have vector code for AVX without FMA. The others start
  at AVX2 with FMA or higher, and run scalar code on the Xeon.
- No other pure-Rust engine reads legacy GGML Whisper files.

## To benchmark against

- transcribe.cpp: C++ on ggml, MIT, the successor of whisper.cpp. Reads the old files too.
- faster-whisper int8: the usual deployed baseline.
- wavo: pure Rust, MIT, Whisper on CPU from GGUF.
- Without Whisper, for latency: Parakeet v3 through trit or wavo, and tinyasr.

## Ideas worth borrowing

1. Without FMA, `f32::mul_add` becomes a library call per element (wavo's docs/perf.md, which logs every
   speed attempt with numbers). Checked: our code never calls it.
2. tinyasr (GPL-3.0, models too: ideas only, never code): int4 weights unpacked by shifting with the scale
   divided by 16, int8 activations quantized per group and interleaved in row pairs, live partial
   results followed by a second pass with 4 beams.
3. tract (MIT or Apache-2.0): AVX kernels without FMA for f32 (8x8, 16x5, 16x6, 24x4), and AVX tanh and
   sigmoid. Assembled through `cc`, so the design can be used and the build cannot.
4. trit (MIT): unpacking for GGUF Q4, Q5 and K-quants with proofs and test vectors, temperature fallback,
   and other models: Parakeet, Moonshine, Canary, Qwen3-ASR.
5. Partii speech-to-text: encodes the clip plus about 1 s of silence, cuts repetition loops, and caps tokens
   by clip length. Ours adds 2 s, chosen by testing.
6. SamehASR (MIT): shows live words only once the beams agree on them, so they never change on screen. Also
   phrase boosting, and a self-test of every kernel on the host. CPU support is from its README only.
7. DEVL, "Decode Early, Verify Late" (arXiv:2611.20064, code in devl-rs): low-latency streaming decoding.
   Not read.

## Norwegian models

- Nordlyd: the National Library of Norway's December 2026 preview of a successor to NB-Whisper, built on
  Qwen3-ASR (0.6B and 1.7B), not Whisper. wavo runs Qwen3-ASR in Rust. Whether Nordlyd's weights convert
  to its format is unchecked.
- tinyasr's Bokmål model: about 35 MB, 9.5% word error rate on FLEURS, streaming, GPL.

## Getting off ONNX Runtime

- Silero VAD: tinyasr runs v5 and v6 in about 130 lines without dependencies (GPL, recipe only).
  Pachira762/silero_vad_rs (MIT) has the same network on candle and may be copied. Suggested: a small
  runner on our engine's own matrix product. `notes/pure-rust-deps.md` section 5 describes the network.
- Wake word: no pure-Rust openWakeWord runner was found. The same hand-written approach, also described
  there, or the custom word matching røst already has.
- General executors: tract-onnx (needs `cc`) and nxrt (pre-release, nothing below AVX2).

## Not verified by the other session

typhoon-asr, voxr, chibi-runtime, devl-rs, Whisper-burn, CapsWriter-Island and rten were not read.
