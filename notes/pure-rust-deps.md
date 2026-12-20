# Pure-Rust dependency survey

Survey of 2026-12-20. Goal: replace native-code dependencies with pure-Rust crates
that are more actively maintained. Star counts, age and total commits were ignored;
"activity" below means commits on the default branch in the 30 days before the survey.

## Why

`brokkr deps` lists these native-code dependencies:

- `ort-sys` links onnxruntime (prebuilt binary downloaded at build time).
- `openssl-sys` is pulled in only by ort's default `tls-native` feature, for that
  build-time download. Not used at runtime. Switching ort to `default-features = false`
  with `tls-rustls` drops it (features to keep: std, ndarray, tracing,
  download-binaries, copy-dylibs, api-31). Not yet applied.
- `whisper-rs-sys` builds whisper.cpp with cmake and needs openblas. Its bindgen
  step is the source of `prettyplease` and `clang-sys`.
- `alsa-sys` links libasound, via cpal.

whisper-rs is stale: the GitHub repo was last pushed 2025-07, the last crates.io
release was 2026-03.

## ONNX runtime replacements (wake word, embedding, VAD)

| Project | Pure Rust | Activity | Notes |
|---|---|---|---|
| sonos/tract (`tract-onnx` 0.23.12) | Yes on CPU (optional Metal/CUDA) | 514 | Established engine. First candidate. |
| sundarshahi/turbonnx | Yes, no C/C++ in build | 419 | 61 ops verified against ONNX Runtime. Git only, not on crates.io. |
| justinchuby/nxrt (0.1.0-dev.8) | Mixed, also wraps real ORT | 1636 | Huge and pre-release, parts are skeletons. Watch. |
| tracel-ai/burn-onnx (0.23.0-pre.3) | Yes | 53 | Converts ONNX to Rust code at build time, different model. |
| Mratter/webgpu-runtime | Yes | 69 | Small, git only. |

Dropped: oxionnx (no commits since 2026-08).

## Whisper replacements (STT)

| Project | Pure Rust | Activity | Notes |
|---|---|---|---|
| kjarni (0.9.4) | Rust core, other languages are bindings | 151 | General inference library with STT, claims PyTorch parity. |
| svod-model (0.5.0) | Mostly, about 2% C in repo | 114 | Ready-made ASR models on its own ML compiler. |
| wavo (0.10.0) | Yes | 27 | Whisper, Parakeet, GigaAM, usable as a library. |
| franken_whisper (0.8.0) | Yes | 325 | Crate stale since 2026-08; a whole ASR stack, not a library. |
| oxinfer (0.0.x) | Yes | Very active | Huge, heavy default features, unstable API. Has its own Whisper. |
| candle-transformers (0.11.1) | Yes on CPU | 6 | Known Whisper example, project has slowed. |

Dropped: mercury, oxiwhisper (no commits in months).

## Audio

Keep cpal: very active (278). It always links libasound on Linux. The only pure-Rust
alternative found, oxideav-sysaudio, loads ALSA at runtime but does playback only (no
capture), with 1 commit in the window.

## Open questions

- Operator coverage on our models. tract has had trouble with some Silero VAD
  versions. Test: load the melspectrogram, embedding, wake word and Silero ONNX files
  and compare output with `probe-wakeword` and `probe-vad`.
- Whether each STT candidate loads nb-whisper. NbAiLab publishes safetensors, so
  probably yes, unverified per crate.
- CPU speed against whisper.cpp. No published comparisons found.

## Suggested order

1. Try tract on the ONNX models. Success drops ort, openssl and the downloaded
   onnxruntime library.
2. Compare kjarni and wavo against whisper-rs with `transcribe` on a recorded dump,
   for both output and speed.
