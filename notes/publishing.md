# Publishing to crates.io

crates.io names are ASCII only, so: `roest` (library), `roest-cli` (program, binary
still `rost`), `roest-whisper` (engine, "Pure Rust Whisper inference with zero
dependencies"). All three were absent from the registry index when checked.

## Done

- The five helper crates are modules of `crates/roest` behind features `vad`, `wake`,
  `live`, `wav`. `onnx` is private. The library has its own small error type, no `anyhow`.
- The engine is `crates/roest-whisper`.
- The listener stack is `roest::listen` behind feature `listen`: `Listener`, `WakeWords`,
  `EmbeddingExtractor`, models from bytes, observations instead of logs. The program keeps
  the sidecar, the enrollment serde and the log lines in thin adapters.

## Next: the listen layer (design agreed after a spar)

- `segmentation::Recording` (private module): Boundary, an optional Endpointer, takes
  whole scored frames and an explicit tail. Crate-internal `push` and `seal_full`; the
  entry point owns the order. Listener seals a full piece on frame N after resolving
  cancel, submit, endpoint (today's listener order, a rejected piece drops the recording
  before N+1). Standalone Live seals at the arrival of the next frame (today's Live order).
  Regression cases: EOF right after a full piece, submit on the filling frame and the
  next, rejection of a piece before the next frame.
- One FrameBuffer per input stream: Listener owns it across idle, wake and recording.
- Listener outcomes move verbatim from `src/listener.rs`, branch order included.
  Submit and the length limit can still finish an unqualified recording.
- `listen` never depends on `live`. `live` adds an adapter owning a Listener and the Live
  of the active recording, seeing the same transitions (including submit truncation)
  during frame processing. One active session, any number draining; Started and
  Abandoned touch only the active one. Live sessions keep the prefix so ranges stay
  absolute; final-only sessions take owned pieces.
- Live results: `apply_final(job, text)`, `fail_final(job, error)`, `retry(job)`.
  Speculative finals are inert until promoted.
- Boundary loses its imports of `live::policy` and `roest_whisper::SAMPLE_RATE`: shared
  audio constant, internal default piece budget in whole frames, Whisper compatibility
  checked where the engine attaches.
- No `tracing` or `anyhow` in the library. Diagnostics: observations with an input
  sample position, separating a new score from a frame where a classifier did not run.
  The JSON sidecar, enrollment serde and config types stay in the program.
- The `stt.rs` filters move with their current behavior as an optional text policy.

## Then

- Move the program to `crates/roest-cli`, `main.rs` only calls `run()`. Version and
  metadata to `[workspace.package]`, target autodiscovery off.
- Textlint rules on imports between modules, replacing crate-level dependency rules.
- Publish metadata, `include` allowlists, a library readme.
