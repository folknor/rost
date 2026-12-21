# Publishing to crates.io

crates.io names are ASCII only, so: `roest` (library), `roest-cli` (program, binary
still `rost`), `roest-whisper` (engine, "Pure Rust Whisper inference with zero
dependencies"). All three were absent from the registry index when checked.

## Done

- The five helper crates are modules of `crates/roest` behind features `vad`, `wake`,
  `listen`, `live`, `wav`. `onnx` and the error type are private, `segmentation` is shared
  by `listen` and `live`. No `anyhow`, `tracing` or `serde` in the library.
- The engine is `crates/roest-whisper`.
- `roest::listen`: the listener from bytes and plain options, with an observer instead of
  logs. The program keeps the sidecar, the enrollment serde and the log lines in adapters.
- `roest::live::LiveListener`: the live text follows the listener's own recording, with
  sessions that drain after the end, and `apply_final`, `fail_final`, `retry`.
- The program is `crates/roest-cli` (binary `rost`), `main.rs` only calls `run()`. The root
  `Cargo.toml` is a virtual manifest with `[workspace.package]`.
- Publish metadata and `include` allowlists on all three. The library readmes compile as
  doctests: `brokkr check -p roest -- --doc` and the same for `roest-whisper`. Plain
  `brokkr check` does not run doctests.
- Textlint rules keep the modules layered: each may use only those below it.

## Blocking publication

- No license. `README.md` says "All rights reserved" and there is no LICENSE file, so no
  `license` field is set and crates.io will refuse the upload until one is chosen.

## Open

- The text filters in `crates/roest-cli/src/stt.rs` (hallucinations, repetition loops, the
  full-context retry) are the program's. `LiveListener` users get the raw text. Moving them
  into `live` as an optional text policy was agreed as in scope, not done.
- The typing pipeline still uses the final-only `Listener`. It could type `LiveListener`
  finals and use `Snapshot::committed_with` for its gap mark.
- `roest-cli`'s unit tests read the repository's `config.toml`, outside the package, so
  they run only from the repository. Publishing does not build tests.
