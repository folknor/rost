#!/usr/bin/env bash
# Transcribes a public clip with a release build of the program, and checks that it used the
# kernels named by the first argument: scalar, avx or avx2. A runner set for the target, such as
# an emulator, applies to `cargo run` as it does to `cargo test`.
#
# The phrase shows that the whole way from a WAV file to text works. It says little about how good
# the text is, which `rost-bench score` measures.
set -euo pipefail

level=$1
mkdir -p target
text=target/transcription.txt
log=target/transcription-log.txt
# -p keeps rost-bench out, which would turn on the engine's feature `bench`.
rost=(--locked --release -p roest-dictation --bin rost)

# Apart from the run, whose output is only shown at the end.
cargo build "${rost[@]}"
status=0
NO_COLOR=1 RUST_LOG=info cargo run "${rost[@]}" -- \
  --config config.toml transcribe brokkr.d/speech/npsc-short.wav >"$text" 2>"$log" || status=$?
cat "$log" "$text"
if [ "$status" != 0 ]; then
  echo "::error::rost ended with status $status"
  exit 1
fi
if ! grep -qF "kernels=\"$level\"" "$log"; then
  echo "::error::rost did not use the $level kernels"
  exit 1
fi
if ! grep -qiF "arktiske samarbeidet" "$text"; then
  echo "::error::The text lacks 'arktiske samarbeidet'"
  exit 1
fi
