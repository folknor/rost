#!/usr/bin/env bash
# Transcribes a public clip with a release build of the program, and checks that it used the
# kernels named by the first argument: scalar, avx or avx2. A runner set for the target, such as
# an emulator, applies to `cargo run` as it does to `cargo test`.
#
# The sentence shows that the whole way from a WAV file to text works. It says little about how good
# the text is in general, which `rost-bench score` measures.
set -euo pipefail

level=$1
mkdir -p target
scratch=$(mktemp -d target/smoke.XXXXXXXX)
trap 'rm -rf "$scratch"' EXIT
text=$scratch/text
log=$scratch/log
# -p keeps rost-bench out, which would turn on the engine's feature `bench`.
rost=(--locked --release -p roest-dictation --bin rost)

# Apart from the run, whose log is only shown if something is wrong.
cargo build "${rost[@]}"
status=0
NO_COLOR=1 RUST_LOG=info cargo run "${rost[@]}" -- \
  --config config.toml transcribe brokkr.d/speech/npsc-short.wav >"$text" 2>"$log" || status=$?
if (( status )); then
  cat "$log" >&2
  echo "::error::rost ended with status $status"
  exit 1
fi
if ! bash .github/check-transcription.sh "$level" "$log" "$text"; then
  cat "$log" >&2
  exit 1
fi
