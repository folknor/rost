#!/usr/bin/env bash
set -euo pipefail
mkdir -p target
run=$(mktemp -d target/parallel.XXXXXXXX)
trap 'rm -rf "$run"' EXIT
check() {
  local dir=$run/$1
  mkdir "$dir"
  echo " INFO roest_dictation::stt: Whisper compute kernels=\"$1\" threads=2" > "$dir/log"
  jq -r '.clips[0].text' brokkr.d/speech/fasit.json > "$dir/text"
  bash .github/check-transcription.sh "$1" "$dir/log" "$dir/text"
  if bash .github/check-transcription.sh "$2" "$dir/log" "$dir/text" > "$dir/failure"; then exit 1; fi
  grep -q "^::error::" "$dir/failure"
}
check scalar avx2 &
first=$!
check avx2 scalar &
second=$!
wait "$first"
wait "$second"
