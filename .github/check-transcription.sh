#!/usr/bin/env bash
set -euo pipefail
if ! jq -es --arg level "$1" '
  length == 1 and (.[0] | .kernels == $level and
    (.threads | type == "number" and . > 0 and floor == .))
' "$2" >/dev/null; then
  echo "::error::Expected one Whisper compute event with $1 kernels"
  exit 1
fi
# The whole text of a public clip, apart from case and punctuation, so that a lost ending or an
# invented one fails too. nb-whisper small and medium both score without errors on this sentence. Any
# other wording is a change that a person should look at before a release.
normalize() {
  tr '[:upper:]' '[:lower:]' | tr -d '[:punct:]'
}
expected=$(jq -er '.clips[] | select(.file == "npsc-short.wav") | .text' brokkr.d/speech/fasit.json | normalize)
found=$(normalize < "$3")
if [[ -z $expected || $found != "$expected" ]]; then
  echo "::error::Transcription differs from the public clip reference"
  echo "Expected: $expected"
  echo "Found:    $found"
  exit 1
fi
