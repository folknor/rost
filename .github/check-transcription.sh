#!/usr/bin/env bash
set -euo pipefail
# Match exactly one compute event and both fields in tracing's plain formatter.
if ! awk -v level="$1" '
  / INFO roest_dictation::stt: Whisper compute / {
    events++
    if ($(NF-1) == "kernels=\"" level "\"" && $NF ~ /^threads=[1-9][0-9]*$/) valid++
  }
  END { exit !(events == 1 && valid == 1) }
' "$2"; then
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
