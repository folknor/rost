#!/usr/bin/env bash
set -euo pipefail
bash .github/transcribe.sh "$1" &
first=$!
bash .github/transcribe.sh "$1" &
second=$!
status=0
wait "$first" || status=$?
wait "$second" || status=$?
exit "$status"
