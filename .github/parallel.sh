#!/usr/bin/env bash
set -euo pipefail
bash .github/transcribe.sh &
first=$!
bash .github/transcribe.sh &
second=$!
status=0
wait "$first" || status=$?
wait "$second" || status=$?
exit "$status"
