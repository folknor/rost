#!/usr/bin/env bash
set -euo pipefail
manifest=brokkr.d/speech/audio.sha256
# Compare the index even when an old copy of a removed clip remains on disk.
git ls-files -z | perl -0ne 'print if /\.(wav|flac|mp3|m4a|webm|ogg|opus|aac|aiff|mka|mp4|wma|pcm|raw)\x00\z/i' |
  LC_ALL=C sort -z | diff - <(awk '{printf "%s%c", $2, 0}' "$manifest" | LC_ALL=C sort -z)
test "$(grep -c '  brokkr.d/speech/.*\.wav$' "$manifest")" = 9
while read -r digest path; do
  git show ":$path" | sha256sum | grep -Fx "$digest  -"
done < "$manifest"
