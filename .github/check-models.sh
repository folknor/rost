#!/usr/bin/env bash
# Offline. Check the copies needed by brokkr, the packaged instructions and the checkout.
set -euo pipefail
awk -f .github/models.awk models.tsv
readme=crates/roest-dictation/README.md
config=crates/roest-dictation/src/config.rs
lib=crates/roest/src
bench=brokkr.d/bench.toml

contains() {
  grep -Fq -- "$2" "$1" || { echo "::error file=$1::Missing $2"; exit 1; }
}

while IFS=$'\t' read -r role path bytes sha xxh url || [[ -n $role ]]; do
  name=${path##*/}
  case "$role" in
    '# role') continue ;;
    mel|embedding)
      contains "$lib/wake/front_end.rs" "\"$name\""
      contains crates/roest/THIRD-PARTY-NOTICES.md "$name"
      contains brokkr.d/bench_tests/wake.lua "\"$name\""
      ;;
    wake)
      contains brokkr.d/bench_tests/wake.lua "\"$name\""
      contains config.toml "models_dir = \"./models/${path%/*}\""
      contains "$config" "\"models/${path%/*}\""
      contains "$lib/fixtures.rs" '"../../models"'
      contains "$lib/wake/fixtures.rs" "\"${path%/*}\""
      contains "$lib/wake/fixtures.rs" "\"$name\""
      contains crates/roest/THIRD-PARTY-NOTICES.md "$name"
      for file in config.toml "$readme"; do
        contains "$file" "model = \"${name%.onnx}\""
      done
      ;;
    vad)
      contains "$config" "\"models/$path\""
      contains "$lib/vad/silero.rs" "\"${path%/*}\""
      contains "$lib/vad/silero.rs" "\"$name\""
      contains brokkr.d/bench_tests/live.lua "/models/$path\""
      ;;
    small)
      for file in brokkr.d/bench_tests/{encode,transcribe}.lua; do
        contains "$file" "models/$path\""
      done
      contains crates/rost-bench/src/main.rs "../../models/${path%/*}\""
      contains "$lib/live/tests.rs" "\"${path%/*}\""
      for file in crates/rost-bench/src/main.rs "$lib/live/tests.rs"; do
        contains "$file" "\"$name\""
      done
      ;;
  esac

  if [[ $role == small || $role == vad ]]; then
    contains config.toml "model_path = \"./models/$path\""
    contains "$readme" "model_path = \"models/$path\""
  fi
  if [[ $xxh != - ]]; then
    case "$role" in
      mel|embedding) key=$role.openwakeword ;;
      wake) key=words.${name%_v*} ;;
      vad) key=vad.silero ;;
      *) key=models.${name%.bin} ;;
    esac
    # Check the pair under its own key, so swapping two hashes fails too.
    diff -u <(printf 'file = "models/%s"\nxxhash = "%s"\n' "$path" "$xxh") \
      <(grep -Fx -A2 "[data.$key]" "$bench" | tail -n +2)
  fi
  if [[ $role == small || $role == medium || $role == large ]]; then
    contains crates/roest-whisper/src/loader/tests.rs "../../models/${path%/*}\""
    contains crates/roest-whisper/src/loader/tests.rs "\"${name/$role/\{size\}}\""
    contains "$readme" "($url)"
  fi
  contains "$readme" "$sha  $path"
  if [[ $role != medium && $role != large ]]; then
    contains "$readme" "wget -O $path $url"
  fi
done < models.tsv
