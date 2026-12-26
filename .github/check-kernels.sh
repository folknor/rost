#!/usr/bin/env bash
# Run by brokkr check, which wants the last line, and by the Linux workflow.
set -euo pipefail
cd crates/roest-whisper/src

# Check source conventions. Only a baseline build can reveal what actually
# inlines, especially for closures passed through generic helpers.
find . -name '*.rs' -print0 | xargs -0 awk '
  function report(message) {
    print FILENAME ":" FNR ": " message
    failed = 1
  }
  FNR == 1 { inlined = 0 }
  /^[[:space:]]*\/\// { next }
  /is_x86_feature_detected[[:space:]]*!/ && FILENAME != "./cpu.rs" {
    report("keep CPU detection in cpu.rs")
  }
  /target_feature[[:space:]]*\(/ && FILENAME != "./kernels/simd/mod.rs" {
    report("enable instructions through simd::entry")
  }
  /#\[inline\(always\)\]/ { inlined = 1; next }
  /^[[:space:]]*#\[/ { next }
  /fn [a-zA-Z0-9_]+/ && (/: *Simd/ || FILENAME == "./kernels/simd/x86.rs") {
    if (!inlined && !/;[[:space:]]*$/) report("SIMD helper needs #[inline(always)]")
  }
  { inlined = 0 }
  END { exit failed }
'
echo "kernels ok"
