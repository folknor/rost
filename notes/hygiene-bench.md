# Hygiene: rost-bench and brokkr.d

1. An entry is removed entirely when completely resolved. No historical record
   stays here.
2. Stable IDs never change and are never reused; removal leaves a gap.
3. An entry adjudicated against, verified incorrect, or whose outcome is that no
   action is taken owes comments at the code sites it names - and, where the
   claim touches a documented contract, the relevant `reference/` or `docs/`
   page - before the entry is removed, so the finding is not hunted again.
4. Once all findings are resolved, the file gets deleted.
5. Finding IDs are never written into the code or other documents. They are
   stable only until this document is drained; the next hunt writes new ones,
   and they are never deduplicated through git history. Carry the context
   inline instead.

Filed from the hygiene hunt. This file covers `crates/rost-bench`, `brokkr.d/`, `brokkr.toml` and `.cargo/config.toml`. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## BEN-005 - Bench calibration is tied to named hosts, and nothing checks the 30 s floor or the threads behind a run

`passes` and `count` are tuned so a run takes 30 to 60 s "on bygg". On kdbrain,
the comment says, a run takes "several times that". On a faster machine, the
documented 30 s floor (the noise guard) is violated silently, and nothing
reports a run that fell below it. `bench.toml` names `bygg` and `kdbrain` and
their CPUs ("kdbrain has avx but not avx2", "on kdbrain use 1"), so when a host
is replaced, every calibration claim goes stale with nothing to flag it. `live`
takes `Instant::now()` directly for its clock, so testing its gap, age and
withdrawal arithmetic requires a real engine. `score` and `live`
without `--threads` take the core count from rost-whisper's detection. `score`
has no `--threads` at all and does not print the count, so score runs on
different hosts or cgroup limits are not comparable and do not say so.
whisper.cpp reads `OPENBLAS*`, `GGML*` and `WHISPER*` from the environment.
`bench.toml`'s `capture_env` records them, but nothing sets them. OpenBLAS by
default starts as many threads as there are cores for its own GEMMs regardless of
`--threads`, so the engine-against-engine race likely gives whisper.cpp more
cores than `--threads` says. This is unmeasured, and past `capture_env` records
may show it. Suggested: the Lua fails or warns when the measured wall time is
below the documented floor; the prose describes the calibration target by
property ("the development machine, with AVX2 and 6 physical cores"), or a
`[calibration] host = ...` table records it as data; a `Clock` trait or
`fn() -> Duration` passed into `replay`; `score` reports its thread
count; the transcribe Lua sets `OPENBLAS_NUM_THREADS` for the whisper.cpp
engine, if brokkr allows env per call. Enforcement: the wall-floor check, a Lua
test on the call's env, and a type for the clock. (bench-tooling 2.2, 2.3, 6,
11.3)

## BEN-440 - Speech reports do not say how much decoding a pass did

`work.fallbacks` counts the retries started. All five default temperatures start
together, so it is 5 both when the first retry is accepted early and when the
last one is. The retries that are thrown away can differ in length, and the text
digest does not cover them. On `counting`, a change of 1 in 32768 in the samples
moved the longest retry from 83 to 96 tokens. So when a change to the arithmetic
moves the time of a recording that falls back, the record cannot say whether the
engine got faster or decoded less. Count decoder steps and the rows in them,
apart for the first search and the retries, in `Work` and in the reports. That
raises the speech report schema, after which `--commit` refuses builds from
before it unless the scripts also read the old one, as `kernel.lua` does.

## BEN-441 - A test of the `counting` recording passes without testing on a scalar-only machine

The ignored test `counting_is_decoded_again_by_a_clear_margin` in
`crates/rost-bench/src/transcribe.rs` goes through AVX and AVX2 only. On a machine
with neither it passes without checking anything. That can wait until the
benchmarks matter on something other than x86.

## BEN-006 - `.cargo/config.toml` hard-codes a Debian BLAS path for the whole workspace

`BLAS_INCLUDE_DIRS = "/usr/include/x86_64-linux-gnu/openblas-pthread"` is the
layout of `libopenblas-pthread-dev` on Debian and Ubuntu x86_64. On Arch,
Fedora, NixOS, aarch64, or Debian with the openmp or serial variant, the
directory does not exist. `[env]` without `force = true` does not override an
exported variable, so an operator can inject the right path, but nothing tells
them to. On such a host the whisper-rs-sys build of ggml-blas most likely fails
to find `cblas.h`. Because `brokkr check` builds the whole workspace including
`rost-bench`, the main program's check is refused there too, although røst needs
no BLAS. The `[env]` also applies to every crate's build scripts. Fixes,
strongest first: move `rost-bench` (or its whisper.cpp engine) behind a cargo
feature, or out of the default `brokkr check` members, so the product and the
engine libraries never need a C++ toolchain; detect the path with `pkg-config
openblas` in a small `build.rs` in rost-bench, possible only for its own build,
so the feature split is the real answer; at the least, document the override in
AGENTS.md next to "Its BLAS include path is set in `.cargo/config.toml`".
Enforcement: the feature split is structural, and a brokkr check could verify
the configured path exists before building. (bench-tooling 11.1)

The design hunt (bench 4.2) adds a reason beyond portability: `score` is the
only place that measures whether røst types the right text and the natural
acceptance test for filter changes, yet it is reachable only through the crate
that needs whisper.cpp, OpenBLAS, cmake and libclang. Its alignment and corpus
code use nothing from whisper.cpp, so a small `roest-eval` crate (or a
`roest::eval` module behind a feature) would let `brokkr check` run a fast scored
regression on the committed npsc clips with roest-whisper alone, leaving the
bench crate only the engine comparison.
