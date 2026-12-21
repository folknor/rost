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

## BEN-001 - The bench restates røst's settings in many spellings, and the claim that they are røst's has diverged

- Beam: `src/config.rs` `default_beam_size`, `bench.toml` `params.beam` default
  "5" (transcribe, encode), `score.rs` `default_value = "5"`, and the hard-coded
  `Search::Beam { width: 5 }` in `score::options()`, which `live` also uses
  (`live` has no `--beam`).
- Language: `transcribe.rs` has `const LANGUAGE: &str = "no"`, parsed at run
  time. Score reads its language from fasit.json, and live uses Norwegian.
  whisper.cpp gets the string, and rost a typed constant from a parse.
- Threads: `transcribe.rs` says every engine gets røst's settings, but røst
  loads with one thread per physical core and every bench defaults to
  `--threads 4`. `bench.toml` says the pass counts were calibrated "on bygg with
  the small model at 6 threads", while its header says "a minute or so on bygg
  at its defaults", and the defaults are 4. So three thread counts describe one
  calibration.
- The retry: røst's full-context retry depends on `is_impossibly_long`, while
  `--context fit-then-full` always retries. That is documented, but the "røst's
  settings" sentence is not true of it.
- Fit: `transcribe.rs::audio_context` and `encode.rs` compute one fixed position
  count for all windows, while `score` and røst use `AudioContext::Fit` per
  window. `bench.toml` documents that. The rule is written three times
  (`audio_context` in transcribe, an inline `match` in encode, `fit()` in score),
  and encode does not share transcribe's tested function. The
  `transcribe::fit` doc mentions `frames` that it does not take.
- Ownership follows whichever module came first. `live.rs` imports
  `crate::score::options`, whose doc says "How every clip is transcribed in
  `live`", so `score`'s `DEFAULT_MARGIN` is live's margin. `encode` and `score`
  import `fit` from `transcribe`.
- Inside rost-bench: `Switch { On, Off }` is defined in `transcribe.rs` and
  `score.rs`. `Cache { F32, Bf16 }` in `encode.rs` and `score.rs` each have a
  `match` to `Format`, and transcribe does the same through the engine names
  `rost` and `rost-bf16`. The beam to `Search` match (`1 => Greedy, n => Beam`)
  is in `transcribe.rs` and `score.rs`. The build string `"rost-whisper, {:?}"`
  is formatted in three files. `micros` exists as `main.rs::micros` (u64,
  saturating) and as a closure in `live.rs` (f64 round, NaN-propagating, see
  BUG-017).

Suggested: the policy item of VL-002, read by all four subcommands through one
`settings.rs`; the whisper.cpp side takes `Language::NORWEGIAN.code()`; the
calibration thread count recorded once next to `passes` and made the default;
encode calls `transcribe::audio_context`; a `cli.rs` with shared `ValueEnum`s
that implement `From` into engine types, one `search(beam)`, one
`micros`. Enforcement: the policy-object test from
VL-002. The prose claim needs a human. (bench-tooling 1.2, 1.3, 1.11, 1.12,
5.1, 10.6)

## BEN-002 - Bench contract tests duplicate pass counts and the work schema can drift

The transcribe and encode fixtures still duplicate the pass counts from
bench.toml. Expose resolved project data to contract test scripts so they
can construct fixture reports from the configured counts for each recording.

The Rust report and Lua allowlist still declare the work-counter keys
separately. Add a check that detects drift across the language boundary
without building an engine or loading a model.

## BEN-005 - Bench calibration is tied to named hosts, and nothing checks the 30 s floor or the threads behind a run

`passes` and `count` are tuned so a run takes 30 to 60 s "on bygg". On kdbrain,
the comment says, a run takes "several times that". On a faster machine, the
documented 30 s floor (the noise guard) is violated silently, and nothing
reports a run that fell below it. `bench.toml` names `bygg` and `kdbrain` and
their CPUs ("kdbrain has avx but not avx2", "on kdbrain use 1"), so when a host
is replaced, every calibration claim goes stale with nothing to flag it. `live`
takes `Instant::now()` directly in both replays. The unclocked replay exists to
simulate a clock, yet job durations still come from the wall, so testing its
gap, age and withdrawal arithmetic requires a real engine. `score` and `live`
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
`fn() -> Duration` passed into `replay`/`clocked`; `score` reports its thread
count; the transcribe Lua sets `OPENBLAS_NUM_THREADS` for the whisper.cpp
engine, if brokkr allows env per call. Enforcement: the wall-floor check, a Lua
test on the call's env, and a type for the clock. (bench-tooling 2.2, 2.3, 6,
11.3)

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
