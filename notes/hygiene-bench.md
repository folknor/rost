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
  time. `score.rs` uses `Language::NORWEGIAN`, `src/config.rs` has
  `default_language`, and `fasit.json` has `"language": "no"` (BUG-019).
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
`build(compute)` and one `micros`. Enforcement: the policy-object test from
VL-002. The prose claim needs a human. (bench-tooling 1.2, 1.3, 1.11, 1.12,
5.1, 10.6)

## BEN-002 - The Rust-to-Lua contract is restated by hand and stores unstable spellings

- The work-counter field list exists four times: `rost-bench/src/main.rs`
  `work()`, `brokkr.d/transcribe.lua`, `brokkr.d/live.lua` (inline lists), and
  the prose in `bench.toml`. Adding a counter to `rost_whisper::transcript::Work`
  takes four edits, and forgetting a Lua one silently drops the field from stored
  records. The Lua allowlist is right by design, for privacy.
- Each Lua script hand-rolls its "field must be non-nil" loops, and `live.lua`
  has three tolerance policies (required fields, optional new counters, and a
  conditionally required `cancelled`).
- `format!("rost-whisper, {:?}", compute.isa().level())` stores the Debug output
  of an enum in every record and compares it across commits, so renaming a
  `Level` variant changes stored data with no version bump. `IsaLevel` in the
  kernel bench is a third enum mirroring `Level`.
- `bench_tests/transcribe.lua` restates `PASSES = 50`, `"--passes" == "50"`,
  `pass_list(800)` for `short` and `#call.argv == 21`, and `encode.lua` restates
  `report(130)`, `"130"` and `#call.argv == 19`. Commit 80d09bc ("Raise benchmark
  passes") is exactly the change that forces edits here. The tests are meant to
  pin the contract (the recording decides the passes), not the number.

Suggested: one shared Lua module for the field lists and a
`require_fields`/`optional_fields` helper, if brokkr's Lua supports `require`; a
Rust test that serialises a `Work` and asserts its key set equals a const list
the Lua tests also assert, or `Serialize` on `Work` behind a feature so the key
set is structural; a stable `Level::name()`, by exhaustive match, used by the
kernel bench's `--isa` as well; tests that read `passes.transcribe` from the data
table and assert the argv set rather than its length. Enforcement: the tests and
the type. (bench-tooling 1.4, 1.9, 3.4, 5.2)

## BEN-003 - Two independent default sets for the same bench commands

- `bench.toml` params have defaults, and the clap definitions in four Rust files
  have their own.
- Several clap defaults are never reached through brokkr, because the Lua always
  passes the flag: `transcribe --context`, `--margin`, `--prompt` and
  `--encoder-weights`, `encode --margin`, `live --passes`, `--silero` and
  `--slowdown`. They apply only to hand runs, a second set of defaults nothing
  checks.
- `encode` has no clap default for `--context`, `--encoder-weights` or
  `--audio-cache`, but has one for `--margin`. `transcribe` has defaults for
  those, and `score` has its own.
- `live --threads` is optional, while `bench.toml` forces 4.

`params.clock = { choices = ["independent"] }` is a switch with one value since
it was added, there only to make `live.lua` add `--clocked`, although the bench
name `live-clock` already says so. One test,
`revisions_count_words_even_when_text_grows_or_changes_status`, sits at module
level in `live.rs`, outside a `cfg(test)` module, unlike every other file.
`transcribe` keeps every pass's text (`texts: Vec<String>`, up to 1300 passes on
`short`) only to compare with the first. `score` loads every clip up front for
all models. `bench.toml` has one comment line over 200 characters, and
`live.rs::report` prints about 300 characters with fourteen numbers on one line.
whisper.cpp's `FullParams` are built inside the timed loop while rost's options
are built outside, so the two engines' timed regions differ in shape (the cost
is tiny). `encode` checks `audio.positions == positions` after a
`Decoder::new` that has already consumed the window. `kernel.rs` `q5_0` sizes its
PRNG bytes with an integer division that would quietly under-allocate for
columns that are not a multiple of the block (fine for 768, a trap for a new
shape). Suggested: the Rust binary has no defaults for bench-facing subcommands
and `bench.toml` is the single owner (`score`, used outside brokkr, takes its
defaults from the policy item); branch on the bench name if brokkr exposes it;
compare passes on the fly. Enforcement: a test that every `#[arg]` in
bench-facing subcommands is required. (bench-tooling 2.1, 3.3, 8, 10.3, 10.4,
10.5, lateral)

## BEN-004 - The kernel bench's model shapes are a frozen copy that says nothing about being frozen

`kernel.rs` has `STATE 768`, `HEADS 12`, `VOCAB 51_865` and `AUDIO 1500`, and
`attention_audio_layers` writes `(12, 12, 768)` and `(24, 16, 1024)` for small
and medium instead of using `HEADS`/`STATE`. `src/stt.rs` has its own
`FULL_CONTEXT = 1500` (VL-002). The kernel bench runs without a model, and a
case name promises a shape that does not change, so this copy must exist. What
is missing is a statement that it is frozen. Suggested: a
`const SMALL: Dims` and `const MEDIUM: Dims` table with a comment that the case
names freeze it, which the attention-audio cases read. Enforcement: an ignored
test that the table matches a loaded model's `dims` when `models/` is present.
(bench-tooling 1.7)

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

## BEN-007 - `score` reads fixtures nobody pins

`bench.toml` pins every recording and model by xxhash, but `score` reads the
same files without a digest, and the `npsc-short-south` and `npsc-short-east`
clips are not in `bench.toml` at all, so nothing pins them. `fasit.json`'s clip
field `tests` is used by nobody. serde ignores it silently because there is no
`deny_unknown_fields`, so a misspelled optional key would be ignored as well
(`accept` and `ignore` are required, so misspelling those fails). Suggested:
`fasit.json` carries the digests, or `score` reads them from `bench.toml`; add
`deny_unknown_fields`, or document `tests` as a comment field. Enforcement: a
check in `score` and the serde attribute. Fetching the models themselves is F331
in `notes/findings.md`. (bench-tooling 4.2, 10.2)
