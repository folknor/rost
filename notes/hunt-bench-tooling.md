# Hygiene hunt: bench-tooling

Scope: `crates/rost-bench`, `brokkr.d/` (bench.toml, Lua scripts, bench_tests, speech fixtures and
their scripts), `brokkr.toml`, `.cargo/config.toml`. Neighbours touched where a question led there:
`src/stt.rs`, `src/main.rs`, `src/config.rs`, `crates/rost-live/src/job.rs`,
`crates/rost-whisper/src/pool.rs`.

Existing enforcement read first: `brokkr.toml` has four `dependency_rule`s (library crates' allowed
dependencies) and nothing else that guards this scope. The workspace clippy table in `Cargo.toml`
denies casts, `unwrap_used`, `too_many_lines`, `too_many_arguments` and similar, and
`rost-bench` opts in with `[lints] workspace = true`. Lua contract tests in `brokkr.d/bench_tests/`
are the only check on the Rust-to-Lua JSON contract. Nothing checks that the bench's settings
match røst's, that duplicated constants agree, or that the documented paths exist.

Findings are not ranked.

---

## 1. One value, one owner

### 1.1 The context margin of 100 has at least nine spellings, and the production owner is private

- `src/stt.rs` `CONTEXT_MARGIN: usize = 100` (private const in the binary crate, with the
  rationale for the value).
- `crates/rost-live/src/job.rs` `preview_options`: `margin: 100` literal.
- `crates/rost-bench/src/transcribe.rs`: `default_value_t = 100` and the doc "røst gives 100".
- `crates/rost-bench/src/encode.rs`: `default_value_t = 100`.
- `crates/rost-bench/src/score.rs`: `DEFAULT_MARGIN: u16 = 100`, used for both the flag and
  `options()` that `live.rs` reads.
- `brokkr.d/bench.toml`: `params.margin` default `"100"` on transcribe and on encode.
- `brokkr.d/bench_tests/transcribe.lua` and `encode.lua`: expect `--margin 100`.

They agree today. The rationale lives only beside the copy nobody else can import, so a change to
`CONTEXT_MARGIN` after another listening study will leave every bench measuring the old røst
while bench.toml's comments say "røst's silence after the audio". The bench.toml/Lua copies must
be duplicated (brokkr params are declared in TOML), but nothing keeps them in step.
Fix: move røst's transcription policy (margin, beam, suppress_non_speech, language, the
full-context retry) out of the binary into a library item that both `src/stt.rs` and
`rost-bench` read (a `rost_whisper::presets` or a small `rost-policy` module; `rost-live` could
take it as well instead of its literal). The Rust copies then collapse to one. The TOML default
can be checked by a `rost-bench` unit test that parses `brokkr.d/bench.toml` and asserts
`params.margin.default == POLICY.margin`. Enforceable: a test.

### 1.2 Beam 5 and language "no" are restated per site, in two spellings

- Beam: `src/config.rs` `default_beam_size`, bench.toml `params.beam` default "5" (transcribe,
  encode), `score.rs` `default_value = "5"` and the hard-coded `Search::Beam { width: 5 }` in
  `score::options()` (which is also what `live` uses; live has no `--beam`).
- Language: `transcribe.rs` `const LANGUAGE: &str = "no"` parsed at run time
  (`LANGUAGE.parse::<Language>()?`), `score.rs` `Language::NORWEGIAN`, `src/config.rs`
  `default_language`, and `fasit.json` `"language": "no"`, which `score` prints and then ignores
  (see 10.1). whisper.cpp gets the string, rost the typed constant from a parse. Fix as 1.1; the
  whisper.cpp side can take `Language::NORWEGIAN.code()` so there is one spelling. Enforceable by
  the same policy-object test.

### 1.3 The claim "the settings below are røst's" has already diverged in threads and retries

`transcribe.rs` says every engine gets røst's settings. røst loads with
`EngineOptions::default()` (one thread per physical core, detected from `/proc` and `/sys` in
`rost-whisper/src/pool.rs`); every bench defaults to `--threads 4`. bench.toml line on passes
says counts were calibrated "on bygg with the small model at 6 threads", while the header says
"a minute or so on bygg at its defaults", and the defaults are 4. Three different thread counts
describe the same calibration. røst's full-context retry is conditional on
`is_impossibly_long`; `--context fit-then-full` always does it (documented, but the
"røst's settings" sentence is not true of it). Fix: say which settings are røst's and derive
them (1.1); record the calibration thread count once, next to `passes`, and make it the default.
Not mechanically enforceable beyond the policy test; the prose claim needs a human.

### 1.4 The work-counter field list exists four times

`crates/rost-bench/src/main.rs` `work()`, `brokkr.d/transcribe.lua`, `brokkr.d/live.lua` (inline
lists), and the prose in bench.toml. Adding a counter to `rost_whisper::transcript::Work` means
four edits; forgetting the Lua ones silently drops the field from stored records (the Lua is an
allowlist by design, which is right for privacy). Fix: one Lua module (`brokkr.d/fields.lua` or a
shared `local WORK = ...` if brokkr supports `require`) for both scripts, and a Rust test that
serialises a `Work` and asserts its key set equals a const list the Lua tests also assert. Better:
derive `Serialize` on `Work` behind a feature so the key set is structural. Enforceable: a test.

### 1.5 The `--threads` field means two different things in stored records

`transcribe` reports `"threads": args.threads` (what was asked), `encode`, `live` report
`compute.threads()` (what the engine actually runs). Comparisons across benches with
`brokkr results` read the same field name. Fix: report both (`threads_requested`,
`threads`), or always the engine's value for rost. Enforceable only by a test per report.

### 1.6 Sample rate and VAD frame duration respelled in `live.rs`

`const RATE: f64 = 16_000.0` restates `rost_whisper::SAMPLE_RATE`. The unclocked replay
advances the clock by a literal `0.032` ("the next frame"), which is
`rost_vad::FRAME_SAMPLES / RATE`; the clocked replay in the same file uses `FRAME_SAMPLES`.
Two spellings of the same frame in one file. Fix: derive both from the crates' constants.
Enforceable: a text rule forbidding `16_000` / `0.032` literals in `crates/rost-bench`, or simply
review. (The same `16_000.0` literal is sprinkled through `src/main.rs` probes, neighbouring.)

### 1.7 Model shapes restated in `kernel.rs`

`STATE 768`, `HEADS 12`, `VOCAB 51_865`, `AUDIO 1500`, and in `attention_audio_layers` the
literals `(12, 12, 768)` and `(24, 16, 1024)` for small and medium, which repeat `HEADS`/`STATE`
rather than using them. `src/stt.rs` has its own `FULL_CONTEXT = 1500`. These must be
duplicated in a sense (the kernel bench runs without a model, and a case name is a promise that
its shape does not change), so they are a frozen copy, not a live one. What is missing is the
statement of that: a `const SMALL: Dims = ...; const MEDIUM: Dims = ...` table with a comment that
it is frozen by the case names, and the attention-audio cases reading it. A test could assert the
table matches a loaded model's `dims` when `models/` is present (ignored test). Enforceable: an
ignored test.

### 1.8 Model and VAD paths spelled in four places

`models/stt/nb-whisper-small-q5_0.bin` and `models/vad/silero_vad.onnx` appear in bench.toml
`[data.*]`, `live.rs` `--silero` default (relative to cwd), `bench_tests/transcribe.lua`,
`encode.lua`, `live.lua` (with `project_root`), the bench.toml score example, `src/config.rs`
(`./models/vad/silero_vad.onnx`), and the `#[ignore]` reasons and `CARGO_MANIFEST_DIR` path in
`rost-vad/src/silero.rs`. See 11.2 for the host side. The Lua tests could read the path from the
bench's data table if brokkr's test harness exposes it; otherwise they are a necessary copy kept
in step only by failing. Enforceable: if the harness exposes `data`, a test.

### 1.9 Bench tests restate pass counts and argv lengths

`bench_tests/transcribe.lua` `PASSES = 50`, `"--passes" == "50"`, `pass_list(800)` for `short`,
`#call.argv == 21`; `encode.lua` `report(130)`, `"130"`, `#call.argv == 19`. Commit 80d09bc
("Raise benchmark passes") is exactly the change that forces edits here. The tests are meant to
pin the contract (recording decides passes), not the number. Fix: read
`passes.transcribe` for the default recording from the data table in the test, and assert the
argv set rather than its length. Enforceable: the test itself, once rewritten.

### 1.10 WAV reading has three implementations that already disagree

`crates/rost-bench/src/wav.rs` (chunk walker, refuses a cut-off chunk, requires `fmt ` before
`data`, refuses empty audio), `src/main.rs` `read_wav_pcm16_mono_16k` (silently truncates a
cut-off chunk with `.min(bytes.len())`, accepts `data` before `fmt `, accepts zero samples,
requires 44 bytes), and symphonia in the main binary for other inputs. Both scale by
`i16::MAX`; the kernel bench's `noise`, `rost-whisper/src/mel.rs` tests and
`encoder/reference.rs` scale by `32768.0`. `wav.rs` says "scaled as røst scales it": true only
because the copies happen to agree. The divergence in truncation is a fact today: a damaged
recording that `probe-dictation` or `transcribe` in røst accepts is refused by the bench, and vice
versa for data-before-fmt. Fix: one PCM-16 reader with one scaling rule, in a crate both depend on
(rost-whisper has `SAMPLE_RATE`; a tiny `wav` module there or in a shared util crate), and one
`f32::from(s) / 32768.0` vs `/ i16::MAX` decision. Enforceable: structural (one function) plus a
text rule on `i16::MAX)` divisions.

### 1.11 Enum and mapping duplicates inside rost-bench

`Switch { On, Off }` is defined in `transcribe.rs` and again in `score.rs`. `Cache { F32, Bf16 }`
in `encode.rs` and `score.rs`, each with its own `match` to `Format`, and `transcribe.rs` does
the same thing through the engine names `rost`/`rost-bf16`. The beam-to-`Search` match
(`1 => Greedy, n => Beam`) is in `transcribe.rs` and `score.rs`. `"rost-whisper, {:?}"` build
string is formatted in three files. `micros` exists as `main.rs::micros` (u64, saturating) and as
a closure in `live.rs` (f64 round, NaN-propagating). Fix: a `cli.rs` with shared `ValueEnum`s
that implement `From` into engine types, one `search(beam)`, one `build(compute)`, one micros.
Enforceable: structural only.

### 1.12 `live` borrows its options from `score`

`live.rs` imports `crate::score::options`, whose doc says "How every clip is transcribed in
`live`, and here at the defaults". So the scorer owns the live bench's settings, and `score`'s
`DEFAULT_MARGIN` is also live's margin. `encode` and `score` import `fit` from `transcribe`.
Ownership follows whichever module was written first. Fix: a `settings.rs` (or the policy item of
1.1) that all four read. Enforceable: structural.

---

## 2. Values nobody can find, change, or trust

### 2.1 No single answer to "what are this scope's tunables?"

Tunables are spread across bench.toml params (with defaults), `[data.recordings].passes`,
`[data.kernels].count`, clap defaults in four Rust files (some of which are never reached
through brokkr because the Lua always passes the flag: `transcribe --margin`, `--context`,
`--prompt`, `--encoder-weights` defaults are dead from brokkr, live from `brokkr run
rost-bench -- ...`), and module constants (`kernel.rs` shapes, `live.rs` clock step). The clap
defaults and bench.toml defaults are two independent default sets for the same commands:
`encode` has no clap default for `--context`/`--encoder-weights`/`--audio-cache` but has one for
`--margin`; `transcribe` has clap defaults for those; `score` has its own; `live` has
`--threads` optional while bench.toml forces 4. Fix: either the Rust binary has no defaults (all
required, bench.toml is the one owner) or bench.toml has none and reads them from `rost-bench
--help`-like metadata. The first is simpler and matches "brokkr is how you run it". `score` is
outside brokkr and needs its own defaults, which should then come from the policy item.
Enforceable: a test that every `#[arg]` in bench-facing subcommands is required, or by review.

### 2.2 Passes and kernel counts are calibrated per host, in one host's terms

`passes` and `count` are tuned so a run takes 30 to 60 s "on bygg". On kdbrain the comment says
"several times that". On a faster machine the floor of 30 s (documented as the noise guard) is
silently violated. Nothing reports when a run fell below the floor. Fix: the harness knows wall
time; the Lua could `fail` or warn when the measured wall is below the documented floor, turning
the prose rule into a check. Enforceable: a check in the bench script.

### 2.3 No injection point for the clock in `live`

`live.rs` takes `Instant::now()` directly in both replays; the unclocked replay's whole point is a
simulated clock, but job durations still come from the wall. A test of the gap/age/withdrawal
arithmetic must run a real engine. Fix: pass a `fn() -> Duration` or a `Clock` trait into
`replay`/`clocked`; the unclocked replay can then be tested with fixed job times. Enforceable: a
type.

---

## 3. One channel, one implementation

### 3.1 The privacy rule is stated for timed benchmarks but two subcommands print speech

`main.rs` says a recording's text must not reach stdout or stderr "which brokkr keeps". That holds
for `--json` paths. `score` prints every answer and transcript; `live` without `--json` prints
both texts on mismatch and every update with `--show-text`; `transcribe --show-text` prints the
text. These are deliberate for humans outside brokkr, but nothing structural stops a bench script
from passing `show_text = true` or calling `score`. Fix: make the text-printing modes a separate
subcommand set, or have the JSON writer the only stdout path for subcommands brokkr calls, and a
Lua test asserting no bench passes `--show-text`. Enforceable: the existing Lua tests could assert
`--show-text` never appears in argv.

### 3.2 NaN becomes `null` in live's JSON, and the Lua treats `null` as missing

`live.rs` `json_report`: `micros(f64::NAN)` for `first_update_us` when there is no update while
speaking, `gap_median_us`/`gap_max_us` when there are fewer than two, `age_*` when none are
finite. `serde_json` turns non-finite floats into `null`. `live.lua` requires every
`PASS_FIELDS` entry to be non-nil, and a decoded JSON null is very likely nil there. So a short
recording, a large `--slowdown`, or a slow host (kdbrain) where the first update lands after the
end of speech fails the run with "the harness reported no gap_median_us" rather than recording
the fact. That is a latent bug, and the message points at the harness, not the condition. Fix:
make these fields `Option` and store absent explicitly, or report counts that make the condition
visible, and let the Lua accept null for those fields. Enforceable: a Lua test with a replay that
has zero or one update.

### 3.3 Operator-facing lines

`live.rs::report` prints one line of about 300 characters with fourteen numbers. `score` prints
`Missing clip: NAME` on stdout among results rather than as a warning. Neither uses `tracing`
(rost-bench has no logging dependency at all; the only diagnostic channel is anyhow on exit).
That is a defensible choice for a bench binary, but then "missing clip" should be an error or go
to stderr (see 4.1). Not mechanically enforceable beyond a "no println outside report modules"
text rule.

### 3.4 Stored `build` uses `Debug` of an enum as data

`format!("rost-whisper, {:?}", compute.isa().level())` is stored in every record and compared
across commits. Renaming the `Level` variant (or adding a field to it) changes stored data
without a version bump. Fix: a stable `Level::name()` that the kernel bench's `--isa` choices also
use (today `IsaLevel` is a third enum mirroring `Level`). Enforceable: a type (exhaustive match to
`&'static str`).

---

## 4. Errors

### 4.1 `score` swallows a missing clip

A clip in `fasit.json` whose WAV does not exist prints `Missing clip` and is left out of the
total. A typo in `fasit.json` or a fixture not regenerated silently improves the score (fewer
words to get wrong). The total line does print the clip count, which is the only hint. Fix: fail by
default; `--allow-missing` if partial checkouts are a real use. Enforceable: a test.

### 4.2 `score` does not verify fixtures; the benches do

bench.toml pins every recording and model by xxhash. `score` reads the same files with no
digest, and the `npsc-short-south`/`npsc-short-east` clips are not in bench.toml at all, so
nothing pins them. Fix: `fasit.json` carries the digest, or `score` reads the hashes from
bench.toml. Enforceable: a check in `score`.

### 4.3 Errors that lose context

`whisper_cpp` returns `state.full(params, samples)?` and `context.create_state()?` with no
context; `live` returns `receive.recv()?` (a disconnected worker, meaning the worker panicked,
surfaces as "receiving on a closed channel"). `live.rs` "invalid slowdown" does not say the value.
`transcribe` "the passes gave different texts" does not say which pass. Small each; the aggregate
is that a failing bench run in brokkr's log rarely says enough to act on. Enforceable: no.

### 4.4 A worker panic in `clocked` is not distinguished

Inside `thread::scope`, a panic in the worker closes `reply`; the main loop then errors on
`recv` and the scope rethrows the panic on exit. Which of the two the operator sees depends on
ordering. Fix: join the worker explicitly and report its panic. Enforceable: no.

---

## 5. Policy invented per call site

### 5.1 "Fit" is computed differently by bench and engine, by design, in two places

`transcribe.rs::audio_context` and `encode.rs` compute one fixed position count for all windows
(`fit(margin).positions(samples / SAMPLES_PER_FRAME, full)`), while `score` and røst use
`AudioContext::Fit` per window. bench.toml documents this. It is still one rule written three
times (`audio_context` in transcribe, an inline `match` in encode, `fit()` in score), and encode
does not share transcribe's tested `audio_context` function. Fix: encode calls
`transcribe::audio_context` (or the shared settings module). Enforceable: structural.

### 5.2 Output-field validation is per script

Each Lua script hand-rolls "field must be non-nil" loops, and `live.lua` has three different
tolerance policies (required fields, optional new counters, conditionally required `cancelled`).
Fix: one helper (`require_fields(report, list)`, `optional_fields`) shared by scripts.
Enforceable: structural, if brokkr's Lua supports shared modules.

### 5.3 The two live replays define "audio shown to" differently

Unclocked: `shown` starts at `0.0`, keeps its old value across updates that change nothing,
and after a commit takes the `max` of piece ends. Clocked: `NaN` when the committed text is
empty, else the `last()` piece's end. So `age_*` differ between `live` and `live-clock` for the
same screen state (unclocked counts an age from zero before anything is visible; clocked skips
it). The two benches are documented as having "the same metrics". This has already diverged.
Fix: one `observe` used by both replays. Enforceable: a unit test feeding the same snapshot
sequence through both paths.

---

## 6. Ambient dependencies

- `live.rs` reads `Instant::now()` directly (2.3).
- `score` and `live` without `--threads` take the core count from `rost-whisper`'s detection
  (`available_parallelism`, `/proc/self/status`, `/sys/.../thread_siblings_list`). `score` has
  no `--threads` flag at all and does not print the count it used, so two score runs on
  different hosts or under different cgroup limits are not comparable and do not say so.
- `live --silero` defaults to a path relative to the current directory (11.2).
- whisper.cpp reads `OPENBLAS*`/`GGML*`/`WHISPER*` from the environment. bench.toml's
  `capture_env` records them, which is the right move, but nothing sets them. OpenBLAS by default
  starts as many threads as cores for its own GEMMs regardless of `--threads`, so the
  "engine against engine" race likely gives whisper.cpp more cores than `--threads` says unless
  the operator exports `OPENBLAS_NUM_THREADS`. I have not measured this; it is worth checking
  with `capture_env` records of past runs. Fix: the transcribe Lua sets
  `OPENBLAS_NUM_THREADS=1` (or equal to threads) for the whisper.cpp engine, if brokkr allows
  per-call env. Enforceable: a Lua test on the call's env.

---

## 7. Shared state and locking

`live.rs::clocked` is sound by structure: one worker, one job in flight (`running`), Live owned by
the audio loop. One subtle point: after `before.done`, if `running`, the loop blocks on
`receive.recv()` for the in-flight job; `replay.done` is taken before that, so work of a preview
that finishes after the final is counted but its latency is not, as the comment says. Nothing
else here holds locks.

---

## 8. Unbounded growth

- `transcribe` keeps every pass's full text (`texts: Vec<String>`) only to compare with the
  first; `passes` up to 1300 on `short`. Comparing on the fly and keeping one text would do.
- `live` keeps every `Update` per replay; bounded by jobs, fine.
- `score` loads every clip's samples up front for all models; fine at five clips, grows with
  `fasit.json`.
None are dangerous today.

---

## 9. Secrets or personal data in diagnostics

Covered by 3.1. Speech text reaches stdout in `score`, `live` (text mode) and `transcribe
--show-text`. The NPSC clips are public CC0 parliament speech, the flite clips made up, so the
fixtures are not personal data; the rule matters for the user's own `dump.wav`, which the old
transcribe bench used (changelog v2) and `transcribe --recording` still accepts. The Lua
allowlists are a good structural defence; 3.1 is the remaining hole.

---

## 10. Code that is no longer load-bearing

### 10.1 `fasit.json` `language` is read and ignored

`score.rs` deserialises `Key.language`, prints it, and transcribes with `Language::NORWEGIAN`
regardless. A key file for another language would print its language and score Norwegian. Either
parse and use it, or drop the field. Enforceable: a test, or `deny(dead_code)` cannot catch it
because it is printed.

### 10.2 `fasit.json` clip field `tests` is unused

The test fixture in `score.rs` has `"tests": "independent accepted forms"`, silently ignored by
serde (no `deny_unknown_fields`). That means a misspelled `accept`/`ignore` key in `fasit.json`
would also be ignored... except they are required, so a misspelling fails; an extra misspelled
optional key would not. Add `#[serde(deny_unknown_fields)]` if `tests` is not wanted, or make it
a documented comment field. Enforceable: the serde attribute.

### 10.3 `params.clock = { choices = ["independent"] }`

A choice with one value, existing only to make `live.lua` add `--clocked`. The bench name
`live-clock` already says it. Fine as a marker, but it is a switch with one value since it was
added; `live.lua` could branch on the bench name instead if brokkr exposes it.

### 10.4 `#[test]` at module level in `live.rs`

`revisions_count_words_even_when_text_grows_or_changes_status` sits outside a `cfg(test)` module,
unlike every other file. Harmless; inconsistent.

### 10.5 Clap defaults unreachable from brokkr

See 2.1: the defaults on `transcribe --context`, `--margin`, `--prompt`, `--encoder-weights`,
`encode --margin`, `live --passes`, `live --silero`, `live --slowdown` are never used when brokkr
runs the bench, because the Lua passes every flag. They are live only for hand runs, and are a
second, unchecked set of defaults.

### 10.6 `transcribe::fit` doc mentions `frames` that it does not take

"røst's context for audio of `frames` mel frames" but the function takes only `margin`. Stale doc.

### 10.7 `.brokkr` and `make.sh`

`speech/make.sh` and `npsc.sh` are documented as not the source of truth (the WAVs are). That is
honest; they are load-bearing only as provenance. `npsc.sh` takes the archive path as an argument,
good. Nothing superseded sits beside them.

---

## 11. Host assumptions and writes

### 11.1 `.cargo/config.toml` hard-codes a Debian multiarch BLAS path for the whole workspace

`BLAS_INCLUDE_DIRS = "/usr/include/x86_64-linux-gnu/openblas-pthread"` is the layout of Debian
and Ubuntu's `libopenblas-pthread-dev` on x86_64. On Arch, Fedora, NixOS, aarch64, or a Debian
host with the openmp or serial variant, the directory does not exist. Because `[env]` without
`force = true` does not override an exported variable, an operator can inject the right path,
which is the one saving grace, but nothing tells them to. What happens on a differing host: the
whisper-rs-sys build of ggml-blas most likely fails to find `cblas.h`, a refusal at build time;
and because `brokkr check` builds the whole workspace including `rost-bench`, the main program's
check is refused on that host too, although røst itself needs no BLAS. The `[env]` also applies
to every crate's build scripts, not just whisper-rs-sys. Fix options, strongest first: move
`rost-bench` (or its whisper.cpp engine) behind a cargo feature or out of the default
`brokkr check` members so the product and the engine libraries never need a C++ toolchain; have
the bench's build detect the path with `pkg-config openblas` (whisper-rs-sys may not support this,
in which case a small `build.rs` in rost-bench that sets it is possible only for its own build,
so the feature split is the real answer); at minimum, document the override in AGENTS.md next to
the existing "Its BLAS include path is set in `.cargo/config.toml`". Enforceable: the feature
split is structural, and a brokkr check could verify the configured path exists before building.

### 11.2 Models must be at a fixed relative path on every machine

bench.toml: "must be at the same path on every machine", `models/...` relative to the project.
`models/` is gitignored, and nothing in the repository says how to get the pinned files (the
xxhashes say which bytes, not where from). On a host without them, brokkr's data check refuses,
which is the right outcome; but the refusal names a digest, not a source. Fix: put the download
source (HuggingFace repo and revision) next to each `[data.models.*]` entry, and if brokkr
supports it, a fetch command. Writes: none from this scope, which is good; any future fetch should
write into `models/` (project-owned, ignored), not a HuggingFace cache.

`live.rs` `--silero` default `models/vad/silero_vad.onnx` resolves against the current directory,
so `brokkr run rost-bench -- live ...` works only from the repository root, and the bench.toml
`score` example's `--model models/stt/...` likewise. A wrong cwd is a clear refusal
("cannot load ..."), not a wrong answer. Fix: no default (required flag), or resolve against
`CARGO_MANIFEST_DIR/../..` as `rost-vad`'s tests do, which is itself an install-layout
assumption. Required flag is cleaner. Enforceable: clap `required`.

### 11.3 Host names in durable config

bench.toml names `bygg` and `kdbrain` (and its CPU) as the hosts the counts are calibrated for,
and "kdbrain has avx but not avx2", "on kdbrain use 1". This is configuration knowledge about
specific machines living in prose. When a host is replaced, every "on bygg" calibration claim
goes stale with nothing to flag it. The `host:` line that `brokkr results --compare` prints is
the mechanical part; the prose should describe the calibration target by property ("the
development machine, with AVX2 and 6 physical cores") rather than name, or the calibration should
be recorded as data (a `[calibration] host = ...` table) that a run can compare against.
Enforceable: partly, via 2.2's wall-floor check.

### 11.4 ISA availability is handled well

`kernel --isa` refuses on a CPU without the instructions, and the Lua test asserts no ISA is
assumed. The kernel unit test uses `Isa::detect()`, so on a host without AVX2 it tests a
different path than on bygg but still passes. Good as is.

### 11.5 Page cache warming

The Lua `preflight` asks brokkr to warm model and recording into the page cache and refuses if it
cannot. That is host behaviour (memory pressure, a model larger than free RAM, a tmpfs) handled
as a refusal, which is right. The `encode` and `transcribe` benches assume the 30 s floor is
dominated by compute, not reads, which the warming guarantees.

### 11.6 Writes

Nothing in rost-bench writes files. The speech scripts write into `brokkr.d/speech/` (owned,
committed fixtures) after `cd "$(dirname "$0")"`, with `-y` overwrite, which is the intended
location. `npsc.sh` uses `realpath "$1"` before the `cd`, correctly. Benchmark records go to
brokkr's own `.brokkr/` (ignored, brokkr-owned). No writes outside owned locations found.

---

## Lateral findings

- `score --live` builds a `rost_live::transcribe` with `score::options`, whose margin is
  `--margin`, but rost-live's previews hard-code margin 100 (`job.rs`) regardless of the caller's
  options. So `score --live --margin 50` changes only the final decodes. If that is intended,
  it is undocumented; if not, `preview_options` should keep the caller's `audio_context`.
- `encode` asserts `audio.positions == positions` after building the decoder; the assertion would
  fire for the encode step, but its message "the window was not encoded" is checked after a
  `Decoder::new` that already consumed it. Minor ordering.
- `transcribe` with whisper.cpp builds `FullParams` inside the timed loop; rost builds its options
  outside. The cost is tiny, but the two engines' timed regions are not the same shape.
- `kernel.rs` `q5_0` takes `rows * cols / Q5_0_BLOCK * Q5_0_BLOCK_BYTES` bytes from the PRNG and
  overwrites the scale; if `cols` were not a multiple of the block, integer division would quietly
  under-allocate and `from_q5_0` would refuse. Fine for 768, a trap for a new shape.
- bench.toml line 76 is a single comment line of over 200 characters, unlike the rest of the file.
