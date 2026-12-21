# Hunt: bench (`crates/rost-bench`)

Scope: `crates/rost-bench/src/*`, `brokkr.d/bench.toml`, its Lua glue where the binary's contract meets it,
and the library code the bench re-decides (`roest::live::{policy, filter, job, mod}`, `roest::wav`,
`roest_whisper::{options, transcript, mel}`, `roest-cli` `stt.rs` and `live_test.rs`).

Headline: the biggest problem is not inside the bench. Since "Clean previews too" (792846c), the
`live` and `live-clock` benches measure a pipeline røst no longer runs. They show and verdict raw
Whisper text, they never pay for the cleaner's full-context retry, and they replay through
standalone `Live` rather than `LiveListener`. After that, the main theme is that the bench
translates engine settings into whisper.cpp terms, the JSON report, and Lua's view of it, in hand-kept
copies. Each copy is only partly checked.

---

## 1. Findings that are bugs or measure the wrong thing

### 1.1 The live benches measure raw text, not what røst shows or types
`live.rs` runs every job with `Job::run` and hands it back with `Live::apply(&job, &transcript)`.
Two things differ from the product:
- `roest-cli/src/live_test.rs` (and the `Transcriber` in `stt.rs`) run finals through
  `filter::Cleaner::final_text` and previews through `filter::preview_text`, then call
  `apply_final` / `apply_preview`.
- `roest::live` says in its own module docs that `apply` passes the model's text "repetitions and all".

The consequences:
- The final-text digest (the verdict) is the digest of unfiltered text. A cleaner change never moves
  it, and a hallucination that røst filters still counts.
- `withdrawals`, `words_erased`, `max_erased` and `revisions` count churn in text the user never sees.
  A preview hallucination that `preview_text` removes still shows up as churn here.
- The cleaner's `TooLong` full-context retry is never timed. `final_after_end_us` and `busy_us` miss the
  most expensive path a looping piece can take.

`score --live --clean` does go through `transcribe_clean`, so scoring and timing look at two different
pipelines without saying so.

Fix: the bench should not own a job loop at all (see 2.5 and 3.3). Until it doesn't, it should at least
use `Cleaner` and `preview_text` the way live-test does.

### 1.2 The live benches replay through `Live`, not `LiveListener`
The `roest::live` docs say the two cut in different places: `Live` cuts on the next whole frame, while
`LiveListener` cuts where the listener does. røst uses the listener path. So the bench's pieces, and
its final text, can differ from røst's on the same audio. There is no bench of the listener path
(wake, endpoint, then live text) at all.

### 1.3 The whisper.cpp translation drops options silently
`transcribe.rs::whisper_cpp` maps a `TranscribeOptions` by reading a few fields: `search`, `language`,
`suppress_non_speech`, and whether `fallback_temperatures` is empty. It ignores the rest:
- `timestamps` and `recover_missed_speech`
- `thresholds`
- `max_tokens` and `stop_on_repetition`
- the actual temperature ladder (whisper.cpp uses its own increment)
- `prompt`, guarded by a separate `ensure!`

If `policy::options` changes any of these (it already sets `suppress_non_speech` and keeps
timestamps on), whisper.cpp quietly runs a different configuration, and the "engine vs engine"
comparison stops being fair. Nothing fails.

`main.rs::work` already uses the right trick: an exhaustive destructure, so that a new field breaks the
build. Apply the same to `TranscribeOptions` in a dedicated `whisper_cpp.rs`. Every field gets mapped,
asserted at its default, or refused with a typed error.

### 1.4 Three answers to "what does a failed or interrupted job mean"
- `live.rs` non-clocked: any error is fatal (`?`).
- `live.rs` clocked (`Replay::complete`): `Cancelled` on a cancelled job leads to `Live::abandon`.
  Any other error is fatal.
- `live_test.rs::Text::collect`: a failed preview leads to `retry`, and a failed final leads to
  `fail_final`. It never calls `abandon`.

The `Live` docs say an interrupted job goes back with `retry`, and that `abandon` has no limit and never
fails a piece. So the clocked bench uses the "never fails" path, and its numbers can never show a
piece-retry limit being hit.

The library should own this mapping, for example:

```rust
Live::complete(&job, Result<Outcome>)
```

with a typed `Outcome::{Preview(Transcript, String), Final(String)}`. That type currently exists only
privately in `live_test.rs`.

### 1.5 The kernel comment contradicts the library's PCM scale
`kernel.rs::noise` says "Reference PCM uses a signed 16-bit scale: -32768 maps to -1.0" and divides by
32768. `roest::wav::PCM_FULL_SCALE` is `i16::MAX` (32767), described as the scale the dump writer and the
reader share.

The noise is made up, so nothing breaks. But the comment states a "reference" that is false for this
codebase. Either drop the claim or point at the real constant. Changing the divisor would rename every
kernel case (their digests are frozen), so fix the comment, not the arithmetic.

### 1.6 Smaller oddities
- `transcribe.rs` with `--show-text` returns before the JSON, so it still runs every pass.
- `live.rs::run` (not `--json`) compares the replay's piece-joined text to one
  whole-recording `engine.transcribe(...).text()`. Those differ by construction: different context per
  window, and a different join rule (1.8). So "differs from" is the normal output and tells the reader
  nothing.
- `median` returns the upper median for even counts. That's fine, but it is undocumented in a field
  called `*_median_us`.
- `score.rs` and `live.rs` both special-case `roest::vad::Error::Io` so that its context is not doubled.
  That is a decision about how a VAD load failure reads, made twice in the caller. It belongs in
  `roest::vad::Error`'s Display, or in a `Silero::load` whose error already carries the path.
  `roest-whisper`'s loader carries the path in `Error::Io`.

### 1.7 The sentinel `"no text"` sits in a hex-digest field
`transcribe.rs` and `live.rs` each write

```rust
if text.is_empty() { "no text" } else { digest(..) }
```

into `"text"`. That is the same decision made in two places, and the field mixes two kinds of value. It
should be one `Verdict` type: `Verdict::Empty | Verdict::Digest(Digest)`, serialized in one place.

### 1.8 Three rules for turning segments into text
- `Transcript::text` concatenates the segments and trims the result.
- `filter::join_and_filter` trims each segment and joins with `" "`.
- `transcribe.rs::whisper_cpp` reimplements concatenate-and-trim on whisper.cpp segments, so that its
  digest matches rost's.

The cross-engine verdict holds only because the third copy matches the first. The raw benches use the
first rule and the product uses the second, so whitespace alone can split "raw" from "clean" text. One
owner, `roest_whisper::transcript::join(segments: impl Iterator<Item=&str>)`, should serve both the
engine and the whisper.cpp adapter. The filter should state where it differs, if it must.

---

## 2. Decisions made in more than one place

### 2.1 Beam-width validity
Five sites decide which beam widths are allowed:
- `roest_whisper::options::MAX_BEAM_WIDTH` and `TranscribeOptions::validate`.
- `settings::beam`, a clap parser re-checking `1..=MAX_BEAM_WIDTH`.
- `bench.toml` `bench_params.window.beam`: `min = 1, max = 8`. It is kept in step by the pairwise test
  `benchmark_defaults_follow_the_transcription_policy`, which is a finding per the brief.
- `roest-cli` config: `beam_size: NonZeroU8`, then `validate()`.
- `policy::options`: maps 1 to `Search::Greedy`, and anything else to `Search::Beam { width }`.

The last one exposes a representational duplicate: `Search::Beam { width: 1 }` is constructible and means
the same as `Greedy`, while `whisper_cpp` maps it to `BeamSearch { beam_size: 1 }`, which is not the same.

Owner: a `BeamWidth` newtype in `roest-whisper`. It would be 1..=MAX, constructed only through
`TryFrom<u8>` / `FromStr`, with `Search::from(BeamWidth)` as the only way to make a `Search`.
`Search::Beam` would hold a width of at least 2, or `Search` would become `{ width: BeamWidth }`.
Clap, serde and the policy then all use the one parser. Brokkr's `max = 8` could be checked by asking
the binary (`rost-bench limits`) instead of by a test that parses TOML.

### 2.2 How many mel frames a clip has
`samples / SAMPLES_PER_FRAME` is written out in four places:
- `roest_whisper::mel` (`audio_frames`)
- `engine/recovery.rs`
- the `policy.rs` test
- `settings::positions`

`AudioContext::positions` takes `frames`, so every caller has to repeat the conversion first.
Owner: `AudioContext::positions_for_samples(samples, full)`, or a typed `Samples`/`Frames` pair with
`From`. Then `settings::positions` disappears and the bench cannot count frames differently from the
engine.

### 2.3 Sample rate
- `roest_whisper::SAMPLE_RATE: usize`
- `roest::vad::SAMPLE_RATE: usize`
- `roest::wake::SAMPLE_RATE: usize`
- `roest::wav::SAMPLE_RATE: u32`

These are cross-asserted pairwise in `live/mod.rs`, `live.rs` (bench), and `roest-cli/src/lib.rs` (the
last with an `as usize`). `wake` is asserted nowhere I saw. This is the classic held-in-step copy. There
should be one owner (`roest-whisper` is already the bottom of the graph and `roest` depends on it) and
re-exports everywhere else. The WAV header's `u32` is a format detail and can convert at the header.

### 2.4 Margin, context and "the policy's options"
- `policy::options` hard-codes `fit(CONTEXT_MARGIN)`.
- `settings::options` then overwrites `audio_context`.
- `score::run_options` passes `policy::fit(args.margin)`.
- `settings::Window::context` wraps `policy::fit` again.
- `job.rs::preview_options` hard-codes `fit(CONTEXT_MARGIN)` for previews independently.

Fallback "off" is decided by mutating the ladder after the fact. `policy::options` should take a
`Policy { language, beam: BeamWidth, prompt, margin, fallback: Fallback }` struct with `Default` equal
to røst's tuning. Then the bench, score, the CLI config and the defaults test all build the same
struct. The test `benchmark_defaults_follow_the_transcription_policy` shrinks to "bench.toml defaults
deserialize to `Policy::default()`", or vanishes if brokkr asks the binary for its defaults.

### 2.5 The one-job-out live scheduler
`live.rs::replay`, `live.rs::clocked` and `live_test.rs::Text` each reimplement the same loop:
- push the audio that has arrived
- `job()` if nothing is in flight
- run it on a worker
- hand back the result
- watch for `done`

They already disagree on errors (1.4) and on cleaning (1.1). `roest::live` documents this protocol in
prose ("Hand each job back once: ..."). It should ship it as code: a `Driver`/`Worker` that owns the
engine, the prepared options, the preview options and the cleaner, and returns typed outcomes. Callers
then supply only a clock and an observer. The bench's two modes become two clocks over one driver,
and live-test becomes a third.

### 2.6 whisper.cpp restrictions
`transcribe.rs::run` (`ensure!` no prompt, `as-stored` weights, no `fit-then-full`) and
`transcribe.lua::validate` decide the same thing. They already disagree in form: Lua checks that the
prompt key is `"none"`, Rust checks that the prompt text is empty. A `data.prompts` entry with empty text
under another name passes Rust and fails Lua.

The Rust side should be the only owner. Lua validation exists to fail before building, so better to
have the binary expose `rost-bench validate ...`, or to move the restriction into the `Engine` type
(2.8).

### 2.7 The report contract
- `REPORT_SCHEMA` is in `main.rs` and `report.lua`, synced by a comment only.
- The work counters are in `main.rs::work` and Lua `work_fields`, synced by a pairwise test that
  string-parses Lua.
- The per-bench `FIELDS` lists in each Lua script (for example `transcribe.lua`) and the `json!` keys in
  each harness are not synced at all. A rename fails at bench time.

Owner: typed `#[derive(Serialize)]` report structs per bench, in one `report.rs`. Have the binary print
its own field manifest (`rost-bench schema`), and let Lua copy what the manifest names. That makes the
schema version, the field lists and the work allowlist a single source.

### 2.8 Audio-cache format
The same axis is spelled three ways:
- `transcribe`: as part of the engine name (`Engine::RostBf16`).
- `encode`: `--audio-cache f32|bf16`.
- `score`: `--audio-cache` with a default.

The record also cannot tell `rost` from `rost-bf16` except by the engine string. It should be one flag
everywhere, with `Engine::{WhisperCpp, Rost}`. "whisper.cpp takes no audio cache, prompt or encoder
weights" then becomes a typed `RostOnly { prompt, encoder_weights, audio_cache }` that only the `Rost`
variant carries. The constraints become unrepresentable instead of being checked by `ensure!`s.

### 2.9 ISA level names
`roest_whisper::kernels::Level` is mirrored by:
- `kernel.rs::IsaLevel` (clap)
- `main.rs::build` (frozen strings)
- `bench.toml` `choices = ["scalar","avx","avx2"]`
- `kernel.rs`'s own `match` back to `Level`

That is four hand-kept lists. A `Level::ALL` plus `name()` in `roest-whisper` (no clap needed) would let
the bench derive `ValueEnum` through one adapter, and keep the frozen display spelling in one table.

### 2.10 Kernel names
The `Kernel` clap value names must equal the keys of `bench.toml [data.kernels]`, and nothing checks
that. A kernel without a count, or a count with no kernel, fails only when run. A small test that walks
`Kernel::value_variants()` against the TOML keys would at least catch drift. Better: let `kernel.rs`
carry each case's count (it already freezes its shape there), and have brokkr read it from the binary.

### 2.11 Content identity of the speech files
- `bench.toml` pins each WAV with an xxhash.
- `fasit.json` pins the same files with an FNV-1a digest (`digest` field, checked in `score::load_clip`).

Two hashes of the same bytes are kept by hand for the same purpose. Pick one. The bench already depends
on `roest::fnv1a`, and brokkr's xxhash is fixed, so fasit.json could instead name a recording key from
`bench.toml`, or drop its digest and trust brokkr's.

---

## 3. Axes that should be types

- **Digest**: `digest()` returns `String`, and fasit's `digest: String` is compared by string equality.
  Uppercase hex or a stray space in the JSON gives a confusing mismatch. Use `Digest(u64)` with hex
  Display and a strict `Deserialize`.
- **Prompt**: `String`, where empty means none. That convention is shared by `TranscribeOptions`, the
  CLI's vocabulary join, the `whisper_cpp` guard, and Lua's `"none"` key. `Option<Prompt>` (non-blank by
  construction) makes "no prompt" explicit and lets `whisper_cpp` refuse `Some`.
- **Fallback**: `Switch::{On, Off}` plus "clear the Vec" in place of
  `Fallback::{Off, Ladder(Vec<Temperature>)}` in `roest-whisper`. whisper.cpp then has to say what it does
  with a ladder (1.3).
- **Time in `live.rs`**: `at`, `shown_to`, `length` and `done` are clock seconds. `busy` is machine
  seconds. All are `f64`, and `report()` converts between them with `* slowdown` by hand.
  `Replay.slowdown` is copied into every replay only so that it can be multiplied back.
  - Use `ClockTime` vs `MachineTime` newtypes, or keep `Duration`s and a `Clock { slowdown }` that
    converts.
  - Sample offsets become seconds via `RATE` at four sites. A `Samples -> ClockTime` conversion on the
    clock removes them.
  - There are also two `micros`: `crate::micros(Duration)`, and a local `micros(f64)` closure that rounds.
- **Counts in `Replay`**: `jobs`, `cancelled` and `pieces` are bare `usize`. `cancelled` is counted by the
  bench, while `Live` already emits `Event::JobCancelled`. The live module could keep these counters
  (`Live::stats()`), so the bench does not need to know which outcomes count as a cancellation.
- **Score `Reference = Vec<Vec<Vec<String>>>`**: a bare triple-nested vector, with its meaning in a
  comment. Use `Reference(Vec<Group>)`, `Group(Vec<Form>)`, `Form(Vec<Word>)`. `Counts::rank()` returning
  `(usize, usize)` is a lexicographic cost and could be `Ord` on a `Cost` type.
- **Language in fasit.json**: a `String` parsed later. Deserialize straight into `Language`
  (`Language: FromStr`, so a `serde_with`-style adapter or a `Deserialize` impl in the bench).
- **Clip file name**: `PathBuf`, checked at load time to have exactly one `Normal` component. Use a
  `FileName` newtype that deserializes only a bare file name.
- **Window vs ContextMode**: `transcribe::ContextMode::{Fit, Full, FitThenFull}` is a `Window` plus a
  bool, and `.window()` loses the bool. `FitThenFull` is also rost-only (see 2.8).
- **Thread counts**: `NonZeroU16` in transcribe, encode and kernel, `NonZeroUsize` in live. Pick one.
  For whisper.cpp, the report's `threads` is the requested count while for rost it is the actual count:
  same key, different meaning. It should be `threads_requested` / `threads_used`, or a typed source.
- **"Fixed context for every window"**: `settings::positions` is the bench's own decision to give every
  window one `Positions(n)`, for parity with whisper.cpp. `score` instead fits each window. The difference
  is only in comments. A named constructor, `AudioContext::fixed_for_clip(samples, full)` in the
  bench, would make the choice visible at the call site.

---

## 4. Structure

### 4.1 The crate's real seams
Today the files are split per subcommand, with `settings.rs` as a grab-bag and `main.rs` holding the
report helpers (`micros`, `work`, `build`, `REPORT_SCHEMA`). The real seams are:
1. **Engines under test**: a rost adapter and a whisper.cpp adapter behind one
   `trait Engine { load, transcribe -> Outcome }`. Today `transcribe.rs` holds both inline,
   with a shared `Outcome` struct whose `work: Option` and `threads` mean different things per engine.
2. **Report**: typed records, the schema version, the verdict and the digest (2.7, 1.7).
3. **Corpus**: fasit.json loading, digests, clip validation. This is currently inside `score.rs`.
4. **Scoring**: the alignment itself (`Reference`, `compare`, `align`). This is pure, deterministic code
   with good tests, mixed into a file that also loads models and prints.
5. **Live replay**: the clocks and the screen metrics (`observe`, `erased`, gaps and ages). The job loop
   should move to the library (2.5).
6. **Kernels**: fine as is, apart from the name and count duplication (2.10).

Suggested layout:
- `engine/{rost.rs, whisper_cpp.rs}`
- `report.rs`
- `corpus.rs`
- `score/{align.rs, run.rs}`
- `live/{clock.rs, screen.rs}`
- `kernel.rs`
- `cli.rs` for the clap adapters that today live in `settings.rs`

### 4.2 Scoring may belong beside the filter, not in the bench
`score` is the only place that measures whether røst types the right text. It already reaches into
`roest::live::{transcribe, transcribe_clean, filter::Cleaner}`, and it is the natural acceptance test for
filter changes like the 4ae6620 move. Yet it is reachable only through a crate that needs whisper.cpp,
OpenBLAS, cmake and libclang to build.

The alignment and corpus code use nothing from whisper.cpp. Moving them into a small `roest-eval` crate
(or a `roest::eval` module behind a feature) would let `brokkr check` run a fast scored regression on the
committed npsc clips with roest-whisper alone. Then the bench crate holds only what needs whisper.cpp:
the engine comparison.

### 4.3 The bench should drive the product's types, not rebuild them
The repeated theme is the bench constructing what the product constructs:
- options (2.4)
- the job loop (2.5)
- text joining (1.8)
- error mapping (1.4)

In each case it gets a slightly different answer. The rule worth adopting: the bench may choose
inputs, clocks and outputs, but every transformation of audio to text goes through a library entry point
that røst itself calls. Where røst has no such entry point (the job loop), that is the gap to fill in
the library, not in the bench.

### 4.4 Dependency direction
- `rost-bench` reaches `roest::live::policy` for engine defaults that are really transcription policy.
  `policy` sits in `live` yet is used by `stt.rs` for whole-clip dictation, by `job.rs` for previews, and
  by the bench. It is røst's Whisper policy, not a live concern. It belongs in a `roest::policy` (or
  `roest::stt`) module that `live` depends on, not under it.
- `roest::fnv1a` is public from the private `onnx` module only so that the bench and the CLI can print
  digests. A `roest::digest` (or a `Digest` type in `roest-whisper`, at the bottom of the graph) is the
  honest home.

### 4.5 Tests that mirror an accident
`main.rs` string-parses Lua, and `settings.rs` parses `bench.toml`. Both are pairwise-agreement tests
between copies (2.1, 2.7). They catch only the drift they exercise: the Lua `FIELDS` lists and the
kernel names are not covered. Once the binary is the source of the schema and the limits, those tests
become "the binary's manifest is well formed" and the copies disappear.
