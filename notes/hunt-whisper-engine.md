# Hygiene hunt: whisper-engine

Scope: `crates/rost-whisper` outside `src/kernels/`, `src/encoder*` and `src/decoder*`. The
neighbours were read where a question led: `src/stt.rs`, `rost-live` (job.rs) and the
`rost-bench` call sites. Nothing was edited. Findings are not ranked. Each one says how the fixed
version could be enforced.

Existing enforcement, read first: `brokkr.toml` has dependency rules only (rost-whisper may depend
on nothing). The workspace clippy set denies cast lints, `unwrap_in_result`, `float_cmp`,
`too_many_arguments` and similar. `lib.rs` denies `undocumented_unsafe_blocks`. Nothing checks
constants, units, output channels or host access. In this crate the gremlin check is the only
text rule.

---

## 1. One value, one owner

### 1.1 "A mel frame is 10 ms" is spelled as a bare `10` at six or more sites
`lib.rs` defines `SAMPLES_PER_FRAME = 160` and `SAMPLE_RATE`, but no frame duration. The
frame-to-time conversion is then hand-written at each of these sites:
- `engine.rs` `transcribe_windows`: `Duration::from_millis(10 * first as u64)`
- `engine/recovery.rs` `retry`: `Duration::from_millis(cut as u64 * 10)`, and `frame()`: `time.as_millis() / 10`
- `decoding/segments.rs` `cut`: `Duration::from_millis(10 * frames.min(whole) as u64)`
- engine tests, `transcript.rs` docs ("Real 10 ms frames"), `decoding.rs` `Window` doc

The copies agree today. But `frame()` rounds down and the forward conversions are exact, so a
round trip through `Segment` times works only because every time is a whole number of frames. A
sub-frame time from any future source (a prompt timestamp, or a VAD cut handed in) would drift by
one frame at each recovery round trip.
Fix: a `Frames(usize)` newtype with `to_duration()` and `from_duration()`, plus a
`FRAME: Duration` derived from `SAMPLES_PER_FRAME / SAMPLE_RATE`. Positions get the same
treatment, since `FRAMES_PER_POSITION` is multiplied in by hand in rules.rs, engine.rs and
options.rs. Enforcement: the type makes mixing frames, positions and samples unrepresentable. A
text rule banning `from_millis(` inside `crates/rost-whisper/src` outside the newtype would catch
regressions.

### 1.2 The 30 s window and its 1500 positions have four owners
- `loader/file.rs`: `WINDOW_SECONDS = 30`, and `check_contexts` derives 1500 and refuses any other value
- `mel.rs`: `BATCH_FRAMES = 3000`, documented as "30 s of audio", written as a literal rather than derived
- `options.rs` doc: "the encoder's 30 s window"
- `src/stt.rs`: `FULL_CONTEXT: usize = 1500`, from which `LONGEST_CLIP` is computed

The copies are in step only because the loader refuses every other model. The app could read
`engine.model().dims.audio_context` at load time. Instead it hard-codes 1500 and computes
`LONGEST_CLIP` as a `const` from it. If the loader ever accepts a model with a different context
(distil or truncated-context variants exist), stt computes the wrong `LONGEST_CLIP` and nothing
fails.
Fix: export one `FULL_WINDOW_POSITIONS` (or `WINDOW`) from `lib.rs`, derived from
`SAMPLE_RATE`, `SAMPLES_PER_FRAME` and `FRAMES_PER_POSITION`. The loader uses it, and so does
`BATCH_FRAMES`. `stt.rs` should take it from the loaded `Dims` and make `LONGEST_CLIP` a runtime
value. Enforcement: grep rule against `1500` and `3000` literals outside `lib.rs`, or a test in
stt asserting `FULL_CONTEXT == engine.model().dims.audio_context`.

### 1.3 "Letters per second nobody says" is one rule implemented twice, in two crates
- `engine/recovery.rs` `credible`: `letters * 100 <= frames * 20`, which is 20 letters/s, inline, unnamed
- `src/stt.rs`: `MAX_LETTERS_PER_SECOND = 20` in `is_impossibly_long`, which writes `16_000` instead of `SAMPLE_RATE`

Both count `char::is_alphanumeric`. The copies agree today, but nothing links them. The doc of
`TAIL` in `decoding/search.rs` even describes the app's copy ("røst decodes a whole clip again at
the full context when it has more letters than can be said"). That is a library citing its
consumer's behaviour as part of its own safety argument, and it goes stale the moment stt changes.
Fix: one `pub const MAX_LETTERS_PER_SECOND` (or a `Transcript::is_implausibly_fast()` helper) in
rost-whisper that both use, and the TAIL doc reworded to name the helper, not "røst". Enforcement:
none mechanical beyond the shared symbol. A grep rule for `\* 20` would be noise.

### 1.4 Three independent repetition detectors with unrelated parameters
- `decoding/search.rs`: token tail `TAIL = 32`, `LONGEST_PHRASE = 8`, plus the entropy threshold
- `engine/recovery.rs` `recovers`: word-span `SPAN = 8`, declared as a function-local `const`
- `src/stt.rs` `remove_repetition_loops`: word n-grams `NGRAM_SIZE = 3` to 10 (literal `.min(10)`), `MAX_REPETITIONS = 2`

Each was tuned on its own. Not all of them have to agree, but nothing records which are meant to be
the same (the two 8s look related and are not documented as such). Enforcement: cannot be enforced.
Put them in one module with a doc that says how they relate.

### 1.5 The draft-verification length 32 is spelled twice and collides with `TAIL`
`decoding.rs` `decode_one` has `.take(room.min(32))`, and the doc of `decode_window_with_draft`
says "up to 32 text tokens". `TAIL` is also 32, for an unrelated reason. Fix: a named
`DRAFT_TOKENS` const used by both code and doc (rustdoc can link the const). Enforcement: clippy
cannot catch the literal. A doc link to the const keeps the doc in step.

### 1.6 Fallback batch cap `8` is a bare literal in the engine
In `engine.rs` `Pass::stream`, `fallback_temperatures.len().min(8)` sizes `max_beams`. The
comment says "the default ladder fits in one batch", but the default ladder (5 entries) is defined
in `options.rs` and the 8 is in engine.rs. `batch.rs` `Session::next` then batches temperatures by
`model.max_beams()`. So the 8 silently decides how many sampling attempts share a pass. Fix: a
named const next to the default ladder, with a test that the default ladder fits. Enforcement: a
unit test.

### 1.7 The whisper.cpp thresholds live in `Thresholds`, the recovery thresholds do not
`Thresholds` holds avg_logprob -1.0, no_speech 0.6 and entropy 2.4. Recovery has its own,
inline: `GAP = 300` frames, `avg_logprob >= -0.5` in `credible`, `high > low * 16.0`,
`high * 100.0 >= loud`, a 1 s slack (`end + 100`), a 200 ms pause (`i - 10..i + 10`), "10 dB"
(`energy(cut) / 20.0 <= loud / 10.0`), `after.len() < before.len() + 3`, and "miss at most two"
in `retains`. The -0.5 is a log-probability threshold of the same kind as `Thresholds::avg_logprob`,
in a different file. See 2.1.

### 1.8 Session state re-derived per window: `Rules::new` scans the vocabulary every window
`Rules::new` walks all ~50k pieces and runs `is_non_speech` on each, once per `Session`: per
window, per recovery half, per batch member. The suppressed list depends only on vocab and
`suppress_non_speech`, so it has one correct value per engine. Recomputing it is a duplicate owner
in time. Fix: compute the suppress list and `blank` once in `Vocab` (or lazily per engine).
Enforcement: structural, since `Rules` would then take a precomputed set.

---

## 2. Values nobody can find, change, or trust

### 2.1 The tunables of this scope have no index
The knobs a person tuning transcription quality would want are spread over `options.rs`
(Thresholds and the default ladder), `decoding/search.rs` (TAIL, LONGEST_PHRASE),
`decoding/rules.rs` (`LATEST_FIRST_STEP = 50`), `decoding.rs` (`TOO_SHORT = 10`, draft 32),
`engine.rs` (cap 8), `engine/recovery.rs` (about ten literals, see 1.7), `mel.rs` (`TASK_FRAMES`,
`BATCH_FRAMES`) and `pool.rs` (`SPIN`, `SPIN_HARD`, region spin 4096). Nothing lists them. The
recovery heuristics in particular are quality-defining yet are neither options nor named consts.
Recovery can only be switched off indirectly (set `max_tokens` or disable timestamps), which
changes other behaviour too.
Fix: a `RecoveryOptions` (or `recovery: Option<Recovery>`) in `TranscribeOptions`, with the
literals as named fields and defaults. `reference/` should get one table of tunables that points
at each const. Enforcement: partial. A test can assert that `Recovery::default()` matches the
documented table. That every magic number is named cannot be enforced (clippy has no lint for
float literals).

### 2.2 No injection point for the ISA in `Engine`
`Engine::load` always calls `Isa::detect()`. `EngineOptions` has threads and formats but no ISA.
The second program runs on a CPU without AVX2, but on this host the engine-level tests
(`engine.rs` tests use `Isa::detect()`) never run the AVX or scalar paths end to end. Only
kernel-level and head tests iterate `Isa::all()`. A bug in the AVX path at engine level (window
loop, recovery, batch) cannot be seen here. Fix: `EngineOptions::isa: Option<Isa>`, refused if it
is above what was detected, and the engine tests parameterized over `Isa::all()`. Enforcement: a
test.

### 2.3 Pool spin timings are fixed constants
`SPIN = 2 ms`, `SPIN_HARD = 50 us` and the region's 4096-spin yield are tuned for "what the decoder
does on one thread between two steps" on this host. There is no injection point, and on a slower
CPU (the non-AVX2 one) 2 ms may be too short, while for a laptop on battery it is pure burn. Fix:
put them in `EngineOptions` (or a `PoolOptions`) with these defaults. Enforcement: none needed
beyond the type.

### 2.4 Production pins every `EngineOptions` field to its default
`src/stt.rs` calls `Engine::load(..., &EngineOptions::default())`. Threads, both weight formats
and the audio-cache format are configurable only from rost-bench. That is legitimate, but it means
`WeightFormat::F32` and `Format::Bf16` audio caches are bench-only paths in production code (see
10.2). For the user, `[stt]` has no `threads` key. On a shared desktop the engine always takes
every physical core.

### 2.5 Validation is spread across the call instead of done once
`Engine::validate` runs `options.validate()`, then `audio_context.positions(0, full)`, then builds
the whole prompt (tokenizing the user's prompt) to check its length, all on every call. `prompt()`
then runs again in `decode_one` for every window and in `decode_batch`. The prompt is re-tokenized
per window, and per call to the app's second "full context" decode. This is not wrong, but it means
"are these options valid for this model" has no value type to say so. Fix: a
`PreparedOptions` (validated options plus the prompt tokens and the Rules sets from 1.8), built by
`Engine::prepare(&TranscribeOptions) -> Result<Prepared>` and passed to `transcribe`. rost-live and
stt build it once at startup. That also moves the refusal to startup, where the operator sees it.
Enforcement: the type. Only a `Prepared` can be transcribed with.

### 2.6 `Search::Beam { width }` has no upper bound
`validate` refuses 0 but accepts any width. `Pass::stream` passes the width as `max_beams` to
`Decoder::new`, which sizes a cache of `max_beams * text_context * layers * state`. A width of a
few thousand allocates gigabytes, and the abort on allocation failure is a process abort on a
caller-controlled value (item 4). The app limits it through `NonZero<u8>`, but rost-live's second
program and any library caller do not. Fix: refuse widths above a named limit (whisper.cpp caps
at 8. The vocabulary size is an absolute bound) in `validate`. Enforcement: a unit test in
`impossible_options_are_refused`.

---

## 3. One channel, one implementation

### 3.1 The engine reports nothing at all, and its silent decisions are significant
The crate has no logging (by design: no dependencies). But it makes several decisions an operator
debugging "it dropped my words" needs to know about, and it reports only some of them:
- recovery tried, and accepted or declined, and why: `Work.recovery_halves` counts attempts but not acceptance, and which test rejected it (`credible`, `recovers` or `retains`) is lost
- a window dropped as silence (`Session::finish` with `silent() && unlikely()`): not counted anywhere
- which ladder temperature won: `Work.fallbacks` counts started attempts, not the winner
- the text cut by `max_tokens` or by the context limit, or stopped by `repeats_tail`: not reported
- `Spectrogram::section` falling back to a full recompute because `try_lock` failed: reused = 0, no signal

Fix: `Work` (or a per-window `WindowReport` vector in `Transcript`) gets `silent_windows`,
`recovery_accepted`, `stop_reason` per window and `winning_temperature`. The app then logs them
through `tracing`. This keeps the crate dependency-free while giving the project's channel
something to carry. Enforcement: a test per stop reason.

### 3.2 Error messages are assembled ad hoc and miss identifiers
- `rules::not_numbers()`: "it gives scores that are not numbers", with no window start, step or row. An operator with a NaN from a bad kernel on the AVX host cannot tell where.
- `Error::Options` strings are free text built at each site (`engine.rs` preview check, the range check in `section`, `options.rs`, `AudioContext::positions`, `SpecialTokens::language`, `prompt()`). The "invalid spectrogram range" message omits the range and the length.
- `prompt()` returns `Error::Model` for "a text context too short to start a text", which is reachable only through options (timestamps off adds a token), yet it is classified as a model fault.
- `Error::Io` displays as "cannot read" even when the failure was a seek.

Fix: a structured `Error::Options(OptionError)` enum, so callers (rost-live, stt) can match
instead of parsing strings. Add the window's first frame to scoring errors. Enforcement: the type.

---

## 4. Errors

### 4.1 The recovery error path loses the original
In `engine.rs`, `recovery::retry` propagates errors from the paired decode with `?`. A
non-cancellation failure in a speculative retry (for example the NaN error of 3.2) therefore fails
the whole transcription, although the original window already decoded fine. The retry is
speculative by design ("try once more"). Its failure should discard the retry and keep the
original, except for `Cancelled`, which should travel. Fix: match `Err(Cancelled)` and propagate
it, and keep the original on any other error (counted in `Work`). Enforcement: a test with a
scripted decode that fails.

### 4.2 Panics on caller-reachable conditions
- `transcribe_windows`: `assert!((1..=window.longest_advance()).contains(&decoded.advance))` is an internal invariant. It is acceptable as a panic per `error.rs`'s stated policy, but it is reached through a closure, and the test seam (`transcribe_windows` takes any closure) shows the contract is between modules. Fine as is.
- `Session::new`: `assert!((1..=model.max_beams()).contains(&width))`. `decode_window` is `pub`, so an external `TokenModel` with fewer beams than the options' width panics instead of getting `Error::Options`. That is a caller-controlled input on a public function.
- `Spectrogram::section` slices `self.samples[range.clone()]`, which panics. The engine checks the range first, but the function is `pub(crate)`, and the check lives at its one caller (two owners of one validation). Move the check into `section`.
- `recovery::frame`: `expect("within one window")` on a segment time. That holds today only because segments are clamped in `cut`.
- `decoding/batch.rs` `decode_batch`: `assert_eq!(models.len(), windows.len())`, then `models[0]` panics on an empty slice. It is `pub(crate)`, so this is internal.
- `Pool::run`: `assert!(count <= usize::MAX / 2)`. Internal.

Enforcement: clippy's `missing_panics_doc` on the `pub` surface would at least force the panics
of `decode_window` and `Mel::new` (`assert!(bins > 0 ...)`, a `pub` constructor) to be documented
or turned into `Result`.

### 4.3 `draw` returns token 0 when every weight is zero or NaN
In `decoding/search.rs`, `draw` starts with `token = 0`, and if no weight is `> 0.0` it returns 0
(`"!"` in GPT-2 vocabularies) silently. `restrict` checks that `total` is finite first, so in
practice at least one weight is positive. But the softmax over `(score - highest) / temperature`
with a denormal temperature (validate allows any finite `> 0`, for example `1e-45`) can produce
NaN for `-inf - x`, which is fine, and the highest entry is 0/t, which is 0 and fine. It is safe
today, but only by reasoning across three functions. Fix: return `Result` and fail on an empty
draw, or `debug_assert`. Enforcement: a test with all `-inf` but one.

### 4.4 Model errors get the path prefixed twice for I/O, once for Model
`loader::read` prefixes the path to `Error::Model` only. `Error::Io` already carries it. That is
consistent, but `Engine::load` also returns `Error::Threads` with no hint of how many threads were
asked for. Add the count.

---

## 5. Policy invented per call site

### 5.1 Workspace reuse and its cleanup on the error path
`Engine::prepared` pops a workspace, runs, and pushes it back, also after an error (only a panic
drops it). Whether a workspace is reusable after `Cancelled` mid-step depends on
`Decoder::new`/`BeamCache::prepare` fully resetting it. The comment covers panics, not errors.
The invariant "storage is reset on take, never trusted on return" lives in decoder.rs and beams.rs,
not here. Fix: a doc line on `Workspace` stating that every user resets on take, plus a test that
cancels mid-window and checks the next transcription is identical (the existing
`the_caller_can_stop_it_at_any_point` test does not compare the results of the next run).

### 5.2 `Pass::pair` re-derives the window rule
`Pass::pair` builds `Window { encoded: FRAMES_PER_POSITION * positions, remaining }` with its own
closure. `transcribe_windows` builds the same thing. The engine tests do it a third and fourth time
(`2 * FIT.positions(...)`, `window.encoded / 2`). Fix: `Window::for_remaining(context, remaining,
full) -> Result<Window>`. Enforcement: structural, by making the `Window` fields private.

### 5.3 Poisoned-mutex policy restated per site
`pool.rs` has a `lock()` helper with a documented rationale. `engine.rs` repeats
`lock().unwrap_or_else(PoisonError::into_inner)` inline with a different rationale. `mel.rs` uses
`try_lock` and treats poison as "busy", so a panic once while holding the spectrogram cache
disables reuse for the life of that `Spectrogram`, silently (see 3.1). Fix: one crate-level
`lock()` helper, and decide what poison means for the mel cache (clear it). Enforcement: a
`disallowed_methods` clippy entry for `Mutex::lock` outside the helper.

---

## 6. Ambient dependencies

### 6.1 `physical_cores()` reads procfs and sysfs from production logic
`pool.rs` reads `/proc/self/status` and `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`
whenever `EngineOptions::threads` is `None`. It is reached at `Engine::load`, once, which is the
right time. But it is untestable (the test only checks `<=` available_parallelism) and
non-injectable. See 11.1 for the host consequences. Fix: make `physical_cores` take a
`&dyn Fn(&str) -> Option<String>` file reader (or a parsed `Topology`), so tests can feed SMT,
non-SMT, offline-CPU and container layouts. Enforcement: a test.

### 6.2 Clock in the pool
`Instant::now()` in `Shared::worker` and `close` is a legitimate spin budget, not logic. No action,
listed for completeness.

### 6.3 Randomness is deterministic and seeded by ladder index
`Random::for_attempt(index, context)` is a good design: no ambient randomness. One caveat: the
seed for attempt 0 is `INCREMENT * 0 = 0`, so for every model, clip and window the first fallback
draws the same sequence. That is by design ("same every time"), but it means a window that fails
at 0.2 always fails the same way on a re-run. Worth stating in the `fallback_temperatures` doc.

---

## 7. Shared state and locking

### 7.1 A pool region holds `turn` across the caller's cancellation callback and all its serial work
`Pool::region` dispatches through `dispatch`, which takes `turn` for the whole body. The body (the
decoder step, via `kernels/mod.rs`) runs serial caller code between phases, including
`cancel.check()`, which calls a caller-supplied closure (`Cancel::when`). rost-live's closure
(`job.rs`: `self.cancelled() || cancel.check().is_err()`) chains to another caller's closure.
Meanwhile:
- every worker spins in `changed()` without ever sleeping (yield every 4096 spins), so N-1 cores burn at 100% for as long as the closure takes
- any other transcription on the same `Engine` (rost-live runs a preview and a final transcription on one engine, and the engine docs promise "one never affects another's text, only its speed") blocks on `turn` for the whole step, not one loop

This is a lock held across a callback the engine does not control. Its safety (that the callback is
cheap and never re-enters the engine) is not structural. The `IN_TASK` and `OWNER` checks make a
re-entrant `transcribe` from inside the callback run inline rather than deadlock, but that inline
run then executes a whole transcription single-threaded inside another's step.
Fix: check cancellation outside the region (between steps), or document `Cancel` as "must be
cheap, must not block, must not call the engine" and enforce re-entrancy with a thread-local
refusal (`Error::Options("re-entered")`). Give region workers a bounded spin, then park.
Enforcement: a test with a slow cancel closure that measures worker CPU (hard). A re-entrancy test
is easy.

### 7.2 `Pool` `Job` and `Region` `Job` are two writers of one protocol
`Shared::job` and `Region::job` are both `UnsafeCell<Job>`, published under different protocols
(word CAS versus sense flip), with the same transmute-to-`'static` trick repeated in `dispatch` and
`Region::phase`. Each SAFETY comment is local. The invariant that a region's `dispatch` keeps
`Shared::job` pointing at `region.worker` while `Region::job` changes per phase is not written down
in one place. It is correct as far as I traced, but it is two writers who have never been
introduced. Fix: one `Published<Task>` abstraction with the lifetime erasure in one function and
one SAFETY argument. Enforcement: Miri or loom on the pool tests (not present). Wiring
`cargo miri test -p rost-whisper pool` into brokkr would be the mechanical check.

### 7.3 `Region::new(threads - 1)` and `workers.len()` must agree
`Region::range` computes `threads = self.done.len() + 1`, and `region()` dispatches
`self.workers.len()` tasks. If spawning fails partway through `Pool::new`, the pool is dropped, so
the two cannot disagree in a live pool. That holds by the order of construction, not by type. Fine,
but fragile under refactor: build `Region` from the spawned count.

### 7.4 The spectrogram cache's correctness rests on append-only samples
`Spectrogram::section` reuses `prefix.data` as long as `start` and `filters` match. That is valid
only because `samples` is append-only (no `truncate` or `clear`). This is stated in a comment, and
it is structural today because the `samples` field is private and only `append` mutates it. Good.
But `filters` equality compares the full weight vector (about 16k floats) on every call, and the
key does not include `Compute`/ISA. That is fine, since mel is scalar f64.

---

## 8. Unbounded growth

### 8.1 `Spectrogram` grows without bound and keeps two copies
`samples`, `Prefix::data` (bins times frames) and `Prefix::peaks` grow with every `append`, and
nothing caps them. rost-live creates a new `Spectrogram` per utterance (`job.rs` `through`), which
bounds it in practice, but the bound is the caller's VAD. A VAD that never closes a segment (steady
noise, a stuck mic) grows memory at about 64 KB/s of samples plus about 32 KB/s of mel, and each
`section` call copies all of `prefix.data` into a fresh `Vec`, which is O(n) per preview and so
O(n^2) overall. Fix: a documented maximum length (refuse `section` past N windows) or let the
caller drop a prefix. Enforcement: a test with a cap.

### 8.2 `Engine::spare` holds the peak concurrency's workspaces forever
Each `Workspace` is hundreds of MB (per the comment). After one burst of k concurrent
transcriptions, k workspaces stay for the life of the engine. Bounded by the peak, but never
released, and nothing exposes a way to trim. Fix: cap the spare list (for example at the thread
count) or add `Engine::release_buffers()`.

### 8.3 `Attempt::arena` grows by every candidate kept per step
Bounded by `width * text_context`, so fine. Listed because the bound is implicit.

---

## 9. Secrets or personal data in diagnostics

### 9.1 The prompt (user vocabulary) appears in no error. Transcribed text appears in no error
The crate emits nothing. Error messages include token counts, never prompt text: good. In the
neighbour `src/stt.rs`, `debug!("Transcribed: {text:?}")` and `debug!("Filtered hallucination:
...")` log dictated text at debug level. That is the user's speech and may be sensitive (passwords
dictated into a focused field). Worth an explicit policy line, outside this scope.

---

## 10. No longer load-bearing

### 10.1 `TokenModel::vocab_size` is never called through the trait
The only callers are `self.vocab_size()` inside `decoder.rs`, and the scripted test model
implements it for nothing. The search never asks. Remove it from the trait (keep an inherent
method on `Decoder`). Enforcement: none in clippy for unused trait methods. Removing it is the fix.

### 10.2 `EngineOptions` fields with one production value
`encoder_weights`, `decoder_weights`, `audio_cache` and `threads` are `Default` in every non-bench
caller (stt.rs, rost-live via its caller). They are load-bearing for benchmarking. Keep them, but
say so in the `EngineOptions` doc so nobody mistakes them for user configuration. The doc on
`encoder_weights` ("Choosing f32 on AVX needs timings and a text comparison on that CPU") is a
standing note-style instruction inside API docs.

### 10.3 `decode_window_with_draft` is `pub` and has no external caller
The engine uses `decode_one` directly. Grep finds no caller of `decode_window_with_draft` outside
the crate. `decode_window` is used by engine tests. Both public wrappers exist "so that benchmarks
can run one stage at a time", but the bench does not call these. Candidates for `pub(crate)`.

### 10.4 `#[cfg(test)] fn repeats` exists only to test `repeats_tail`
It is harmless, but it is a second implementation of the length check (`tokens.len() <= TAIL`)
that production performs differently (`count > TAIL` in `ends`). Test `repeats_tail` directly.

### 10.5 `Mel::new` is `pub` with an `assert!`
It is public only for benchmarks and comparisons. If nothing outside constructs a `Mel`, make it
`pub(crate)`. The `mel::Spectrogram` path is used by rost-live, so it stays.

---

## 11. Where it assumes it runs

### 11.1 Core counting assumes Linux procfs/sysfs, and its fallback degrades silently
`linux_cores()` returns `None` on anything without `/proc/self/status` (non-Linux, some sandboxes,
gVisor), or when any one sibling file is unreadable (offline CPU, restricted sysfs in containers).
On `None`, `physical_cores()` falls back to `available_parallelism()`, which counts logical CPUs.
On an SMT host that doubles the thread count. The pool's spin design (workers spinning for 2 ms,
region workers spinning without bound) then puts two spinners per core, which the doc on
`EngineOptions::threads` says "adds nothing". It is a silent slowdown, not a refusal, and nothing
is reported (the app cannot even learn the chosen count, except through `engine.compute()`).
Other host assumptions on this path:
- `Cpus_allowed_list` is the affinity at load time. A later `taskset` or cgroup change is not seen.
- the cgroup CPU quota is honoured only through `available_parallelism`'s min. The comment says so. Fine.
- the function name says "linux" but it is compiled on every target. On non-Linux it reads a nonexistent file each load. Harmless.

Fix: return the source of the count (`Topology { cores, source: Sysfs | Logical }`), let the app
log it once at startup, and inject the reader (6.1). Enforcement: tests with fixture text.

### 11.2 Thread names `whisper-{i}` are global per process
Two `Engine`s (preview and final, or two models) make two pools with identically named threads.
That is cosmetic, but it makes `top -H` and profilers ambiguous. Prefix with a pool id.

### 11.3 ISA detection is x86-only in spirit
`Isa::detect` uses `is_x86_feature_detected!`, presumably behind `cfg` with a scalar fallback
elsewhere (in the kernels, out of scope). The engine assumes nothing more. The lack of an override
is 2.2.

### 11.4 Writes
The crate writes no files. It reads the model path given to it and procfs/sysfs. No writes outside
owned locations were found in scope.

### 11.5 Locale and timezone
`Language::from_code` is an exact ASCII match (no case folding: "NO" is refused). `vocab::split`
uses Unicode `char` classes, which are locale-independent. Nothing reads locale or timezone. Good.

---

## Other things noticed

- `Transcript::work.computed_frames -= reused` in `Engine::section` relies on `reused <= stored_frames`, which holds by construction in `Spectrogram::section`. A `debug_assert` or `checked_sub` would make the dependence explicit.
- `Engine::transcribe` docs say "ten or fewer [frames] are too short" while `TOO_SHORT` is the owner. Link the const in the doc rather than restating 10.
- `recovery::pause` recomputes `energy(i)` as a 20-element sum for each of about frames/3 candidates. That is trivial, and listed only because `levels` sorts a full copy twice per call (once in `pause` via `loud` and again in each `active`, three to four sorts of the whole window per retry).
- `options.rs` doc on `fallback_temperatures` has a line far longer than the others ("Empty disables temperature fallback. By itself it leaves the engine's check for missed speech enabled on timed text with no token limit. Each ladder index seeds..."). It is hard to read, and it describes recovery coupling that belongs on the recovery option (2.1).
- `TAIL`'s doc in `decoding/search.rs` cites røst application behaviour in a crate that "knows nothing about any program's configuration" (lib.rs). That contradicts the crate's own stated boundary (see 1.3).
- `src/stt.rs` hallucination filter drops any bracketed or parenthesized segment under 30 bytes. The engine's `suppress_non_speech = true` (set by stt) already suppresses the bracket and parenthesis tokens at the start of a word, so the two layers overlap without saying which one is meant to catch what.
