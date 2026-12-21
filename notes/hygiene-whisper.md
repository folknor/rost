# Hygiene: rost-whisper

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

Filed from the hygiene hunt. This file covers `crates/rost-whisper`: the engine, decoding, the pool and the kernels. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## WSP-001 - rost-whisper's quality and pool tunables have no index, and recovery's are inline

- `Thresholds` in `options.rs` holds avg_logprob -1.0, no_speech 0.6 and entropy
  2.4, along with the default ladder.
- `decoding/search.rs`: `TAIL = 32`, `LONGEST_PHRASE = 8`. `decoding/rules.rs`:
  `LATEST_FIRST_STEP = 50`. `decoding.rs`: `TOO_SHORT = 10`. `Engine::transcribe`'s
  doc restates "ten or fewer", where it should link the const.
- Draft verification: `.take(room.min(32))` in `decode_one`, and the doc of
  `decode_window_with_draft` says "up to 32". That is an unrelated 32, next to
  `TAIL`.
- The fallback batch cap: `fallback_temperatures.len().min(8)` in
  `Pass::stream`. Its comment says the default ladder fits in one batch, but the
  ladder (5 entries) lives in `options.rs` and the 8 in `engine.rs`. The 8
  silently decides how many sampling attempts share a pass.
- Recovery (`engine/recovery.rs`) is quality-defining, but neither options nor
  named consts. It has `GAP = 300` frames, `avg_logprob >= -0.5` in `credible`
  (a log-probability threshold of the same kind as `Thresholds::avg_logprob`, in
  another file), `high > low * 16.0`, `high * 100.0 >= loud`, 1 s of slack
  (`end + 100`), a 200 ms pause (`i - 10..i + 10`), "10 dB"
  (`energy(cut) / 20.0 <= loud / 10.0`), `after.len() < before.len() + 3`, "miss
  at most two" in `retains`, and the function-local `const SPAN = 8`.
  Recovery can only be switched off indirectly (set `max_tokens`, or turn off
  timestamps), which changes other behaviour too.
- `mel.rs`: `TASK_FRAMES`, `BATCH_FRAMES`. `pool.rs`: `SPIN = 2 ms`,
  `SPIN_HARD = 50 us`, the region's yield after 4096 spins. These were tuned for
  what the decoder does between two steps on this host. On the slower non-AVX2
  CPU 2 ms may be too short, and on a laptop on battery it is pure burn.
- The `fallback_temperatures` doc in `options.rs` has one line far longer than
  the others, and it describes how recovery is coupled, which belongs on a
  recovery option.

Suggested: a `RecoveryOptions` (or `recovery: Option<Recovery>`) in
`TranscribeOptions` with the literals as named fields; `DRAFT_TOKENS` and the
batch cap named next to the ladder; the pool spins in `EngineOptions` or a
`PoolOptions`; and one `reference/` table of tunables that points at each const.
Enforcement: a test that `Recovery::default()` matches the table, and a test
that the default ladder fits the batch cap. That every magic number is named
cannot be enforced, since clippy has no lint for float literals.
(whisper-engine 1.5, 1.6, 1.7, 2.1, 2.3, other)

## WSP-002 - "Letters per second nobody says" and repetition are implemented independently

- 20 letters a second: `engine/recovery.rs` `credible` has
  `letters * 100 <= frames * 20` inline and unnamed. `src/stt.rs` has
  `MAX_LETTERS_PER_SECOND = 20` in `is_impossibly_long`. Both count
  `char::is_alphanumeric`. The `TAIL` doc in `decoding/search.rs` describes the
  app's copy ("røst decodes a whole clip again at the full context when it has
  more letters than can be said"). So the library cites its consumer's behaviour
  as part of its own safety argument, which contradicts `lib.rs`'s statement
  that the crate "knows nothing about any program's configuration", and it goes
  stale when stt changes.
- Three repetition detectors with unrelated parameters: token tail `TAIL = 32`
  with `LONGEST_PHRASE = 8` in search, the word span `SPAN = 8` in recovery, and
  word n-grams of 3 to 10 with `MAX_REPETITIONS = 2` in stt. The two 8s look
  related, and nothing says whether they are.
- `src/stt.rs` drops bracketed or parenthesised segments under 30 bytes, while
  `suppress_non_speech = true` (set by stt) already suppresses the bracket and
  parenthesis tokens at the start of a word. The two layers overlap, and nothing
  says which is meant to catch what.

Suggested: one `pub const MAX_LETTERS_PER_SECOND` or a
`Transcript::is_implausibly_fast()` helper in `rost-whisper` that both use, with
the `TAIL` doc naming the helper; the repetition parameters in one module with a
doc that says how they relate. Enforcement: the shared symbol. The relation of
the repetition parameters cannot be enforced. (whisper-engine 1.3, 1.4, other)

## WSP-003 - Engine decisions that explain lost words are not reported to the operator

`rost-whisper` and `rost-live` have no logging, by design, and `brokkr.toml`
keeps `rost-whisper` free of dependencies. But they make decisions that someone
debugging "it dropped my words" needs to see, and return only some of them:
- `rost-whisper`: `Work.recovery_halves` counts recovery attempts, but not
  whether one was accepted or which test (`credible`, `recovers`, `retains`)
  rejected it. A window dropped as silence (`Session::finish` with
  `silent() && unlikely()`) is counted nowhere. `Work.fallbacks` counts the
  attempts started, not the temperature that won. A text cut by `max_tokens` or
  the context limit, or stopped by `repeats_tail`, is not reported. When
  `Spectrogram::section` falls back to a full recompute because `try_lock`
  failed, it reports `reused = 0` with no other signal.
- The chosen ISA and thread count are never logged. The app has no call to
  `isa()` under `src/`. A silent fall to `Scalar` on the second program's
  AVX-only CPU (XSAVE disabled in the OS, a VM masking AVX) would cost many
  times the run time with nothing saying why. `physical_cores()` does not say
  whether it counted from sysfs or fell back to logical CPUs (WSP-009).
- `rost-live`: `frame_done` swallows detector errors
  (`d.push(frame).ok()`) into "not quiet". That is the safe direction for the
  final text, and the crate doc makes it policy, but a detector that fails on
  every frame turns into "no frame is ever quiet": nothing is shown (previews
  need `is_speech`), every cut is forced, no piece is dropped, and there is no
  signal. `Live::cut` throws away `Cut::in_pause`, which `Dictation` exposes as
  `Piece::forced`, so the second program cannot tell whether a word may have
  been split. Dropped quiet pieces and jobs cancelled by a cut or a candidate
  change are not reported. `pieces()` yields bare ranges.
- `rost-vad`: `Silero::load` reports which known fingerprint or version it found
  only on refusal. On success the app logs "Loading" and "loaded", without the
  version, which is the most useful fact when a user swaps model files.

Suggested: without a logging dependency, return the facts. `Work` or a
per-window `WindowReport` in `Transcript` gets `silent_windows`,
`recovery_accepted`, `stop_reason` and `winning_temperature`. `Compute` gets a
one-line `Display` of ISA and threads, and every consumer logs it once at load.
`Snapshot` or a `pieces()` item type carries `forced`, `dropped_quiet` and a
detector-failure count or first error. `Silero::version()` exists. The app logs
all of these through tracing. Enforcement: a test per stop reason, the API
shape, and a text rule flagging `.ok()` that discards a `Result` in production
code (the workspace denies `ok_expect` and `let_underscore_must_use`, but
nothing flags `.ok()`). That the load line exists cannot be enforced
mechanically. (whisper-engine 3.1, 11.1; whisper-kernels 3.1; live 3.1, 4.1,
lateral; vad-onnx 3.2)

## WSP-004 - Library crates abort on input that callers or model files control

- `rost-vad`: `speech_ranges` does
  `assert_eq!(probabilities.len(), samples.div_ceil(FRAME_SAMPLES))`, although
  it is public and already returns `Result`. `cut_point` does
  `assert!(earliest < probabilities.len())`, and rost-live calls it with
  computed windows (`ROLL / FRAME_SAMPLES` against a slice of
  `LIMIT / FRAME_SAMPLES`), so correctness rests on rost-live's constant
  arithmetic. The subtractions in `speech_ranges` rely on stretches being
  ordered and disjoint, which holds by construction but is not checked.
- `rost-live`: `push` asserts `samples.is_empty() || !self.ended` ("audio after
  the end"). In the second program, an audio callback that arrives after the
  user stops would bring the process down, while `end()` tolerates being called
  twice. The `expect("a whole frame")` in `frame_done` is an internal invariant
  and fine. `Preview::missing` indexes
  `boundary.probabilities[(start - open)/F..(through - open)/F]`, relying on
  `through <= arrived`.
- `rost-whisper`: `Spectrogram::section` slices `self.samples[range.clone()]`
  and its only caller checks the range first, so one validation has two owners.
  `recovery::frame` uses `expect("within one window")`, which holds only because
  `cut` clamps segments. `Mel::new` is a `pub` constructor that asserts.
  `draw` in `decoding/search.rs` starts at `token = 0` and returns it (`"!"` in
  GPT-2 vocabularies) when no weight is above zero. That is safe today only by
  reasoning across three functions.
- The kernels assert on model-file content instead of the loader refusing it:
  `encode` asserts `conv1.weight.cols() == CONV_KERNEL * bins`. `Gemm::audio`
  indexes `caches[0]` (zero decoder layers panics) and asserts
  `weight.rows() == caches.len() * 2 * state`. `Inputs::audio` splits by
  `stack.weight.rows() / (2 * state)`, which floors silently. `KeyValues::with_format`
  asserts `state.is_multiple_of(heads)`. Only `Matrix::from_q5_0` refuses (q5_0
  columns a multiple of 32). The loader is the neighbour scope and should
  confirm which of these it covers.
- `Decoder::check_prompt` and `check_tokens` assert. Whether a caller's initial
  prompt plus previous text can push past `context_limit` was not verified from
  the kernels scope.

Suggested: refusals (`Error::Options`) or clamping on public entry points, the
range check moved into `section`, `draw` returning `Result` or a `debug_assert`,
and one `ModelShape::validate` in the loader that states every invariant the
kernels assert and returns `Error::Model`, with the kernel asserts kept as
backstops. Enforcement: clippy's `missing_panics_doc` on the library crates'
public surface; a text rule against `assert!`/`panic` outside `#[cfg(test)]` in
rost-vad, rost-onnx and rost-live, with an allowlist for internal invariants; a
loader test per invariant with a crafted header; a decoding test that the
longest allowed prompt fits; a `draw` test with all `-inf` but one.
(vad-onnx 4.4; live 4.2, 4.3, lateral; whisper-engine 4.2, 4.3; whisper-kernels
3.2, 4.2, 4.3)

## WSP-005 - The AVX kernel tested on the dev host is not the AVX kernel that ships, and other arches do not build

`lib.rs` says "Each machine builds its own binary and may use `target-cpu=native`".
On the 5900X, a native build enables AVX2 and FMA globally, and then:
- `#[target_feature(enable = "avx,ssse3,sse4.1")]` adds features to a baseline
  that already has AVX2 and FMA. LLVM may then emit AVX2 and FMA inside the
  "Avx" kernel, fusing `mul` and `add` (which changes rounding) and widening the
  128-bit integer halves.
- `Avx::add_16` picks wrapping adds under `cfg!(target_feature = "avx2")` and
  saturating adds otherwise. So the run-time `Isa::detect` and the compile-time
  `cfg!` read the host in two different ways, and the AVX2 branch is dead on the
  host that ships the AVX kernel.

So `Isa::all()` tests and `rost-bench kernel --isa avx` on the dev host prove
neither that the kernel runs on Sandy Bridge (no illegal instruction) nor that
its bits match what the AVX-only host computes. The kernels doc's strongest
invariant, that results do not depend on the thread count, is tested, but not
across `target-cpu` builds. `.cargo/config.toml` sets no `rustflags`, so whether
any of this applies depends on each developer's environment, which is itself an
ambient assumption.

Separately, `isa.rs` has a non-x86 fallback to `Scalar`, but `vector.rs`'s
`entry!` names `Avx` and `Avx2` unconditionally while `simd.rs` exports them only
on x86_64. So the crate does not compile on aarch64, and the non-x86 `supported`
is dead code that suggests portability the crate does not have.

Suggested: a `brokkr check` sweep or CI job that builds the tests with
`-C target-cpu=sandybridge` (or `x86-64-v2` plus avx) and runs them under Intel
SDE or `qemu-x86_64 -cpu SandyBridge`; remove the `cfg!(target_feature = "avx2")`
branch or test both arms; either cfg-gate `vector` and every vector dispatch on
x86_64, or delete the non-x86 branch and add a `compile_error!`. Enforcement: an
emulated run wired into the build. A cheaper partial check is to run `objdump`
on the avx monomorphisations of a Sandy Bridge build and grep for `vpbroadcast`,
`vfmadd` and 256-bit integer ops. Add a
`cargo check --target aarch64-unknown-linux-gnu` step. (whisper-kernels 6.2,
10.4, 11.1, 11.4, 11.5)

## WSP-006 - Frames, positions and samples are converted by hand with bare 10s

`lib.rs` defines `SAMPLES_PER_FRAME = 160` and `SAMPLE_RATE` but no frame
duration. Frames become times by hand in `engine.rs` `transcribe_windows`
(`Duration::from_millis(10 * first as u64)`), in `engine/recovery.rs` (`retry`
writes `cut as u64 * 10`, and `frame()` writes `time.as_millis() / 10`), in
`decoding/segments.rs` `cut`, in the engine tests, and in prose (`transcript.rs`
"Real 10 ms frames", the `decoding.rs` `Window` doc). `frame()` rounds down
while the forward conversions are exact, so a round trip through `Segment` times
works only because every time is a whole number of frames. A sub-frame time from
a future source, such as a prompt timestamp or a VAD cut handed in, would drift
by one frame on each recovery round trip. `FRAMES_PER_POSITION` is multiplied in
by hand in `rules.rs`, `engine.rs` and `options.rs`. `Pass::pair` builds
`Window { encoded: FRAMES_PER_POSITION * positions, remaining }` with its own
closure, `transcribe_windows` builds the same thing, and the engine tests build
it a third and fourth time (`2 * FIT.positions(...)`, `window.encoded / 2`).
Suggested: `Frames(usize)` and `Positions` newtypes with `to_duration()` and
`from_duration()`, a `FRAME: Duration` derived from the constants, and a
`Window::for_remaining(context, remaining, full) -> Result<Window>` with private
fields. Enforcement: the types, plus a text rule banning `from_millis(` in
`crates/rost-whisper/src` outside the newtype. (whisper-engine 1.1, 5.2)

## WSP-007 - What depends only on the engine and the options is recomputed for every window and call

`Rules::new` walks all of the roughly 50k vocabulary pieces and runs
`is_non_speech` on each, once per `Session`, which means per window, per
recovery half and per batch member. The suppressed list depends only on the
vocabulary and `suppress_non_speech`. `Engine::validate` runs
`options.validate()`, `audio_context.positions(0, full)` and builds the whole
prompt (tokenizing the user's prompt) to check its length, on every call.
`prompt()` then runs again in `decode_one` for every window and in
`decode_batch`, and again for the app's second, full-context decode. Nothing has
the type "options valid for this model". Suggested: compute the suppressed set
and `blank` once in `Vocab`, and add an `Engine::prepare(&TranscribeOptions) -> Result<Prepared>`
holding the validated options, prompt tokens and rule sets, which is the only
thing `transcribe` accepts. rost-live and stt would build it once at startup,
which also moves the refusal to startup, where the operator sees it.
Enforcement: the type. (whisper-engine 1.8, 2.5)

## WSP-008 - The ISA cannot be chosen, has many owners per process, and is layered by coincidence

- `Engine::load` always calls `Isa::detect()`. `EngineOptions` has threads and
  formats but no ISA. `rost-bench` can pick a level through `Isa::new`, but the
  program cannot, so comparing AVX with AVX2 on the dev host, or forcing scalar
  to rule out a kernel bug, takes a code change. The engine-level tests use
  `Isa::detect()`, so on this host they never run the AVX or scalar paths end to
  end. Only the kernel and head tests iterate `Isa::all()`, so a bug in the AVX
  path at engine level (the window loop, recovery, batching) cannot be seen
  here.
- `if isa.level() == Level::Scalar { scalar::... } else { vector::... }` is
  decided again at about fifteen sites: in `mod.rs` (`product`, `attend`,
  `layer_norm`, `gelu`, `softmax`, `log_sum_exp`), `gemm.rs` (`write`, `audio`),
  `window.rs::attend`, `matrix.rs` (twice), `key_values.rs` (lanes,
  `Branches::check`) and `decoder.rs` (`fused`).
- Several sites cannot be scalar only because of which `Weights` variant
  exists: `vector::entry`'s `Avx::new(isa).expect("vector instructions")`,
  `gemm.rs`'s `unreachable!()` on `Input::Floats` for scalar,
  `products::prepared`'s `unreachable!("weights for the scalar kernels")`, and
  `window.rs::normalize` calling `vector::layer_norm` unconditionally in the
  blocks branch (right only because `takes_blocks` implies non-scalar weights).
- `Compute`, every `Matrix` and `KeyValues`, `BeamCache`, `Selection`
  (`pub isa`), `Head` and `Batch` each carry an ISA, compared at run time with
  `assert_eq!(weight.isa(), self.isa, "weights packed for another CPU")` and
  similar asserts in `gemm.rs::new`, `products::logits` and `window.rs::attend`.
  `decoder.rs::forward` turns off the fused logits path when
  `requests.iter().all(|r| r.isa == compute.isa())` fails, so a second owner of
  the ISA is a supported, silent switch of code path. `KeyValues::step_table`
  mints `Isa::new(Level::Scalar).expect("scalar")` inside a vector run for the
  scalar layout, which is a layout choice dressed as an ISA. In production every
  copy comes from the one `Isa::detect()`, so they cannot have diverged there.

Suggested: `EngineOptions::isa: Option<Level>`, validated through `Isa::new` at
load and refused above what was detected, with the engine tests parameterised
over `Isa::all()`; `enum Isa { Scalar, Vector(VectorIsa) }` with `vector::*`
accepting only `VectorIsa`, or a `Kernels` choice made once on `Compute` with
`Matrix` and `KeyValues` parameterised by it; `Matrix`, `KeyValues` and
`BeamCache` built only through `Compute`; the reduction ISA of a `Selection`
named as its own concept; layout separated from instruction set. Enforcement:
the types (the `expect` becomes unrepresentable, and constructors become
`pub(crate)` on `Compute`), and a test that loads at `Level::Scalar` and
transcribes. (whisper-engine 2.2, 11.3; whisper-kernels 1.7, 1.8, 2.3, other)

## WSP-009 - The pool counts cores from procfs and sysfs, falls back silently, and spins without bound across callers' callbacks

- `physical_cores()` in `pool.rs` reads `/proc/self/status` and
  `/sys/devices/system/cpu/cpu*/topology/thread_siblings_list` whenever
  `EngineOptions::threads` is `None`, once at `Engine::load`. It cannot be
  injected, and its test only checks `<= available_parallelism`.
  `linux_cores()` returns `None` without procfs (non-Linux, some sandboxes,
  gVisor) or when any one sibling file is unreadable (an offline CPU, a
  restricted sysfs in a container). `physical_cores()` then falls back to
  `available_parallelism()`, which counts logical CPUs, doubling the threads on
  an SMT host, with two spinners per core, which the `EngineOptions::threads`
  doc says "adds nothing". That is a silent slowdown, and the app can learn the
  count only through `engine.compute()`. `Cpus_allowed_list` is read at load, so
  a later `taskset` or cgroup change is not seen. The function says "linux" but
  is compiled everywhere.
- `src/stt.rs` loads with `EngineOptions::default()` and `[stt]` has no `threads`
  key, so on a shared desktop the engine always takes every physical core.
- `Pool::region` holds `turn` for the whole body through `dispatch`. The body,
  the decoder step via `kernels/mod.rs`, runs the caller's serial code between
  phases, including `cancel.check()`, which calls a closure the caller supplies.
  rost-live's closure in `job.rs` (`self.cancelled() || cancel.check().is_err()`)
  chains to another caller's closure. Meanwhile every worker spins in
  `changed()` without sleeping (yielding every 4096 spins), so N-1 cores burn at
  100% for as long as the closure takes. Any other transcription on the same
  engine blocks on `turn` for the whole step, not one loop, although rost-live
  runs a preview and a final on one engine and the engine docs promise "one
  never affects another's text, only its speed". That the callback is cheap and
  never re-enters the engine is not structural. `IN_TASK` and `OWNER` make a
  re-entrant `transcribe` run inline rather than deadlock, but that run then
  executes a whole transcription single-threaded inside another's step.
- `Shared::job` and `Region::job` are both `UnsafeCell<Job>`, published under
  different protocols (a word CAS against a sense flip), with the same
  transmute-to-`'static` trick in `dispatch` and `Region::phase`, and a SAFETY
  comment at each site. The invariant that a region's `dispatch` keeps
  `Shared::job` pointing at `region.worker` while `Region::job` changes per
  phase is written down nowhere as one rule. It is correct as far as the hunter
  traced it.
- `Region::range` computes `threads = self.done.len() + 1`, while `region()`
  dispatches `self.workers.len()` tasks. They agree by the order of
  construction, not by type.
- Threads are named `whisper-{i}` in every pool, so two engines (preview and
  final, or two models) give duplicate names in `top -H` and profilers.

Suggested: return the source of the count (`Topology { cores, source: Sysfs | Logical }`),
log it at startup, and inject the reader (a file-reading closure or a parsed
`Topology`) so tests can feed SMT, non-SMT, offline-CPU and container layouts;
a `threads` config key; check cancellation outside the region, between steps,
or document `Cancel` as "must be cheap, must not block, must not call the
engine" and refuse re-entry with a thread-local; region workers spin for a
bounded time, then park; one `Published<Task>` abstraction with the lifetime
erasure in one function and one SAFETY argument; build `Region` from the
spawned count; prefix thread names with a pool id. Enforcement: fixture tests
for the topology; a re-entrancy test (easy) and a worker-CPU test with a slow
cancel closure (hard); `cargo miri test -p rost-whisper pool` or loom wired into
brokkr. (whisper-engine 2.4, 6.1, 6.2, 7.1, 7.2, 7.3, 11.1, 11.2; bench-tooling 6)

## WSP-010 - Engine state reuse, poisoned locks, and retained memory

- `Engine::prepared` pops a workspace, runs, and pushes it back, after an error
  too (only a panic drops it). Whether a workspace is reusable after `Cancelled`
  mid-step depends on `Decoder::new` and `BeamCache::prepare` resetting it
  fully. The comment covers panics, not errors, and the invariant ("storage is
  reset on take, never trusted on return") lives in `decoder.rs` and `beams.rs`.
  `the_caller_can_stop_it_at_any_point` does not compare the next run's results.
- `Engine::spare` holds the workspaces of peak concurrency forever. Each is
  hundreds of MB, nothing trims them, and the bound is only the peak.
- `pool.rs` has a `lock()` helper with a documented rationale. `engine.rs`
  repeats `lock().unwrap_or_else(PoisonError::into_inner)` inline with another
  rationale. `mel.rs` uses `try_lock` and treats a poisoned lock as busy, so one
  panic while holding the spectrogram cache disables reuse for the life of that
  `Spectrogram`, silently (WSP-003).
- `Transcript::work.computed_frames -= reused` in `Engine::section` relies on
  `reused <= stored_frames`, which holds by construction.
- `Attempt::arena` is bounded by `width * text_context`, an implicit bound.
- `Random::for_attempt(index, context)` seeds attempt 0 with
  `INCREMENT * 0 = 0`, so for every model, clip and window the first fallback
  draws the same sequence, and a window that fails at 0.2 fails the same way on
  every run. That is by design, but it should be stated in the
  `fallback_temperatures` doc.
- `recovery::pause` sums 20 energies for each of about frames/3 candidates, and
  `levels` sorts a full copy three or four times per retry (once in `pause` via
  `loud`, then in each `active`).

Suggested: a doc line on `Workspace` that every user resets on take, plus a
test that cancels mid-window and checks the next transcription is identical; a
capped spare list (for example at the thread count) or
`Engine::release_buffers()`; one crate-level `lock()` helper, with a poisoned
mel cache cleared; a `debug_assert` or `checked_sub`. Enforcement: the test, and
`disallowed_methods` for `Mutex::lock` outside the helper. (whisper-engine 5.1,
5.3, 6.3, 8.2, 8.3, other)

## WSP-011 - Audio and spectrograms grow without bound, and caches trust that the audio is append-only

- `Spectrogram` in `rost-whisper`: `samples`, `Prefix::data` (bins times frames)
  and `Prefix::peaks` grow with every `append`, uncapped. Each `section` call
  copies all of `prefix.data` into a new `Vec`, which is O(n) per preview and
  O(n^2) overall. rost-live creates a new `Spectrogram` per utterance
  (`job.rs` `through`), so in practice the caller's VAD is the bound, and a VAD
  that never closes a segment (steady noise, a stuck microphone) grows memory by
  about 64 KB/s of samples plus about 32 KB/s of mel. Reuse is valid only while
  `samples` is append-only, which is structural today, since the field is
  private and only `append` mutates it. `filters` equality compares the whole
  weight vector (about 16k floats) on every call.
- `rost-live`'s `job::Input::through` reuses a cached `Spectrogram` keyed only
  by `range.start` and only ever appends, which is correct only while
  `self.audio[start..]` never changes once seen. `end_before_submit` truncates
  `self.audio`, and is safe today only because it calls `end()` at once. A
  feature that kept listening after removing the last word would make the cache
  serve stale samples.
- `Live::audio` is never drained, and offsets count from the start of the
  recording. There is no maximum length, while the binary's `Dictation` has
  `MAX_SECONDS = 300` because "a noise that the VAD takes for speech would keep
  røst from ever hearing the wake word again". That is about 230 MB an hour,
  plus `pieces` growing, and a detector that is never quiet makes it more
  likely. `Preview::prefix` is bounded by a piece.

Suggested: a documented maximum length on `Spectrogram` (refuse `section` past N
windows) or a way for the caller to drop a prefix; invalidate rost-live's
`inputs` on truncation, or key the cache by a generation counter; drain audio
before the oldest piece that still lacks text, keep a base offset for the
ranges, and add an optional maximum duration to `LiveOptions`. Enforcement:
tests with a cap, a test that truncates and requests the same start, a debug
assertion on the cached prefix length, and a test that pushes N minutes and
bounds `audio.capacity()`. (whisper-engine 7.4, 8.1; live 7.1, 8.1, 8.2)

## WSP-012 - Kernel tiles, blocks and depths are scattered, coupled to each other, and tuned to one host

These are the constants: `PRODUCT_BLOCK = 12`, `LINEAR_BLOCK = 48` and
`ATTENTION_BLOCK = 24`; `FEWEST = 4` inside `for_blocks`; the `4 * state`
chunking in `layer_norm`; `FLOAT_DEPTH` and `INTEGER_DEPTH = 32` in
`products.rs`; `4 * pool.threads()` ranges and `<= 5` packed rows; `STRIP`,
`POSITIONS = 48`, `FLOAT_DEPTH` and `BLOCKS = 16` in `gemm.rs`; `PIECES = 3` and
`WHOLE = 256` in `attention.rs`; `QUERIES = 24` and `POSITIONS = 64` in
`flash.rs`; the function-local `TOGETHER = 4 * LINE` in `vector.rs`; `TASK = 256`
in `scalar.rs`; and the `4 * stride` chunking in `window.rs`. Nothing answers
"what can I tune here", and `reference/` has no `performance.md` recording why
each value was chosen or on which host. Some must stay const because they size
stack arrays or the compiler unrolls on them. Others only steer scheduling
(`LINEAR_BLOCK`, `PRODUCT_BLOCK`, `WHOLE`, `INTEGER_DEPTH`, `4 * threads`,
`TASK`), so the second program's AVX-only CPU gets tiles tuned for the 5900X,
and the bench cannot sweep them. The couplings between them:

- `FLOAT_DEPTH = 256` is defined in both `products.rs` ("a panel fits in the
  first-level cache") and `gemm.rs` ("A float panel is 16 KiB"). The gemm module
  doc claims each sum "follows the decoder kernel's K order, including across
  slices", which is a bit-exactness claim between the two paths. No test
  compares them.
- `PIECES = 3` in `attention.rs`, while `vector/decoder.rs::merge_body`
  hard-codes three (`parts[0]`, `parts[stride]`, `parts[2 * stride]`,
  `ratios[..3]`, three `mul_add`s). With `PIECES = 4` the fourth piece is
  silently dropped, and with 2, `merge` reads the next head's scratch or past
  the end. The value is tuned to "an integral number of tasks per core for both
  16 and 20 heads on six cores", while the 5900X gives 12 and the AVX-only
  host's core count is unknown, so 60/8 is uneven on 8 cores. The
  `heads.is_multiple_of(pool.threads())` branch picks a different path per
  thread count (bit-identical, and tested at 1, 2, 4 and 5 threads). `WHOLE`
  is a measured crossover with no host recorded. `Batch::finish` decides merge
  against copy with `run.seen(0) > WHOLE`, while `part` uses
  `partition(run.most_seen())`. They agree today, but they are two expressions
  for one decision.
- Register tiles: `Simd::FLOAT_INPUTS = 6` is never read beyond a cap. Both
  impls set it to 6, and `float_tiles` hard-codes `1..=5, _ => 6` and
  `count.min(6)`. `INTEGER_INPUTS` (2 or 4) is load-bearing, and
  `integer_products_body` matches `1..=3, _ => 4`. `packed_products_body` has
  `unreachable!()` beyond 5, which relies on `products::integers` checking
  `sums.len() <= 5`, a fourth spelling. `gemm.rs::POSITIONS = 48` is documented
  as a multiple of both register tiles, and nothing checks that.
  `decoding::Tiles` must agree with `panel` (16 for f32, 8 for q5_0), which only
  the `products::logits` assert enforces, at run time.
- `matrix.rs::GROUP = 8`, while the signatures in `vector.rs` say
  `[[f32; 8]]` and `simd.rs` says `scales(&[u16; 8])`, meaning "eight floats in a
  256-bit register", which happens to equal `GROUP`.
- `LINE = 16` in `buffer.rs`, with `Line` at `align(64)` and `Half` at
  `align(32)`. The 64 is a second spelling, and `size_of::<Line>() == 64` is not
  asserted. `mod.rs` re-exports `LINE as PANEL`, two names for one value.
- `ATTENTION_BLOCK` sizes stack arrays in `mod.rs` (twice) and in
  `attention.rs::compute`. The bound, one group per row and so
  `n <= ATTENTION_BLOCK`, holds by construction but is argued nowhere, and an
  overflow would be an index panic.
- Cache assumptions: "A float panel is 16 KiB. Four unpacked integer panels
  together are 18 KiB", `FLOAT_DEPTH` "fits in the first-level cache",
  `TOGETHER` "each takes the same places in a cache with 8 ways", and `flash.rs`
  "6 KiB of scores". Sandy Bridge and Zen 3 both have a 32 KiB, 8-way L1D, so
  these hold on both current hosts by luck, not detection. A 48 KiB L1D (Ice
  Lake and later, Zen 5) is under-tuned. Nothing reads `/sys/.../cache/` or
  CPUID leaf 4. Because results are tile-independent by design, a host that
  differs is slower, never wrong.
- `LAYER_NORM_EPSILON` in `kernels/mod.rs` is a property of the Whisper model,
  not of the kernels.

Suggested: one `kernels/tiles.rs` holding every tile, block and depth constant,
each with a line saying what it trades and on which CPU it was measured, and
the measurements in `reference/performance.md`; a `Tiles` struct on `Compute`
with defaults per `Level` for the scheduling-only values; `merge` taking
`[&[[f32; LINE]]; PIECES]` or a const generic, and later a piece count derived
from threads and heads; dispatch written as a macro over the trait constants;
`PACKED_MOST = 5` shared by `products.rs` and `vector.rs`; `[[f32; GROUP]]` in
the signatures; the partition result stored on the group once. Enforcement:
const asserts (`POSITIONS % S::FLOAT_INPUTS == 0` and
`POSITIONS % S::INTEGER_INPUTS == 0`, `size_of::<Line>() == 64`,
`GROUP` equals the f32 lanes of `S::F`, `n <= ATTENTION_BLOCK` as a
`debug_assert`), the array type for `PIECES`, a text rule refusing
`const [A-Z_]+: usize` under `kernels/` outside `tiles.rs` (format constants
such as `BLOCK` and `BLOCK_BYTES` excepted), a test comparing
`Gemm::write` and `products::linear` bits if that equality is meant, a test
with 24 one-row runs, and a bit-exactness sweep over piece counts once it is a
parameter. (whisper-kernels 1.1 to 1.6, 1.10, 2.1, 2.2, 4.4, 10.3, 11.2, 11.3,
other)

## WSP-013 - Kernel work splitting, scratch memory and cache protocols are each written several ways

- Rows are split over threads five ways: `Compute::for_blocks` (two blocks per
  thread, `FEWEST = 4`), `products::linear` (`threads` or `4 * threads` ranges,
  depending on `in_region`, an ambient condition rather than a parameter),
  `layer_norm` (`4 * state` chunks above `PRODUCT_BLOCK` rows),
  `window.rs::normalize` (`4 * stride` chunks), `scalar::linear` (`TASK = 256`
  outputs), and `attention.rs` (heads times pieces, special-cased when heads
  divide threads).
- "Grow, never shrink, contents are stale" is implemented in `buffer::reuse`
  (a thread-local free list), in `window::Inputs::floats` and `blocks`, in
  `activations::part`, and in `encoder::between_zeros` (resize).
- `buffer::with_floats`, `with_inputs` and `with_groups` reach `thread_local!`
  pools, so a kernel's memory depends on which thread runs it, including the
  caller's thread, which is not a pool worker. `reuse` pops any free buffer and
  grows it to the request, so every buffer grows to the largest request its
  thread ever served (`attention.rs`'s `heads * PIECES * lines * rows * LINE`
  floats, or `gemm::strip`'s `count * STRIP` at full audio context), times the
  nesting depth (2 in `feed_forward`, `add_attention`, `attention.rs` and
  `project`), times threads plus one. The calling thread's scratch outlives
  `Engine` drops and model reloads. Because the pool pops LIFO regardless of
  size, a small nested request can take the big buffer and force the outer one
  to grow a second copy, which doubles the peak.
- Per-call allocations that grow with the input run against the module doc's
  "products of a few rows do not allocate each time": `window.rs::heads`
  (`Vec<&mut [T]>` of `heads * padded`, per layer per window), `gemm.rs::audio`
  (`destinations` and per-head `chunks`), `scalar::attention` (`rows`, per-head
  `scores`), `decoder.rs::forward` (`indices`, `inputs` per step), and
  `with_streams` from three streams up.
- The "fits" rule (reuse a cache if its shape is compatible, else rebuild) is
  restated field by field in `EncoderState::finish` for the cross caches, in
  `encode` for the self-attention cache, and in `BeamCache::fits`.
- `KeyValues`' write protocol rests on call order: `parts()` sets `len = first`
  and `prepared = end`, and `finish(len)` checks `len..=prepared`.
  `store_window` calls `drop(self.parts(0, count))` only to set `prepared`, then
  writes through `self.data`. `gemm.rs::audio` must `drop(destinations)` and then
  call `cache.finish(self.count)` per cache. Nothing checks that every part
  handed out was written, so stale data from an earlier window would be
  counted.
- `Decoder::forward` takes `models[0].storage.activations` for the batch, and
  `logits` and `tiles` of `models[0]` serve the whole batch, so stream 0's
  storage doubles as batch storage by convention.
- `forward` computes `i * inputs[0].len() + p`, right only because
  `prefill_batch` passes the same prompt to every model. A future caller with
  prompts of different lengths would score the wrong rows with no error.
- `Gemm::audio` and `Inputs::audio` call `self.normalize(..., &stacks[0])` only
  for its side effect on `self.blocks`, dropping the returned `Input`.

Suggested: one scheduling helper on `Compute` taking the unit of work and a
minimum grain, with `in_region` made an explicit argument or a `Team` handle;
scratch owned by `Compute` per worker and freed with the pool, or best-fit
selection in `reuse`; `KeyValues::fits(&self, want: &Shape)` with the shape
built by one function; a `Write<'_>` guard from `parts` that `finish` consumes;
batch scratch owned by the caller of `step_batch` or by `Compute`; a
`debug_assert!` on equal prompt lengths, or offsets from a running sum;
`#[must_use]` on `normalize`. Enforcement: the guard type with `#[must_use]`, a
test that bounds the free-list capacity after a full-context window, and an
allocation-counting test in the bench. The scheduling split is structural and
cannot be linted. (whisper-kernels 1.9, 5.1, 5.2, 6.1, 7.1, 7.2, 7.3, 8.1, 8.2,
other)

## WSP-014 - Public surface and options that carry no load outside the bench

- `TokenModel::vocab_size` is never called through the trait. The only callers
  are `self.vocab_size()` inside `decoder.rs`, and the scripted test model
  implements it for nothing.
- `decode_window_with_draft` is `pub` with no caller outside the crate, and
  `decode_window` is used only by the engine tests. Both exist "so that
  benchmarks can run one stage at a time", and the bench calls neither.
- `Mel::new` is `pub` only for benchmarks and comparisons, while
  `mel::Spectrogram` is used by rost-live and stays.
- `#[cfg(test)] fn repeats` exists only to test `repeats_tail`, and checks the
  length differently (`tokens.len() <= TAIL`) from production (`count > TAIL` in
  `ends`).
- `EngineOptions`' `encoder_weights`, `decoder_weights`, `audio_cache` and
  `threads` are `Default` in every caller outside the bench, so
  `WeightFormat::F32` and `Format::Bf16` audio caches are bench-only paths in
  production code. That is legitimate, but the `EngineOptions` doc does not say
  so, and the `encoder_weights` doc ("Choosing f32 on AVX needs timings and a
  text comparison on that CPU") is a standing note-style instruction inside API
  docs. F120 in `notes/findings.md` is the open bf16 measurement.
- `KeyValues::new` and `with_format(..., Format::F32)` both exist, which is fine.
  `Matrix::read_row` is live (token embedding), but gathers one row from a
  16-row panel per token, because the embedding is stored only in the product
  layout. `Matrix::from_f32` fills a zeroed `Buffer` with a strided scatter at
  load.

Suggested: remove `vocab_size` from the trait (keep an inherent method), make
the public wrappers and `Mel::new` `pub(crate)` if nothing outside uses them,
test `repeats_tail` directly, and say in the `EngineOptions` doc which fields are
for benchmarking. Enforcement: none in clippy for unused trait methods, so
removal is the fix. (whisper-engine 2.4, 10.1 to 10.5; whisper-kernels 10.1,
10.2, other)
