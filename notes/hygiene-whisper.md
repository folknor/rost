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

The design hunt (whisper-kernels 4.1, 4.4) reached both halves from code: the
crate cannot build off x86_64 because `vector.rs` imports `Avx`/`Avx2`
unconditionally and `entry!` emits `#[target_feature(enable = "avx...")]`,
which matters if the second program ever targets ARM; and `Avx::add_16`'s
`adds` against `add` on `cfg!(target_feature = "avx2")` gives the same result
only because no prefix overflows, an argument made in `quantize_body`, so if it
broke, AVX results would differ between a native and a generic build.

## WSP-009 - Thread defaults and waiting across decoder callbacks

- `cpu::physical_cores` falls back silently to logical CPUs when it cannot
  read the affinity mask or a sibling list. This can put two workers on
  one physical core. `Engine::load` chooses once, so later affinity changes
  are missed. The CLI uses `EngineOptions::default()` and has no thread
  setting. Consider reporting the count and its source and letting the
  user limit threads on a shared machine.
- `Pool::region` holds the pool's turn across a whole decoder step.
  `decoder/activations.rs` calls the user's cancellation check between
  layers. Workers spin in `changed`, yielding every 4096 spins, even if
  the callback blocks. Other callers wait for the turn. Consider bounding
  the spin or specifying a cheap, nonblocking callback without re-entry.
  A region nested on another pool's owner thread runs its body without
  starting a region of its own. The inner pool's loops can still dispatch
  normally and `products::linear` picks the non-region granularity.
- Every pool uses the same thread names, which makes engines hard to
  distinguish in profilers. Consider including a pool number.
- `buffer::reuse` drops the borrowed scratch allocation when the task
  panics. A later call may have to allocate again.

(whisper-engine 2.4, 6.1, 6.2, 7.1, 7.2, 7.3, 11.1, 11.2; bench-tooling 6;
whisper-kernels 3.6)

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

The design hunt (whisper-model 3.4, 4) reached the `computed_frames -= reused`
subtraction too, as part of a report assembled over four functions
(STR-022 in `notes/structural.md`).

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

The design hunt (whisper-model 4, 2.12) adds that `Spectrogram::section`
compares `MelFilters` by value (about 16k floats for 80 bins) and clones them
into the cache on every call, where an identity would do because the engine's
filters never change, and that the comparison exists only because the fields
are `pub` (STR-023 in `notes/structural.md`).

## WSP-012 - Kernel tiling is tuned to one host

The sizes that only steer tiling and scheduling were chosen on the 5900X:
`PRODUCT_BLOCK`, `LINEAR_BLOCK`, `ATTENTION_BLOCK`, `INTEGER_DEPTH`,
`FLOAT_DEPTH`, `SPARE`, the scalar `TASK`, and `PIECES` and `WHOLE` in decoder
attention. The second program's AVX-only CPU gets the same ones, and the bench
cannot sweep them.

- `PIECES = 3` gives "an integral number of tasks per core for both 16 and 20
  heads on six cores". Other core counts can come out uneven, and `WHOLE` is a
  measured crossover with no host recorded. Unlike the others, these two change
  how the result is rounded.
- The depths, `TOGETHER` and the score tile of encoder attention assume a
  32 KiB, 8-way first-level data cache, which both current hosts have. Nothing
  reads the real one from `/sys/.../cache/` or CPUID leaf 4, so a CPU with
  48 KiB is under-tuned. Such a host is slower, never wrong.
- `reference/` has no `performance.md` with the measurements behind each value.

Possible: defaults per `Level` for the scheduling-only values, and a piece count
derived from threads and heads. (whisper-kernels 1.1 to 1.6, 4.4)

## WSP-013 - Kernel work splitting and scratch memory are handled several ways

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
  (`Vec<&mut [T]>` of `heads * padded`, per layer per window), `AudioCache::write_heads`
  (`writes`, `heads` and per-head `chunks`), `scalar::attention` (`rows`, per-head
  `scores`), `decoder.rs::forward` (`indices`, `inputs` per step), and
  `Streams::collect` from three streams up.
- `Decoder::forward` takes `models[0].storage.activations` for the batch, and
  `logits` and `tiles` of `models[0]` serve the whole batch, so stream 0's
  storage doubles as batch storage by convention.
- `forward` computes `i * inputs[0].len() + p`, right only because
  `prefill_batch` passes the same prompt to every model. A future caller with
  prompts of different lengths would score the wrong rows with no error.

Suggested: one scheduling helper on `Compute` taking the unit of work and a
minimum grain, with `in_region` made an explicit argument or a `Team` handle;
scratch owned by `Compute` per worker and freed with the pool, or best-fit
selection in `reuse`. Let the caller of `step_batch` or `Compute` own batch scratch.
Assert equal prompt lengths or take offsets from a running sum.
Consider a test that bounds the free-list
capacity after a full-context window and an allocation-counting test in the
bench. The scheduling split is structural and
cannot be linted. (whisper-kernels 1.9, 5.1, 5.2, 6.1, 7.1, 7.2, 7.3, 8.1, 8.2,
other)

Each kernel knows the pool's scheduling (static ranges in a region,
dynamic otherwise) and picks its own task count. The pool could expose
`pool.split(len, quantum)` or `for_each_split`, knowing whether it is in a
region, so kernels say only "this many units, multiples of N".
(whisper-kernels 2.7)

## WSP-130 - The spectrogram cache poisoning note has a stale cross-reference

WSP-010's spectrogram-cache bullet cites WSP-003, which covered Silero model
identity and has closed. Drop the unrelated citation when WSP-010 is next
edited.
