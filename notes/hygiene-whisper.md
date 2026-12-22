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

## WSP-005 - The AVX kernels have never run on Sandy Bridge in their current form

The tests of a build for Sandy Bridge pass on bygg, and the assembly inspected had
no AVX2, FMA or F16C in the AVX code. bygg's own builds use `target-cpu=native`,
which puts AVX2 and AVX-512 instructions into the AVX kernels, so they prove
nothing about that CPU. On AArch64 and RISC-V the crate has only been compiled,
with the scalar kernels. The checks are in `reference/whisper-cpu.md`.

- Run the tests on kdbrain when it is back. That is the definitive check. The
  release need not wait for it.
- The workflows `sandy-bridge.yml`, under an emulator, and `arm.yml` are written but
  have never run. Nothing covers RISC-V.
- Vector kernels for ARM only when someone needs the speed.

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

## WSP-010 - What the one spare workspace costs under concurrent load is unmeasured

The engine keeps at most one idle workspace, so sustained concurrent
transcriptions allocate more often than before. Neither memory nor throughput was
measured. The f32 audio cache of a full window on medium is about 281 MiB per
decoder, calculated from the model's dimensions. Measure such a load before adding
a setting or a public way to release buffers.

Considered and left alone: one shared `lock()` helper with a lint, since the locks
protect different things and need different recovery, and the sorting and summing
in `recovery::pause`, which sees at most 3000 powers a window and whose cut could
move if the order of summation changed.

## WSP-011 - A long recording stays in memory until its dictation ends

A microphone recording stops after five minutes by default, and live pieces and
previews are bounded, so this concerns long files and overload. It does not hold
up 0.1.0.

- The recording of an open-ended dictation grows by about 230 MB an hour until its
  final text is handed off. Release audio once no piece needs it, keeping absolute
  sample offsets. That changes who owns the recording and its pending jobs.
- The CLI loads a whole WAV file before it feeds the driver, which stores another
  copy.
- The 30 s audio budget covers only the driver's mailbox. Finished dictations that
  wait for transcription can pile up if the engine falls behind.
- `GrowingClip` grows for as long as its caller appends. That is documented and
  deliberate: a spectrogram is scaled by the loudest point in the requested range,
  so dropping a prefix could change the text.

Take the first three together when long files or sustained overload matter.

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
