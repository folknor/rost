# Hygiene hunt: whisper-kernels

Scope: `crates/rost-whisper/src/kernels/`, `src/encoder.rs`, `src/encoder/`, `src/decoder.rs`,
`src/decoder/`. Read only, nothing was built or run. Findings are unranked. Each one ends with what
could enforce the fix.

Existing enforcement I read first: the workspace clippy deny list in `Cargo.toml`, which already
covers casts, `unwrap_used`, `too_many_arguments` and `float_cmp`. `rost-whisper/src/lib.rs` has
`deny(clippy::undocumented_unsafe_blocks)`, and `brokkr.toml` has the dependency rules that keep the
engine dependency-free. None of it covers tunables, ISA layering or tile coupling, which is where
most of what follows sits.

---

## 1. One value, one owner

### 1.1 The piece count of decoder attention is spelled twice, and one copy is implicit
`kernels/attention.rs` defines `PIECES = 3`. `kernels/vector/decoder.rs::merge_body` hard-codes
three pieces: `parts[0]`, `parts[stride]`, `parts[2 * stride]`, `ratios[..3]`, and three
`mul_add`s per strip. Nothing ties the two together. If someone sets `PIECES = 4` the code still
compiles, the fourth piece is dropped without a sound, and the output is wrong. With `PIECES = 2`,
`merge` reads `parts[2 * stride]` from the next head's scratch, or past the end. They agree today.
- Fix: give `merge` a `[&[[f32; LINE]]; PIECES]` argument, or a const generic `N`, and loop over it.
- Enforce: a type. With an array of length `PIECES`, any other count fails to compile.

### 1.2 `FLOAT_DEPTH = 256` is defined twice
`kernels/products.rs` (decoder products) and `kernels/gemm.rs` (encoder window GEMM) each define
`const FLOAT_DEPTH: usize = 256`, with two different reasons: "a panel fits in the first-level
cache with room for the inputs" versus "A float panel is 16 KiB". The two can be tuned on their
own, but nothing says whether they should be. The gemm module doc says "Each sum follows the
decoder kernel's K order, including across slices". That is a bit-exactness claim between the two
paths, so splitting K differently in the two files is a real risk if anyone relies on encoder and
decoder products agreeing. Today no test compares them, and each path is only compared with
itself across thread counts.
- Fix: one `const` in a `kernels/tiles.rs` (see 2.1). If they really are separate knobs, give them
  separate names and say why.
- Enforce: a text rule that refuses `const FLOAT_DEPTH` outside one file. Alternatively, a test that
  runs the same product through `Gemm::write` and `products::linear` and compares bits, if that
  equality is meant.

### 1.3 Register-tile widths are spelled at the trait and again in the dispatch matches
`Simd::FLOAT_INPUTS = 6` and `INTEGER_INPUTS = 2/4` are trait constants. `float_tiles` matches
`1..=5, _ => 6` and advances by `count.min(6)`. `integer_products_body` matches `1..=3, _ => 4` and
advances by `count.min(4)`. `packed_products_body` handles `1..=5` with `unreachable!()` for
anything else. That relies on the caller in `products::integers` checking `sums.len() <= 5`, which
is a fourth spelling. If `FLOAT_INPUTS` drops to 4 the match still uses 6 for the `_` arm. Today it
is `min(6)` with `count <= 6`, so it works. If it rises to 8, nothing ever uses 7 or 8.
`gemm.rs::POSITIONS = 48` is documented as "a multiple of both vector kernels' register tiles", but
nothing checks that.
- Fix: write the dispatch with a macro over `S::FLOAT_INPUTS`. At minimum, add
  `const _: () = assert!(POSITIONS % 6 == 0 && POSITIONS % 4 == 0)`, phrased through the trait
  constants, and a named `PACKED_MOST = 5` shared by `products.rs` and `vector.rs`.
- Enforce: const assertions that build on the trait constants. The `5` in `products.rs` and the
  `unreachable!` in `vector.rs` become one constant.

### 1.4 `ATTENTION_BLOCK` sizes stack arrays in three places
`mod.rs` uses `[runs[0]; ATTENTION_BLOCK]` twice, in `attention` and `add_attention`, and
`attention.rs::compute` uses `[(0, runs[0]); ATTENTION_BLOCK]`. The `groups` array in
`attention.rs` holds one entry per causal group, not per run. A causal run is split wherever
`partition(seen)` changes, and at most one such change is possible inside a block (None to Some),
so `n <= ATTENTION_BLOCK` holds as long as runs per block plus splits stay at or below 24. That
bound is never stated. A block of 24 rows that comes from 24 single-row runs, one of which crosses
256 positions, still fits, because a 1-row run cannot split. The safety is real but it is argued
nowhere. Overflow is an index panic, not memory unsafety.
- Fix: state the bound in a comment next to the array, or use a small `Vec`. The slice length is
  `count <= ATTENTION_BLOCK` rows and each row yields at most one group, so the bound holds by
  construction. Saying so is enough.
- Enforce: a `debug_assert!(n <= ATTENTION_BLOCK)` documents it. A test with 24 one-row runs.

### 1.5 `LINE = 16` (floats per cache line) is the cache-line assumption, re-exported as `PANEL`
`buffer.rs` defines `LINE`, and the `Line` type has `align(64)`. The 64 is a second spelling:
`size_of::<Line>() == 64` is not asserted, and `16 * 4 = 64` holds only because `f32` is 4 bytes.
`Half` is `align(32)` and holds `LINE / 2` words. `mod.rs` re-exports `LINE as PANEL` for the
rest of the crate, so the same value has two names.
- Fix: `const _: () = assert!(size_of::<Line>() == 64 && align_of::<Line>() == 64)`, plus the
  same for `Half`. Pick one name.
- Enforce: const assertions.

### 1.6 The q5_0 row-group width `GROUP = 8` is spelled as a literal in kernel signatures
`matrix.rs::GROUP = 8`, but `vector.rs` writes `sums: &mut [[f32; 8]]` in `integer_products`,
`packed_products`, `integer_tile` and `packed_tile`, and `simd.rs` writes `scales(&[u16; 8])`. The
8 there is "eight floats in a 256-bit register", which happens to equal `GROUP`. The two meanings
are welded together and nothing says so.
- Fix: `[[f32; GROUP]]` in the signatures, plus a const assertion that `GROUP` equals the f32 lanes
  of `S::F`.
- Enforce: a type and a const assertion.

### 1.7 The scalar/vector split is decided again at about fifteen call sites
`if isa.level() == Level::Scalar { scalar::... } else { vector::... }` appears in `mod.rs`
(`product`, `attend`, `layer_norm`, `gelu`, `softmax`, `log_sum_exp`), `gemm.rs` (`write`,
`audio`), `window.rs::attend`, `matrix.rs` (twice), `key_values.rs` (lanes, `Branches::check`), and
`decoder.rs` (`fused`). A further layer of "this cannot be scalar" assumptions holds only because of
which `Weights` variant exists: `vector::entry` does `Avx::new(isa).expect("vector instructions")`,
`gemm.rs` has `unreachable!()` on `Input::Floats` for scalar, `products::prepared` has
`unreachable!("weights for the scalar kernels")`, and `window.rs::normalize` calls
`vector::layer_norm` unconditionally in the blocks branch, which is only right because `takes_blocks`
implies non-scalar weights. That is safety by coincidence of layout, held up in many places at once.
- Fix: split `Isa` into `enum Isa { Scalar, Vector(VectorIsa) }`, where `VectorIsa` is the only
  thing `vector::*` accepts. Better still, give `Compute` a `Kernels` trait object or enum chosen
  once, with `Matrix` and `KeyValues` parameterized by it, so a scalar `Matrix` cannot reach a
  vector kernel. The `expect("vector instructions")` then becomes unrepresentable.
- Enforce: a type. Once `vector::*` takes `VectorIsa`, every bad spelling is a compile error.

### 1.8 The ISA has many owners per process, checked by panics
`Compute` owns an `Isa`. Every `Matrix` and `KeyValues` carries one too, and so do `BeamCache`
(`beams.rs`), `Selection` (`decoding/search.rs: pub isa`), `Head` and `Batch` in decoding. They are
compared at run time: `assert_eq!(weight.isa(), self.isa, "weights packed for another CPU")`, the
same assertion for caches, `gemm.rs::new`, `products::logits`, and `window.rs::attend`.
`decoder.rs::forward` even turns off the fused logits path when `requests.iter().all(|r| r.isa ==
compute.isa())` fails ("A caller comparing models may ask for scalar reductions"). So a second
owner of the ISA is a supported, silent switch of code path, not just an error check. In
production the engine passes the same `Isa::detect()` everywhere (`engine.rs::load`), so the copies
cannot have diverged there. Tests and benchmarks are another matter.
- Fix: make `Matrix`, `KeyValues` and `BeamCache` constructible only through `Compute`
  (`compute.matrix_from_q5_0(...)`), so they share its ISA by construction. Make the reduction ISA
  of a `Selection` a separate, named concept ("reduction kernels") instead of a second `Isa` that
  must happen to match.
- Enforce: a structural rule. Constructors become `pub(crate)` on `Compute`, and the bare
  `Matrix::from_*` go away.

### 1.9 The audio-cache "fits" rule is written twice
`encoder.rs::EncoderState::finish` has a `fits` closure (isa, heads, state, format, capacity) for
the cross caches, and `encode` has another `fits` (isa, heads, state, capacity, no format) for the
self-attention cache. `decoder.rs::new` has a third, `BeamCache::fits`. Each is a field-by-field
restatement of "is this cache the shape this model and compute want". The shapes differ, but the
rule is the same: reuse if compatible, otherwise rebuild.
- Fix: `KeyValues::fits(&self, want: &Shape) -> bool`, with the shape built by one function from
  the model and compute.
- Enforce: a structural rule (one method). It cannot be linted.

### 1.10 `LAYER_NORM_EPSILON`, the GELU `ERF` table, and the Cephes `exp` constants
`LAYER_NORM_EPSILON` lives in `kernels/mod.rs`. It is a property of the Whisper model, not of the
kernels. ggml reads it from hparams for some models, and Whisper uses 1e-5 throughout. `ERF` and
`ERF_P` are owned by `scalar.rs` and borrowed by `vector.rs::gelu_of`, which is correct: one owner.
The `exp` polynomial lives only in `vector.rs`. The scalar side uses `f32::exp`, so the two differ
by design, and "the scalar kernels define the right result" holds only up to tolerance. That is
documented. No change needed beyond noting that the epsilon is a model constant sitting in the
kernels.
- Enforce: none needed. A move to `model.rs` would be structural.

## 2. Values nobody can find, change, or trust

### 2.1 No inventory of tunables
The performance knobs of this scope are spread over seven files: `PRODUCT_BLOCK = 12`,
`LINEAR_BLOCK = 48`, `ATTENTION_BLOCK = 24`, `FEWEST = 4` (inside `for_blocks`), `mod.rs`
`4 * state` chunking in `layer_norm`, `products.rs` `FLOAT_DEPTH`, `INTEGER_DEPTH = 32`,
`4 * pool.threads()` ranges and `<= 5` packed rows, `gemm.rs` `STRIP`, `POSITIONS = 48`,
`FLOAT_DEPTH`, `BLOCKS = 16`, `attention.rs` `PIECES = 3`, `WHOLE = 256`, `flash.rs`
`QUERIES = 24`, `POSITIONS = 64`, `vector.rs` `TOGETHER = 4 * LINE` (a function-local const in
`sum_values`), `scalar.rs` `TASK = 256`, and `window.rs` `4 * stride` chunking in `normalize`.
Several are function-local (`FEWEST`, `TOGETHER`), and several are bare literals (`4 * state`,
`4 * stride`, `4 * pool.threads()`, `<= 5`). Nothing answers "what can I tune here", and `reference/`
holds only `whisper-omissions.md`. There is no `performance.md` that records why each value was
chosen or what host it was measured on.
- Fix: one `kernels/tiles.rs` with every tile, block and depth constant, each with a doc line
  saying what it trades and on which CPU it was measured. Literals become named constants. The
  measurements belong in `reference/performance.md`, as AGENTS.md's folder layout already
  foresees.
- Enforce: a text rule in the gremlin or brokkr check, "no `const [A-Z_]+: usize` under
  `kernels/` outside `tiles.rs`", with exceptions for format constants such as `BLOCK` and
  `BLOCK_BYTES`.

### 2.2 No injection point for the tiles, so the AVX-only host cannot be tuned without editing source
Every value in 2.1 is a `const`, so the second program on the AVX-only CPU gets 5900X-tuned tiles
and cannot try others without a rebuild. Benchmarks also cannot sweep them. Some are const because
they size stack arrays (`QUERIES`, `POSITIONS` in flash, `ATTENTION_BLOCK`), and some because the
compiler unrolls on them, which is legitimate. Others (`LINEAR_BLOCK`, `PRODUCT_BLOCK`, `WHOLE`,
`INTEGER_DEPTH`, `4 * threads`, `TASK`) only steer scheduling and could be fields of a `Tiles`
struct held by `Compute`, with a per-`Level` default.
- Fix: a `Tiles` struct on `Compute` (defaults per `Level`), with const-only items kept const and
  documented as such.
- Enforce: a structural rule. It cannot be linted.

### 2.3 The ISA cannot be overridden in production
`Engine::load` always calls `Isa::detect()`. `rost-bench` can choose a level through `Isa::new`,
but the program cannot. Comparing the AVX path against AVX2 on the dev host, or forcing scalar to
rule out a kernel bug while debugging a bad transcription, needs a code change.
`EngineOptions.threads` exists, but there is no `EngineOptions.isa: Option<Level>`.
- Fix: `EngineOptions::isa`, validated through `Isa::new` at load. That turns it into an error when
  the CPU lacks it, a refusal and not a panic.
- Enforce: a test that loads with `Level::Scalar` and transcribes.

## 3. One channel, one implementation

### 3.1 Nothing in this scope logs, and the chosen ISA is never reported
`rost-whisper` has no dependencies, so no `tracing`, by design (`brokkr.toml` enforces it). As a
result, which ISA was detected, how many threads, and whether the fused logits path or the
quantized-input path was taken are invisible to the operator. `rost` (the app) does not log
`engine.compute().isa()` either: I found no hit for `isa()` under `src/`. On the second program's
AVX-only CPU, a silent fall to `Scalar` would come from an `is_x86_feature_detected!` that says no
(OS has XSAVE disabled, a VM that masks AVX), and would cost many times the run time with nothing
to say why.
- Fix: the app, and the second program, log `engine.compute().isa().level()` and `threads()` once at
  load at info level. The crate could expose a `Display` for a one-line summary of the compute
  configuration, so every consumer prints the same thing.
- Enforce: a test in the app that the load log line exists is overkill. A code-review rule is
  enough. It cannot be enforced mechanically.

### 3.2 Panic messages are the operator text for model problems
`encode` panics with `"{positions} positions, where the model takes 1 to {most}"` and
`"mel bins"`. `Rows::new` panics with `"{count} rows of {width} every {stride} do not fit"`. These
are fine as programmer-error asserts, but see 4.2: some are reachable from model-file content.

## 4. Errors

### 4.1 Cancellation is the only error that travels, which is right
`encode`, `EncoderState::finish` and `Activations::forward` return `Result` only for
`Error::Cancelled`. `encode` leaves `positions = 0` on error, as documented. This is consistent.

### 4.2 A malformed model file reaches kernel asserts instead of the loader's refusal
The loader is outside scope, so I checked only what these kernels assume. `encode` asserts
`weights.conv1.weight.cols() == CONV_KERNEL * bins`. Mel bins come from the model file's hparams
in the loader, so this holds only if the loader checked it. `Gemm::audio` indexes `caches[0]`,
which panics on a model with zero decoder layers, and asserts
`weight.rows() == caches.len() * 2 * state`. `Inputs::audio` asserts `caches.is_empty()` after
splitting by `stack.weight.rows() / (2 * state)`. That integer division silently floors when a
stack's rows are not a multiple of `2 * state`. `KeyValues::with_format` asserts
`state.is_multiple_of(heads)`. `gemm.rs::audio` uses `!width.is_multiple_of(STRIP)` to fall back
to row-wise audio, so odd head widths are supported there, but `window.rs::attend` and `flash`
assume `width <= padded_width`, and that is fine. If the loader does not validate heads divides
state, stack rows divide by `2 * state`, at least one layer, and q5_0 cols a multiple of 32
(`Matrix::from_q5_0` does refuse that one), then a bad file is an abort in a kernel, where the
operator was owed a refusal at load.
- Fix: one `ModelShape::validate` in the loader that states every invariant the kernels assert,
  returning `Error::Model`. The kernel asserts stay as backstops.
- Enforce: a test, a loader test per invariant with a crafted header, asserting `Err`, not a panic.
  Neighbour scope (loader) should confirm which of these are already covered.

### 4.3 Prompt length and token range panic
`Decoder::check_prompt` and `check_tokens` assert. Prompts are built by `decoding` from options
(initial prompt, previous text). If any caller-controlled text can push the prompt past
`context_limit`, that is an abort on operator input. Decoding is the neighbour, so I did not
verify truncation there. Flagging it for the decoding hunt.
- Enforce: a test in decoding that the longest allowed initial prompt plus previous text fits.

### 4.4 `products::logits` asserts on caller-provided tile geometry
`assert!(first.is_multiple_of(panel) && width <= rows - first)` sits inside a pool task. A panic
there is caught by the pool and re-raised (pool behaviour, neighbour scope). This is a programmer
contract and is fine as an assert. It is noted only because the vocabulary tiling in
`decoding::Tiles` must agree with `panel` (16 for f32, 8 for q5_0), and that is a cross-module
coupling of tile sizes (see 1.3) enforced only at run time.

## 5. Policy invented per call site

### 5.1 "How to split rows over threads" is written five ways
`Compute::for_blocks` (two blocks per thread, `FEWEST = 4`), `products::linear`
(`threads` or `4 * threads` ranges depending on `in_region`), `layer_norm` (`4 * state` chunks
above `PRODUCT_BLOCK` rows), `window.rs::normalize` (`4 * stride` chunks), `scalar::linear`
(`TASK = 256` outputs), and `attention.rs` (heads times pieces, with a special case when heads
divide threads). Each was tuned on its own. The `in_region` switch in `products::linear` means the
work split depends on whether the caller is inside `decoder_step`'s region, which is an ambient
condition, not a parameter.
- Fix: one scheduling helper on `Compute` that takes the unit of work and a minimum grain, and
  makes `in_region` an explicit argument or a property of a `Team` handle passed down.
- Enforce: a structural rule. It cannot be linted.

### 5.2 Buffer growth policy is written three ways
`buffer::reuse` (thread-local free list, grow-only), `window::Inputs::floats` and `blocks`
(grow-only fields), `activations::part` (grow-only `Vec`), and `encoder::between_zeros` (resize).
All are "grow, never shrink, contents are stale". They are consistent, but they are four
implementations of one rule (see 8.1 for what that costs).

## 6. Ambient dependencies

### 6.1 Thread-local scratch is ambient state
`buffer::with_floats`, `with_inputs` and `with_groups` reach `thread_local!` pools. The kernels'
memory therefore depends on which thread they run on, including the caller's thread, which is
not a pool worker. Production logic is not handed its scratch. It is safe: the borrow is released
before `task` runs, and nesting is supported. But the memory's lifetime is not tied to `Compute`
or `Engine` (see 8.1).

### 6.2 `is_x86_feature_detected!` and `cfg!(target_feature)` are the host, read in two different ways
`Isa::detect` reads the CPU at run time. `simd.rs::Avx::add_16` reads the build target at compile
time: `if cfg!(target_feature = "avx2")` picks wrapping or saturating 16-bit adds inside the AVX
kernel. So the "AVX" kernel is different code depending on how the binary was built, which leads
to 11.1.

## 7. Shared state and locking

### 7.1 `KeyValues` write protocol rests on call order
`parts()` sets `len = first` and `prepared = end`, then `finish(len)` checks
`len..=prepared`. `store_window` does `drop(self.parts(0, count))` only to set `prepared`, then
writes through `self.data` directly, then calls `finish`. `audio_heads` calls `parts`, hands out
`PartData` borrows, and the caller (`gemm.rs::audio`) must `drop(destinations)` and then call
`cache.finish(self.count)` per cache. The protocol "parts, then write all of them, then finish" is
checked only for the range (tests cover it). Whether every handed-out part was actually written is
not checked, and stale data from an earlier window would be counted. This is documented ("what lies
past the length is stale"), and `finish` refuses more than was handed out, but it does not prove
the writes happened. In `gemm.rs::audio` a panic in one pool task means the pool re-raises, so
`finish` is never reached, which is correct.
- Fix: a `Write<'_>` guard returned by `parts` that calls `finish` on drop or consumes itself in
  `finish`. Then "finish without parts" and "parts without finish" cannot be spelled.
- Enforce: a type (guard), with `#[must_use]`.

### 7.2 `Decoder::forward` borrows the first stream's scratch for the batch
`std::mem::take(&mut models[0].storage.activations)`, use, then put back. If
`activations.forward` panics, `models[0]` is left with an empty `Activations`. That is harmless
(`Default`) and matches the "either as it was or has no live text" promise only because
`Activations` holds no state that matters. `logits` and `tiles` of `models[0]` are also used for
the whole batch, so stream 0's storage doubles as batch storage, and the rest get copies
(`extend_from_slice`). This is an invariant held by convention: the batch owner is index 0.
- Fix: batch scratch owned by the caller of `step_batch` (or by `Compute`), not by stream 0.
- Enforce: a structural rule.

### 7.3 `prefill_batch` assumes all prompts have equal length
`forward` computes indices as `i * inputs[0].len() + p`, which is right only because
`prefill_batch` passes the same `prompt` to every model. `forward` is generic over `inputs`, so a
future caller with different prompt lengths would score the wrong rows with no error.
- Fix: `debug_assert!(inputs.iter().all(|t| t.len() == inputs[0].len()))` when `want` is `Some`,
  or compute offsets with a running sum.
- Enforce: an assertion, or a type (`want` only on a `SharedPrompt` input).

## 8. Unbounded growth

### 8.1 Thread-local scratch never shrinks and outlives the engine
`buffer::reuse` pops any free buffer and resizes it up to the request, so over time every buffer
in a thread's free list grows to the largest request that thread ever served. The count of buffers
equals the deepest nesting (`feed_forward`: 2, `add_attention`: 2, `attention.rs`: 2 nested, and
`project`: 2). The largest request is `attention.rs`'s
`heads * PIECES * lines * rows * LINE` floats, or `gemm::strip`'s `count * STRIP` at full audio
context. Every pool worker and the calling thread keep this for their lifetime. The calling thread
is the app's transcription thread and is never a pool worker, so its scratch survives
`Engine` drop and model reloads. It is bounded by the largest model and context, not unbounded,
but it is invisible, never released, and multiplied by threads plus 1. Because free buffers are
popped in LIFO order regardless of size, a small nested request can grab the big buffer and force
the outer one to grow a second copy to the high-water size, which doubles the peak.
- Fix: scratch owned by `Compute` (per worker, freed when the pool drops), or best-fit selection
  in `reuse`.
- Enforce: a test that measures free-list capacity after a full-context window and asserts a
  bound.

### 8.2 Per-call allocations that grow with input
`window.rs::heads` allocates `Vec<&mut [T]>` of `heads * padded` per layer per window.
`gemm.rs::audio` allocates `destinations` and per-head `chunks` Vecs per window.
`scalar::attention` allocates `rows` and per-head `scores` Vecs. `decoder.rs::forward` allocates
`indices` and `inputs` Vecs per step. `with_streams` allocates once there are three or more
streams. None is unbounded, but they run against the module doc's "products of a few rows do not
allocate each time".
- Enforce: an allocation-counting test in the bench is possible. Otherwise none.

## 9. Secrets or personal data
None in scope. The kernels see only floats and token ids. Panic messages include token ids and
counts, not text.

## 10. Code that is no longer load-bearing

### 10.1 `KeyValues::new` keeps a two-constructor surface for one call site pattern
Not dead, but `with_format(..., Format::F32)` and `new` both exist. Fine.

### 10.2 `Matrix::read_row` for the panel layouts
It is used by `activations.rs` for the token embedding (`weights.embedding.weight.read_row`), so
it is live. It does a strided gather of one row from a 16-row panel per token, every token. That is
not dead, but it is a smell: the embedding is stored only in the product layout.

### 10.3 `Simd::FLOAT_INPUTS` is never read
`float_tiles` hard-codes the match up to 6 and uses `S::FLOAT_INPUTS` only as
`rest.len().min(S::FLOAT_INPUTS)`, then advances by `count.min(6)`. Both impls set it to 6, so
the trait constant is one value since it was added. `INTEGER_INPUTS` does differ (2 for AVX,
4 for AVX2), so it is load-bearing. `FLOAT_INPUTS` is not, beyond its role as a cap.
- Enforce: none. Fold it into 1.3.

### 10.4 The `Avx::add_16` AVX2 branch
See 11.1. The `cfg!(target_feature = "avx2")` branch exists only so the AVX kernel is fast when it
runs on an AVX2 build, that is on the dev host in tests and benchmarks, which never ship it. On
the host that ships the AVX kernel (built without AVX2), the branch is dead.

## 11. Host assumptions

### 11.1 The AVX kernel tested on the dev host is not the AVX kernel that ships
`lib.rs` says "Each machine builds its own binary and may use `target-cpu=native`". On the 5900X,
a native build enables AVX2 and FMA globally. Then:
- `#[target_feature(enable = "avx,ssse3,sse4.1")]` adds features to a baseline that already has
  AVX2 and FMA. LLVM can and does emit AVX2 and FMA instructions inside the "Avx" kernel: it may
  fuse `mul` plus `add` into FMA (which changes rounding) and widen the 128-bit integer halves into
  256-bit AVX2 ops.
- `Avx::add_16` chooses wrapping adds under `cfg!(target_feature = "avx2")` and saturating adds
  otherwise.

So `Isa::all()` tests and `rost-bench --isa avx` on the dev host exercise an "AVX" kernel built
with AVX2 available. They prove neither that it runs on Sandy Bridge (no illegal instruction) nor
that its bits match what the AVX-only host computes. The `entry!` doc warns that a native build
hides missed inlining, which is the same hazard pointed the other way. `.cargo/config.toml` sets no
`rustflags`, so whether this applies depends on each developer's environment. That is itself an
ambient host assumption.
- Fix: a CI job, or a `brokkr check` sweep, that builds the crate's tests with
  `-C target-cpu=sandybridge` (or `x86-64-v2` plus `avx`) and runs them under Intel SDE or
  `qemu-x86_64 -cpu SandyBridge`. That proves both "no AVX2 instruction" and the bits. Remove the
  `cfg!(target_feature = "avx2")` branch, or test both arms.
- Enforce: a check wired into the build (an emulated run). A cheaper partial check: run
  `objdump` on the `avx` monomorphizations of a Sandy Bridge-targeted build and grep for
  `vpbroadcast`, `vfmadd` and 256-bit integer ops.

### 11.2 Tile sizes assume Zen 3 caches
`gemm.rs`: "A float panel is 16 KiB. Four unpacked integer panels together are 18 KiB". That
assumes room in a 32 KiB L1D alongside inputs. `products.rs` `FLOAT_DEPTH`: "fits in the
first-level cache". `vector.rs::TOGETHER`: "each takes the same places in a cache with 8 ways".
`flash.rs`: "6 KiB of scores". Sandy Bridge also has a 32 KiB, 8-way L1D, so these hold for both
current hosts, by luck rather than by detection. A host with a 48 KiB L1D (Ice Lake and newer
Intel, Zen 5) is just under-tuned. Nothing reads `/sys/devices/system/cpu/cpu0/cache/` or CPUID
leaf 4. The result on a different host is a silent degradation, never a wrong answer, since
results are tile-independent by design.
- Fix: record the assumption in `tiles.rs` and `reference/performance.md` together with the
  measured hosts. Optionally pick per-`Level` defaults.
- Enforce: none, beyond a benchmark per host.

### 11.3 `PIECES = 3` is tuned to a core count
`attention.rs`: "Three nearly equal pieces give an integral number of tasks per core for both 16
and 20 heads on six cores." That is 48 or 60 tasks over 6 threads. The 5900X has 12 physical cores
(`physical_cores()` gives 12, so 48/12 works and 60/12 works). The AVX-only host's core count is
unknown to the code. On 8 cores, 60/8 is uneven. The branch `heads.is_multiple_of(pool.threads())`
picks a different code path per thread count (the results are bit-identical, and tests cover 1, 2,
4 and 5 threads at 300 positions). `WHOLE = 256` is likewise a measured crossover with no host
recorded. On a host with another core count this is a silent degradation, not a wrong answer.
- Fix: derive the piece count from `threads` and `heads` at run time (the smallest p with
  `heads * p % threads == 0`, capped). That needs 1.1 fixed first, so that `merge` takes any count.
- Enforce: a test that sweeps piece counts for bit-exactness once it is a parameter.

### 11.4 x86_64 only for vectors, which is deliberate
`isa.rs` has a non-x86 fallback to `Scalar`, and `simd.rs` has `#[cfg(target_arch = "x86_64")]`
around the impls. `vector.rs::entry!` names `Avx` and `Avx2` unconditionally, though, and
`simd.rs` re-exports them only on x86_64, so the crate does not compile on aarch64 even though
`isa.rs` pretends to support it. The non-x86 `supported` is dead code that suggests portability
the crate does not have. On an ARM host the result is a build failure, not scalar.
- Fix: either cfg-gate `vector` and every vector dispatch on x86_64, so non-x86 really is scalar,
  or delete the non-x86 branch and add `compile_error!` on other arches.
- Enforce: a `cargo check --target aarch64-unknown-linux-gnu` step in `brokkr check`.

### 11.5 OS support for AVX state is assumed to follow CPUID
`is_x86_feature_detected!("avx")` checks OSXSAVE and XCR0 in std, which is correct. No finding,
noted because the second program's host is the one where this matters.

### 11.6 Writes outside owned locations
None in scope. The kernels write only to memory they own.

## Other things noticed

- `gemm.rs::Gemm::audio` and `Inputs::audio`: `self.normalize(..., &stacks[0])` is called only for
  its side effect on `self.blocks`. The returned `Input` is dropped, and the loop then reads
  `self.blocks[..rows.len() / BLOCK]` directly. That works, but the return value being ignored is
  a smell. `#[must_use]` on `normalize` would flag it.
- `attention.rs::Batch::finish` decides merge versus copy with `run.seen(0) > WHOLE`, while `part`
  decides the piece step with `partition(run.most_seen())`. For `Causal` groups the grouping makes
  these agree, and for `Branches` `seen(i)` is constant, so this is correct today. The two use
  different expressions for one decision, so it is fragile. Store the `partition` result on the
  group once.
- `vector/decoder.rs` scores recent branch rows with a scalar `mul_add_scalar` loop per element
  inside a vector kernel (`attention_in`, the `scores[recent..len]` loop) and accumulates their
  values with 8-wide chunks plus a scalar tail. It is correct and bounded by beam depth since the
  last panel (fewer than 16 rows), so it is noted for the performance hunt only.
- `KeyValues::step_table` builds with `Isa::new(Level::Scalar).expect("scalar")`. That is the one
  production site where a `Scalar` ISA is minted inside a vector run, for the scalar layout. It is a
  layout choice wearing an ISA, which is another argument for 1.7 (separate layout from instruction
  set).
- `Matrix::from_f32` on vector ISAs makes a zero-filled `Buffer` and fills it with a strided
  scatter that never vectorizes. That is only at load, so it is noted only.
- The module doc in `kernels/mod.rs` ("for any `Isa` the result must not depend on the number of
  threads") is the crate's strongest invariant, and it is tested (`the_threads_do_not_change_a_bit`
  in several places). It is not tested across `target-cpu` builds (11.1), where FMA contraction
  inside the "Avx" kernel would break the AVX bits between a native build and a Sandy Bridge build,
  though not between thread counts.
