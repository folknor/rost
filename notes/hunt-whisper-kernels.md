# Design reconnaissance: whisper kernels

Scope: `crates/roest-whisper/src/kernels/` (mod, isa, simd, vector, vector/decoder, vector/flash,
scalar, gemm, products, attention, window, matrix, q5_0, buffer, key_values, tests) and
`crates/roest-whisper/src/pool.rs`, `pool/region.rs`. Callers that matter here: `decoder.rs`,
`beams.rs`, `encoder.rs`, `model.rs`, `loader.rs`, `decoding/head.rs`, `rost-bench/src/kernel.rs`.

Read from code only. Nothing here was run.

## Headline

The kernel layer has one big unnamed axis: **which kernel family and which memory layout**. Today
`Isa` carries all of it. `Isa::level() == Level::Scalar` is used in about a dozen places to choose
(a) which code runs, (b) how a `Matrix` is laid out, (c) how a `KeyValues` is laid out (1 lane or
16), and (d) whether a model-level fast path (`decoder.rs` `fused`) is allowed. Each site makes
that choice on its own, and the data layouts (enum variants in `Weights`, `Data`, `PartData`,
`Lines`) repeat it. The two answers are kept in step only by `unreachable!()` arms, a dozen or
more of them. Avx and Avx2 share every layout. They differ only in instructions. So the real
seam is "scalar layout vs vector layout", plus a separate "which vector instruction set". The
code does not have that seam yet.

The second big finding is that `KeyValues` is one type for three or four jobs: the encoder window
cache, the cross-attention audio cache (may be bf16), the decoder text prefix and its 16-row
"panels" (always f32, vector layout), and beam step tables (always scalar layout, even on AVX2).
Each job's limits are enforced at runtime by `unreachable!` or `assert!`. The cache's physical
layout (keys `[width][lanes]`, then values `[lanes][padded]`, per head, per chunk) is re-derived
by hand in at least six places.

If I were rewriting, I would do the following:

1. Split `Isa` into a *layout/backend* choice made once (`Backend::Scalar | Backend::Vector(VectorIsa)`)
   and a `VectorIsa` proof type that the `entry!` dispatch accepts. A scalar `Isa` could then never
   reach `vector::*`.
2. Make layout a type parameter or a separate type: `Matrix` would become `RowMatrix` / `PanelMatrix`
   (or `Matrix<L: Layout>`), and the cache family would become `KeyValues<L, F>`. Or, better, the
   cache would be split by role (see section 3).
3. Put the cache's index arithmetic in one `Layout` value that every writer and reader goes
   through, including the vector kernels.
4. Move `window.rs` and the model-shaped half of `mod.rs` (`feed_forward`, `add_attention`,
   `project`, `convolve`, `Window`, `Inputs::audio`) out of `kernels` into a layer that sits
   between `model` and `kernels`. Today `kernels` imports `crate::model`.

## 1. Axes that should be types

### 1.1 `Isa` doubles as backend, layout tag and instruction proof

- `isa.rs`: `Isa(Level)` is documented as "proof that this CPU has the instructions". It is also
  used as a layout tag.
  - `Matrix::from_f32` and `from_q5_0` choose `Weights::F32`/`Q5_0` vs `F32Panels`/`Q5_0Panels` by `isa.level() == Scalar`.
  - `KeyValues::with_format`: `lanes = if Scalar {1} else {LINE}`.
  - `KeyValues::step_table` builds a scalar-layout cache with `Isa::new(Level::Scalar).expect("scalar")`.
    It is not asking the CPU anything. It wants "lanes = 1". `Branches::check` then asserts
    `current.isa().level() == Level::Scalar` to mean "this is a row table".
  - `vector::entry!` falls through to `Avx::new(isa).expect("vector instructions")`. Every
    `vector::*` function is therefore a runtime panic if it is handed a scalar `Isa`, and the
    type allows that. Callers outside the module do it: `decoding/head.rs` calls
    `relative`/`accumulate` with an `Isa`. `window.rs` `Inputs::normalize` calls
    `vector::layer_norm` and `vector::quantize` and relies on `takes_blocks` implying non-scalar.
- Proposal:
  - `enum Backend { Scalar, Vector(VectorIsa) }`, chosen once in `Compute`.
  - `VectorIsa` can only be built for Avx and up, and it is the only argument `entry!` functions
    take. `Avx::new` / `Avx2::new` take `VectorIsa`, so the `expect` goes away.
  - Layout comes from `Backend`, not `Level`.
  - `step_table` asks for `Layout::Rows` explicitly. It no longer mints a fake scalar `Isa`.
- Bench (`rost-bench/src/kernel.rs`) maps its own `IsaLevel` enum to `Level`, and `main.rs` maps
  `Level` to strings. That is a third copy of the level names. `Level` should own `Display` and
  `FromStr` (or `clap::ValueEnum` behind a feature).

### 1.2 Cache format and role as runtime facts

- `Format::{F32, Bf16}` is a runtime field of `Shape`. Several places assume a format and
  `unreachable!` otherwise:
  - `append_row`: "text caches use f32"
  - `flash_body`: "encoder self-attention uses f32"
  - `score_panels` and `sum_panels`: `let Lines::Floats(data) = panel.lines() else unreachable!()`
  - `KeyValues::row`: "one position per chunk is kept in floats"
  - `copy_from`: format-mismatch arm
- In the scalar layout, Bf16 is stored as rounded `f32` (`Data::Floats`). In the vector layout it is
  stored as `Data::Halves`. Format and layout together pick the storage, and that choice is made
  in `with_format` (`format == Bf16 && lanes == LINE`). `write_head` reads it again with
  `self.format == F32` plus a `lanes == 1` sub-branch, and its comment says "Only the scalar layout
  keeps rounded values as floats".
- Proposal: a type per role (see section 3.2), each holding only the storage it can have. If one type
  is kept, `KeyValues<S: Storage>` with `S = F32Lines | Bf16Lines | F32Rows` makes the
  `unreachable!` arms type errors.

### 1.3 Naming collision: two 16-bit float formats

- `buffer::Half`, `to_half` and `from_half` are **bfloat16** (upper 16 bits of an f32).
- `q5_0::f16_to_f32` and `Simd::scales` are **IEEE binary16**.
- `Simd::load_half` loads bf16, and `Simd::scales` widens binary16. A reader can easily confuse the
  two "half"s. Rename to `Bf16`/`Bf16Line`/`to_bf16`, and `F16` for the q5_0 scale. Better still,
  give both newtypes (`Bf16(u16)`, `F16(u16)`) so that a q5_0 scale cannot be passed to
  `from_half`, or the reverse.

### 1.4 usize soup: positions, lanes, lines, chunks, floats, blocks

Several index spaces share `usize`, and some functions take one where a sibling takes another:

- `window::Inputs::blocks(len)` takes a **float count** and divides it by `BLOCK`.
  `buffer::with_inputs(len)` takes a **block count**. The names are near-identical and the units
  differ.
- `KeyValues` internals mix positions, chunks (`position / lanes`), lines (`/ LINE`), floats
  (`shape.chunk()`), and `Half` words (`chunk() / LINE`, but `chunk().div_ceil(LINE)` in `parts`).
  The same quantity is spelled `chunk() / LINE` in `grow`, `store_window` and `copy_from`, and
  `chunk().div_ceil(LINE)` in `parts`. For the vector layout they are equal because `chunk()` is a
  multiple of 16, but the two spellings make a reader wonder.
- `width` means four things in this scope: per-head width (`KeyValues::width`, the `Gemm::audio`
  `width`, `Batch::width`), row width (`Rows::width`), output width (`Gemm::write`), and the tile
  width in `pool`. `stride` means "blocks per row" in `gemm.rs` (`cols / BLOCK`), "values between
  rows" in `Rows`, and "lines between segments" in `vector::Panel`. `per_row` is the same thing as
  `gemm.rs` `stride`.
- `KeyValues::new(isa, heads, state, capacity)`, `Rows::new(data, count, width, stride)`, and
  `vector::integer_products(inputs, stride, skip, groups, sums)` each take three or four bare `usize`
  that can be swapped without a compile error.
- Proposal:
  - A small set of newtypes inside the kernel layer: `Positions`, `Blocks` (q5_0 blocks of 32),
    `Lines` (16-float lines). Put conversions on them.
  - A `CacheShape` builder (`heads`, `head_width`, `capacity` as named fields).
  - `Rows` keeps its constructor but gains `Rows::strided { count, width, stride }` with named fields.

### 1.5 `Run` and `Seen` are public plain structs with runtime validation

- `Run { source, queries, seen }` has `pub` fields, so anyone can build an invalid one.
  `Compute::check_runs` validates it on every `attention` / `add_attention` call: heads agree, the
  `Isa` matches, `most_seen` is in range, and branch `check`.
- `Seen::Causal { before }` saturates on overflow "so that it is refused", which is a validity
  check carried inside arithmetic.
- Proposal: build `Run`s through constructors on the cache (`cache.all()`, `cache.causal(before,
  queries)`, `branches.run(...)`) that return already-checked values. `check_runs` then shrinks to
  the cross-run invariant (equal heads).

### 1.6 Epilogue and input format

- `gemm::Input::{Floats, Blocks}` and `takes_blocks(layer)` have to agree. `Gemm::new` asserts it
  both ways, `Gemm::write` `unreachable!`s on `Blocks` under scalar, and `Gemm::strip` has a `_ =>
  unreachable!` arm. The input format is a property of the *consumer* matrix (its weight variant).
  If `Matrix` exposed `type Input` (`PanelMatrix<F32>` takes `Rows`, `PanelMatrix<Q5_0>` takes
  `&[InputBlock]`), the pairing would be a type fact.
- `Epilogue::Gelu` for `gelu_blocks` is implied. That path is separate and only exists for q5_0
  consumers. This is fine, but it shows the epilogue and the output format are one axis
  ("what the next consumer wants") split over two mechanisms.

### 1.7 Failures as prose

- `Matrix::from_f32` and `from_q5_0` return `Error::Model(String)` for wrong sizes, non-whole
  blocks and non-finite scales. The loader is the caller and it could branch on these (a
  corrupt file vs an unsupported shape). A typed `MatrixError { Shape { rows, cols, len },
  PartialBlock { cols }, NonFiniteScale { block } }` costs little. The non-finite case could also
  say *which* block.
- `Pool::new` returns a typed `Error::Threads { requested, worker, source }`. Good.
- Everything else here is a panic by design (programmer errors).

## 2. Decisions made in more than one place

### 2.1 "Scalar kernels or vector kernels?" (the big one)

- Question: which implementation runs, and which layout does the data have?
- Sites answering it from `isa.level()`:
  - `Compute::product`
  - `Compute::attend`
  - `Compute::layer_norm` (inside the per-row closure)
  - `Isa::gelu`, `Isa::softmax`, `Isa::log_sum_exp`
  - `Gemm::write`
  - `Gemm::audio` (also checks `width % STRIP`)
  - `window::Inputs::attend`
  - `Matrix::from_f32`, `Matrix::from_q5_0`
  - `KeyValues::with_format`
  - `decoder.rs` `fused`
- Sites answering it from the data variant, with `unreachable!` for the other answer:
  - `scalar::linear`
  - `products::prepared`
  - `Gemm::strip`
  - `KeyValues::row`
  - `append_row`
- `takes_blocks` answers it from the variant too: false under scalar, because scalar uses
  `Weights::Q5_0`, not `Q5_0Panels`. `window.rs` relies on that to call `vector::*` safely. If
  anyone ever gave the scalar backend a panel matrix, the `expect` in `entry!` would fire.
- They agree today. Nothing but `unreachable!` and `assert_eq!(weight.isa(), self.isa)` catches
  drift.
- Owner: `Compute` holds a `Backend`, and data types are generic over (or specific to) the
  backend's layout. A backend trait `Kernels` with `ScalarKernels` and `VectorKernels<S: Simd>`
  impls would also replace the `if Scalar { scalar::x } else { vector::x }` pattern in `mod.rs`.

### 2.2 The key/value cache layout

- Question: where do the key `k` and the value `v` of position `p`, head `h` live?
- Sites that compute it independently:
  - `Shape::write_head` (float layout, both lane counts)
  - `Part::write`, `Halves` branch: keys at `part[..width]` indexed by lane, values at
    `width + lane * padded / LINE`
  - `AudioHead::write`: re-derives offsets as `(col + i) * LINE + lane` and `(LINE + lane) * width + col`.
    This uses `width` where the layout says `padded`, which is correct only because the caller
    guarantees `width % 32 == 0`. A comment says so, but there is no assert in `AudioHead`.
  - `KeyValues::copy_from`: both branches split keys and values by hand
  - `KeyValues::row` (scalar)
  - `KeyValues::line`
  - `vector::sum_values`: `source.line(head, at) + source.width() + strip`, which is the vector
    kernels knowing that keys take `width` lines before the values
  - `decoder::causal_values`: `+ source.width() + lane * step + strip`
  - `decoder::sum_panels`: `panel.line(head, 0) + panel.width() + lo * step + strip`
  - the test helper `read`
- None disagree today. Changing the layout (for example, interleaving K and V per chunk, or
  padding keys) means editing all of them, and only the `AudioHead` one has a hidden precondition.
- Owner: a `Layout` value (today's `Shape`, made public in the crate) with `key_line(h, p_chunk,
  dim)`, `value_line(h, p, strip)` and `value_float(h, p, col)`. Every writer and every vector reader
  calls it. `AudioHead` should hold a `Shape` and call it rather than carry `width` alone.

### 2.3 Attention split into pieces

- Question: is a query's history split, into how many pieces, and how are the pieces merged?
- Sites:
  - `attention.rs` `PIECES = 3` and `WHOLE = 256`
  - `partition(seen)` (per query, `seen > WHOLE`)
  - `compute()`: `pieces = any(run.seen(0) > WHOLE) ? PIECES : 1`
  - `Batch::finish`: `run.seen(0) > WHOLE` chooses merge or copy
  - `vector::decoder::merge_body`: **hard-codes three parts** (`a, b, c = parts[0], parts[stride],
    parts[2*stride]`, three ratios)
- Changing `PIECES` silently breaks `merge_body`. It would read either too few parts or scratch
  past the ones written. Nothing ties the two.
- A smaller hazard: `merge_body` assumes all three pieces were written. `Batch::part` `continue`s
  when `start >= seen`. With `seen > 256` and step ≈ `seen/3` rounded up to 16, piece 2 always
  starts below `seen` (2·step ≤ 2·seen/3 + 32 < seen for seen > 96). It is safe today, but only
  because of that arithmetic. The `WHOLE` threshold is what guarantees it, and nothing says so.
- Owner: one `Split` type in `attention.rs` that computes the pieces' ranges and is passed to the
  merge as a `const N`. Or `merge_body` takes `pieces` and loops. Then assert that every piece
  is non-empty when split.

### 2.4 Attention scale `1/sqrt(head_width)`

- `scalar::attention`, `vector::decoder::attention_in` and `vector::flash::flash_body` each compute
  it. The two vector ones use `queries.width()` after `columns(head * width, width)`, so they
  depend on the caller having already sliced to one head. If a caller passed full-state queries,
  the scale would be wrong and nothing would notice. It is a one-line owner: `KeyValues::attention_scale()`,
  or a field of `Shape`.

### 2.5 Stacked matrix layouts (QKV, audio K/V stacks)

- QKV order `[q; k; v]`, each `state` wide:
  - `model.rs` documents it
  - `Compute::project` uses `from[..state]` for queries and `columns(state, 2 * state)` for keys/values
  - `Window::self_attention` uses `columns(state, 2*state)` and `columns(0, state)`
  - `KeyValues::store` and `Part::write` take "key then value" in one row
- Audio stacks `[layers][K, V][state]`:
  - `model.rs` documents it
  - `Gemm::audio` uses `first = i / heads * 2 * state + i % heads * width`, plus `offset ∈ {0, state}`
  - `Gemm::audio_rows` uses `layer * pair`
  - `Inputs::audio` uses `layers = rows / (2 * state)`
- Owner: a `StackedLinear` / `Qkv` type in the model-kernel boundary that knows its parts and
  hands out `Rows` views (`.queries()`, `.keys_values()`, `.layer(i)`), so no caller does offset
  math.

### 2.6 Two GEMM drivers kept equal by tests

- `products.rs` (decoder: few rows, threads split weight rows) and `gemm.rs` (encoder: whole window,
  task owns a strip for all positions) each drive the same micro-kernels. `gemm.rs`'s header
  promises "Each sum follows the decoder kernel's K order, including across slices". That is a
  cross-file bitwise contract.
- It is held by `window_products_match_row_blocks_bit_for_bit`,
  `single_tile_window_layers_match_the_decoder_operations_bit_for_bit` and
  `stacked_audio_matches_independent_products_bit_for_bit`. These are exactly the "pairwise-agreement
  test" pattern: they catch drift only on the shapes they try.
- Both files define `FLOAT_DEPTH = 256`. They do not have to be equal for bitwise agreement, because
  `float_tile` accumulates in K order regardless of chunking. So the duplication is harmless, but
  it reads as a coupling.
- Inside `products.rs`, `integers` chooses `packed_products` (≤ 5 rows) or unpack +
  `integer_products` by `sums.len()`. That row count comes from `Compute::for_blocks`, which depends
  on the **thread count**. The two paths are bitwise-equal by construction (same scale product,
  same `mul_add` order). `packed_and_scratch_tiles_agree_at_the_integer_limits` holds them in
  step. If they ever drifted, results would depend on thread count. The module docs forbid exactly
  that, and no test runs the same input through both thread counts at the 5/6 row boundary unless
  `products_of_any_shape` happens to.
- Owner: a single "K-loop" abstraction that both drivers call, with the summation order owned
  in one place. The packed path vs the scratch path should be one generic tile, chosen by the
  driver for speed only. One way to do this is to make `integer_tile` take a `WeightSource` trait
  (`Group` or `Packed`) so that both are literally the same code.

### 2.7 Work granularity depends on pool mode, decided by the caller

- `products::linear`: `ranges = if pool.in_region() { threads } else { 4 * threads }`.
  `Compute::for_blocks` uses `2 * threads`. `layer_norm` uses `PRODUCT_BLOCK` and a hard-coded `4 * state`
  chunk. `attention::compute` uses `heads.is_multiple_of(pool.threads())`. Each kernel knows the
  pool's scheduling (static ranges in a region, dynamic otherwise) and picks its own task count.
- Owner: the pool should expose `pool.split(len, quantum) -> chunk size` (or `for_each_split`), which
  knows whether it is in a region. Kernels say only "this many units, multiples of N".

### 2.8 Activation quantization rule

- `Matrix` documents it (`max|x| / 127`, `SMALLEST_ACTIVATION`). `scalar::quantize` and
  `vector::quantize_body` each implement it. `every_kernel_quantizes_activations_alike` holds them
  in step. This is acceptable as reference vs fast, because that is the module's stated design. I
  note it only because the scalar side produces `Block` (i8 + f32 scale) while the vector side
  produces `InputBlock` (with the pair `correction`). The two representations of "a quantized
  activation block" are separate types with no conversion. A test-only `From<InputBlock> for Block`
  would let the agreement test compare the representations directly rather than through products.

### 2.9 q5_0 block decoding

- `q5_0::unpack` (file → i8), `Packed::set_file_block` (file → panel, bit tricks), `Packed::get`
  (panel → Block), `vector::quads` (panel → bytes in registers) and `Simd::scales` vs
  `q5_0::f16_to_f32` (two binary16 decoders). `packed_file_blocks_match_unpack_then_pack_bit_for_bit`
  and `packed_scales_widen_exactly` pin them. They are deliberate (each is a different
  representation), but `f16_to_f32` vs `Simd::scales` is two answers to "what is this scale". The
  non-finite guard in `from_q5_0` (`b[1] & 0x7c == 0x7c`) exists *because* `Simd::scales` is wrong
  for infinities and NaNs. That precondition lives in `matrix.rs`, far from the code that needs it.
  Put it next to `scales`, as a `FiniteF16` newtype that `Packed::scales` holds.

## 3. Structure

### 3.1 `kernels` depends on `model`

`window.rs` imports `crate::model::{FeedForward, SelfAttention, AudioProjection}`, and `mod.rs` has
`feed_forward`, `add_attention`, `project` and `convolve`, which are model-shaped compositions. The
dependency should point the other way: `model` (or an `ops`/`layers` module) composes kernels.
Proposal: keep `kernels` as products, attention, norms, activations, caches and the pool; move
`Window`, `Inputs`, `feed_forward`, `add_attention`, `project`, `convolve` and `decoder_step` to a
`layers` module that both `encoder.rs` and `decoder.rs` use. Name collision note: `kernels::Window`
(encoder scratch) vs `decoding::Window` (an audio window). The former should be renamed
(`EncoderScratch`) when moved.

### 3.2 Split `KeyValues` by role

`key_values.rs` is about 960 lines, and its methods each serve one role:

- encoder self-attention cache: `store_window` (parallel scatter, f32)
- cross-attention audio cache: `audio_heads` / `AudioHead` (bf16 or f32, written once per window by
  `Gemm::audio`), `with_format`
- decoder text prefix: `parts` / `finish` / `Part` (append with the forget-later rule), `copy_from`
- beam machinery: `panel`, `step_table`, `append_row`, `Branches`

All share `Shape`. A shared `Layout` + `Storage` core, with three thin role types (`WindowCache`,
`AudioCache<F>`, `TextCache` + `StepTable`), would let each role drop the methods and variants it
cannot use. It would also move `Branches` (beam-history knowledge) next to `beams.rs`, which is the
only builder.

The `parts()` / `finish()` protocol is a two-call contract. `parts` mutates `len` eagerly (forgets),
and `finish` must be called with a length inside `[len, prepared]`. `store_window` calls
`drop(self.parts(0, count))` only to set `prepared`. A `Write<'_>` guard returned by `begin(first,
count)`, with `.parts()` and `.commit(len)`, would make "forgot to finish" and "finish without parts"
unrepresentable. Today these are the two `should_panic` tests.

### 3.3 `mod.rs` mixes the API surface with dispatch

`Compute` is both "the engine handle" (isa + pool) and the scalar/vector router, and it carries the
model compositions from 3.1. With the `Backend` split from 2.1 the router becomes a trait, and
`mod.rs` is left with `Rows`, `Linear`, `LayerNorm`, `Epilogue` and `Compute` as a thin façade.
`Isa::gelu/softmax/log_sum_exp` as inherent methods on the *proof* type is odd. They belong on the
backend.

`products.rs` has `impl Compute { fn logits }`, an inherent impl of a type from another file, made
for `decoding/head.rs`. Together with `pub(crate) use vector::{accumulate, relative}` and
`with_floats` exported to `decoding/head.rs`, this means the decoding layer reaches into kernel
internals (raw `vector::` entries and the thread-local scratch). That should be a named kernel
operation ("tiled logits with a consumer") on the backend, not three loose helpers.

### 3.4 `gemm.rs` vs `products.rs` vs `attention.rs` vs `vector/flash.rs` vs `vector/decoder.rs`

There are two schedulers for products (`gemm.rs` encoder, `products.rs` decoder) and two for attention
(`window::heads` + `vector::flash` encoder, `attention.rs` + `vector::decoder` decoder). The
scheduler files sit at `kernels/` level, while the attention bodies sit under `vector/`, so
`flash.rs` (a whole online-softmax algorithm) looks like an instruction-level helper. A clearer cut
would be:

- `kernels/simd/` for `Simd` and its x86 impls, plus `entry!`
- `kernels/micro/` for tiles: `float_tile`, `integer_tile`, `quads`, `exp`, `gelu_of`
- `kernels/gemm/{encoder,decoder}.rs`
- `kernels/attention/{encoder (flash), decoder (pieces + merge), scalar}.rs`
- `kernels/scalar.rs` as the reference

Each algorithm would then own its scheduling and its body in one directory. `vector.rs` (731 lines)
is today the bag of every SIMD body.

### 3.5 Tests

`kernels/tests.rs` (about 1100 lines) is one file for every kernel. Its tests fall into three
families:

- scalar-reference agreement
- bitwise driver agreement (2.6)
- thread independence

These map onto the split in 3.4. The thread-independence property ("for any `Isa` the result must
not depend on the number of threads", stated in `mod.rs`) is the crate's strongest invariant, and
it is tested piecemeal (`multiple_tiles_..._across_threads`, `flash_..._thread_independent`). A
single property harness, "run every public `Compute` op at 1, 2, 3, 5 and 7 threads, in and out of a
region, and compare bits", would replace the per-driver pairwise tests with one check of the actual
invariant. That would also cover 2.6's thread-dependent packed/scratch switch.

### 3.6 Pool

`pool.rs` is well-built and self-contained. Structural notes:

- Two schedulers (dynamic `Shared::work` and static `Region::range`) share `Job` and the
  panic-slot logic, but each has its own copy of the "first panic wins, forget the rest" code
  (`Shared::work` and `Region::worker`), and its own `IN_TASK` handling. A shared
  `PanicSlot::record(payload)` would hold that decision once.
- `region()` silently runs `body()` inline when `OWNER` is already set for *any* pool
  (`!OWNER.get().is_null()`). So `region` nested in another pool's region gives no team. That is
  probably intended, but `in_region()` then returns false for the inner pool, and
  `products::linear` picks the `4 * threads` granularity there. Harmless, but surprising.
- `physical_cores` / `linux_cores` / `cpu_list` (procfs topology) are not pool logic. They belong
  with ISA detection in a small `cpu` module. The engine asks "what does this machine have"
  (instructions and cores) in one place.
- `Pool` and `Tile` are `pub`, and `Tile::dense` is `pub(crate)`. The pool is shared with the second
  program only through `Compute`, so it could be `pub(crate)` entirely unless the bench needs it.

## 4. Bugs, hazards and surprises

1. **The crate cannot build off x86_64, despite looking like it can.** `isa.rs` has a
   `#[cfg(not(target_arch = "x86_64"))] fn supported` fallback. But `simd.rs` only defines
   `Avx`/`Avx2` under `cfg(target_arch = "x86_64")`, `vector.rs` imports them unconditionally, and
   `entry!` emits `#[target_feature(enable = "avx...")]`. So any non-x86 target fails to compile.
   Either gate `vector`/`simd` and route everything to scalar, or delete the fallback so it does not
   suggest otherwise. This matters if the second program ever targets ARM.
2. **`merge_body` hard-codes three pieces** (2.3).
3. **`AudioHead::write` uses `width` for the value stride where the layout says `padded`**. It is
   correct only because `Gemm::audio` routes `width % 32 != 0` to `audio_rows`. Add
   `assert_eq!(shape.width, shape.padded)` in `audio_heads`, or use `padded`.
4. **`Avx::add_16` changes instruction (`adds` vs `add`) on `cfg!(target_feature = "avx2")`**. The
   AVX kernel's code therefore depends on the *build's* target CPU. The result is the same only
   because no prefix overflows (the argument is in `quantize_body`). If that argument ever broke,
   AVX results would differ between a `target-cpu=native` build and a generic build, which is the
   kind of difference the `entry!` docs warn is hard to see.
5. **Attention scale from `queries.width()`** in the vector bodies relies on callers slicing to one
   head (2.4).
6. `buffer::reuse` loses the buffer if `task` panics (it is popped and not pushed back). That is
   benign, just a re-allocation, but worth knowing since pool tasks catch panics and continue.
7. `nested_scratch_is_separate_and_aligned` asserts `outer.iter().all(|&x| x < 1.5)` after
   `outer.fill(1.0)`. It checks the inner fill (2.0) did not alias, which is fine. But because
   buffers "hold anything", a test of "separate" passes trivially if the inner one is a fresh
   allocation. It does not exercise the reuse path across two sequential calls.
8. `Branches::len` adds `+ 1` for "the newest table, which the projection is still writing".
   `Branches::row` resolves it via `past.get(i).unwrap_or(current)`. This is a decision about an
   off-by-one that lives in a comment and an `unwrap_or`. A position past `past.len()` that is not
   exactly the newest one would silently read `current` too. An explicit `i == past.len()` check
   with an assert would catch misuse.
9. Three different enums are called `Format` or similar for weights and caches: `kernels::Format`
   (cache f32/bf16), `encoder::reference`'s test `Format` (F32/Q5_0, with `WITH_TOLERANCE`), and
   `engine::WeightFormat`. The cache one should be `CacheFormat`.
