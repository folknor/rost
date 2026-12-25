# Encoder ownership and host assumptions

Static reading at ddb712b. No builds, runs or measurements. Crate names stand for directories under
`crates/`. Bare Rust paths start in `crates/roest-whisper/src`, and `K/` means `kernels/`. Each entry
names its checks or proposed enforcement. Examples of floating point failure below follow from the
operations in the source. They are not observations about the installed models.

## Where to put the decisions

I would replace the loose chain of encoder state, weights, layout checks and caches with a model-bound
encoder plan. Build it once in `Engine::load`, after validating the file and choosing the ISA. It should
own the two convolution geometries, layer shapes and precision transitions, projection groups with their
destination ranges, scratch and cache sizes in bytes, and a selected kernel configuration. Run it against
a leased workspace. Return a completed window borrowing only its valid rows, then publish a completed set
of projections for the decoder. Make the benchmark construct the same checked plans. Keep the independent
arithmetic oracle.

The repository already has useful enforcement. `brokkr.toml` disallows engine dependencies, checks builds
without bench as well as with it, runs rustdoc and supports path, exclusion and code-region text rules.
`clippy.toml` bans exit and ordinary environment lookups. All four package manifests opt into the
workspace lint table. It denies unwraps, several lossy casts, ignored must-use via underscore, and
holding locks across await, among others. None proves synchronous lock duration, checked aggregate
allocation, matching SIMD features, coverage of a projection or uniqueness of a numeric policy. Use text
rules for named entry points and environment reads, const assertions for geometry, signatures for
validity and independent tests for numbers. A global ban on 16 or 32 would conflate unrelated units.

## What can be tuned and what changes the answer

### An inventory for kernel settings

`reference/tunables.md` points at `reference/whisper-tunables.md`. The latter lists mel and pool
scheduling but omits the encoder kernel settings below, the weight and cache choices and the ISA policy.
`K/mod.rs` explains the choice to put sizes by loops but gives no inventory. There is no way to select
another legal tiling for a differential test without editing the implementation. Give the plan a typed
compile-time configuration with production defaults and test instantiations. Generate or check an
inventory against its fields, including units, consumers and which affect rounding. Keep the format and
math constants out of operator configuration. Picking the best values still requires measurements.

### Three different panel widths

`K/simd/mod.rs::LANES` is 8 f32s, `K/buffer.rs::LINE` is twice that, `K/mod.rs::PANEL` aliases LINE and
`K/matrix.rs::GROUP` is LANES. `K/micro/mod.rs` says matrices keep LINE rows side by side. That is true
of float weights, false of the eight-row packed weights. `K/matrix.rs::Panels` describes dimensions with
division even where packers round up. `K/gemm/{encoder,decoder}.rs` use both divisors,
`K/key_values/shape.rs::Layout::lanes` uses 1 or LINE positions, `K/key_values.rs::TextCache::panel`
reserves LINE even for scalar, `beams.rs::{BeamCache::begin,Branches::len,Branches::row}` count PANEL,
`K/attention/decoder.rs::Panels` counts LINE and `token_model/scoring/tiles.rs::WORDS` checks PANEL. Beam
packing is a logical history unit even on scalar. Name the distinct units and derive a common cut
alignment. Assert that both matrix panels divide it and that history indexing and panel capacity agree.
Keep partial panel readback and beam boundary tests. Prose accuracy needs review.

### Alignment and register layout

`K/buffer.rs::{Line,Bf16Line,Lines,Buffer}`, `K/matrix.rs::{Group,Packed}`,
`K/micro/floats.rs::{Unit,float_tile}` and `K/simd/{mod,x86}.rs::{load_line,load_bf16,bf16_words}`
combine two vectors, alignments 64, 32, 32 and 16 bytes, and halves 0 and 1. A bf16 line is 32 bytes, a
float line 64. The Rust alignment guarantees apply irrespective of physical cache lines. A different
cache can split loads or share lines between tasks, costing speed. The repr literals and intrinsic shapes
must be concrete. Existing size, alignment and packed-size assertions cover much of this. Add explicit
equalities for two halves, integer register bytes, half-register scale bytes, group size and bf16
alignment, and derive the alignment test in `K/buffer.rs::nested_scratch_is_separate_and_aligned` from
the aligned type. Give a wider backend its own layout identity unless it reads these very panels.

### The fused output strip

`K/gemm/encoder.rs` fixes STRIP to one 32-value quantization BLOCK.
`VectorGemm::{write,strip,gelu_blocks,audio}`, `gather`, `K/micro/finish.rs::gelu_blocks_body` and
`K/gemm/inputs.rs::gelu` depend on exactly one such block per output tile for fused GELU. `strip` uses
floor division for its starting panel and `gather` ignores any chunk remainder. The existing divisibility
assertion protects LINE and GROUP, but a later 64-wide strip would pass it and break the one-block sink.
Use a block-sized array and a typed aligned start for that sink. Assert equality separately if changing
the ordinary strip. Exercise partial final strips, both weight types and a change of format at
contraction.

### Depth and position reuse

`K/gemm/mod.rs::FLOAT_DEPTH` is 256 columns for both `K/gemm/encoder.rs::floats` and
`K/gemm/decoder.rs::floats`. One panel slice is 16 KiB, a full encoder strip visits two.
`K/gemm/encoder.rs::{BLOCKS,integers}` unpacks 16 blocks across four groups of rows, 18 KiB.
`K/gemm/decoder.rs::{INTEGER_DEPTH,integers}` takes 32 for one group, 9 KiB. Different footprints justify
different depths. `K/gemm/encoder.rs::POSITIONS` is 48 input rows per reuse pass,
`K/gemm/decoder.rs::LINEAR_BLOCK` is independently 48 rows per scheduling block. These need not move
together. The encoder still holds count times STRIP sums, 192000 bytes for 1500 positions per active full
strip, not 48 rows. Document and calculate the complete working sets including activations and sums.
Check nonzero depths and row counts at compile time, and compare bits across legal schedules. A smaller
L1 or less shared cache causes silent slowdown. No static check proves the cache fit or throughput.

### Specialized register counts

`K/micro/floats.rs::{FLOAT_INPUTS,float_tiles}` pairs 6 with a list 1 through 6. `K/simd/x86.rs` sets
INTEGER_INPUTS to 2 for AVX and 4 for AVX2, `K/micro/integers.rs::integer_products_body` lists 1 through
4, and `packed_products_body` pairs PACKED_INPUTS 5 with 1 through 5.
`K/micro/mod.rs::{sized!,in_tiles!}` already check completeness through the maximum. The literal
alternatives specialize const generics. Generate maxima from the lists where identical, preserve the
separate ISA caps. `K/gemm/encoder.rs` checks 48 against both integer types by name and against
FLOAT_INPUTS. Generate these checks with each backend so a new one cannot escape.
`K/attention/decoder.rs::score_keys` directly instantiates 5 for width 64 and `causal_values`
instantiates 1. Include those bypasses in register-budget checks. The 16-register rationale assumes these
x86 kernels and compiler allocation. Check emitted code for spills on generic builds. A register count
alone cannot prove performance.

### Attention tiles and stack storage

`K/attention/encoder.rs::{heads,flash_body}` uses QUERIES 24 and POSITIONS 64. The first changes task
grouping, the second changes arithmetic, including the switch from normalized scores to a running maximum
and unnormalized sums. `K/attention/mod.rs::ATTENTION_BLOCK` independently limits decoder and scalar
batches to 24. `sum_values::TOGETHER` is four LINEs, also 64 today, based on page conflicts in an
eight-way cache. That loop also serves `K/attention/decoder.rs::attention_in`. These equal values have
different jobs. The encoder score array is 6144 bytes plus dots, maxima, totals and temporaries on each
executing thread. A small embedding thread stack can overflow, larger tiles enlarge it. Existing multiple
checks admit zero. Assert positive sizes and a stack byte budget, derive the scratch footprint, and move
variable large storage to the workspace. Test varying query and value batching for identical bits,
separately pin the numerical tile and test its boundaries. Keep the latter independent of worker count,
like decoder PIECES 3 and WHOLE 256.

### Row scheduling

`K/mod.rs::Compute::normalize_rows` gives 4 rows per task above 12, serial through 12, for float and
fused block paths. `Compute::for_blocks` also assumes a minimum of 4 and targets two blocks per thread.
Its comment calls 4 the number kernels take, although register tiles are 6, 2, 4 or up to 5. It is a
scheduling heuristic. It affects scalar window attention through
`K/attention/encoder.rs::window_attention` and `K/attention/mod.rs::attention_blocks`, not vector flash.
`K/mod.rs::PRODUCT_BLOCK` 12 serves `layers/decoder.rs::feed_forward`, not `EncoderScratch`.
`K/scalar.rs::TASK` 256 counts output elements, unrelated to float depth. `K/gemm/encoder.rs::audio_rows`
uses LINE even for scalar, where one cache chunk is one position. Its comment promising one cache chunk
per layer is wrong there. Name and report each scheduling policy separately. Assert positive valid
ranges, test 3/4/5 and 11/12/13 including task counts with an injected scheduler. Cache and scheduling
choices need host measurements.

### Tests tied to today's cutoffs

Tuning can silently remove test coverage.
`K/tests/gemm.rs::{check_products,products_of_any_shape_match_the_scalar_kernels,packed_and_scratch_tiles_agree_at_the_integer_limits,window_products_match_row_blocks_bit_for_bit}`
use 32, 5, 101/1056/69 and other fixed shapes. `K/tests/threads.rs::{products_and_norm,attention}`
assumes 16 rows split into 8 or 4 and 53 queries over 289 positions.
`K/tests/attention.rs::{runs_in_a_block_do_not_change_each_other,flash_matches_scalar_across_tiles}` use
24, 53, 64/65, 128/129, 256, 1500 and 1504.
`layers/tests.rs::{single_tile_window_layers_match_the_decoder_operations_bit_for_bit,layers_across_threads}`
use 63, 17, 273 and 101. `K/key_values/tests.rs` uses 16/17/31/33 for chunk transitions,
`K/matrix.rs::rows_read_back_from_every_layout` 17.
`rost-bench/src/kernel.rs::encoder_attention_crosses_a_tile_boundary` assumes 65. Keep frozen examples,
add generated limit minus one, limit, limit plus one and two-limit cases, assert which branch ran.
`encoder.rs::tests` uses `reference.rs::compute` which selects only the detected best ISA, and
AUDIO_CONTEXT 12 never crosses a flash tile. Run a larger complete oracle case under every supported ISA,
including mixed formats. Lower-level tests already cover much of this separately.

## Instruction selection and host

### Runtime requirements and compiled features

`cpu.rs::{KernelLevel,Isa::new,supported}` checks AVX, SSSE3 and SSE4.1, then additionally AVX2 and FMA.
`K/simd/mod.rs::entry!` spells the first set and just avx2,fma for the second. `K/simd/x86.rs::floats!`
uses SSSE3 byte pair operations on both. The second runtime predicate includes the lower checks. I found
no current unchecked AVX2 dispatch. The strings and predicates can drift. `roest-whisper/README.md` says
AVX alone, `roest-dictation/README.md` describes AVX as sufficient for the speedup and
`cpu.rs::KernelLevel::Avx2` names only the additions. An x86_64 guest with masked SSSE3 or SSE4.1 falls
to scalar automatically or gets UnsupportedLevel when forced. Missing FMA rules out Avx2. Other
architectures including 32-bit x86 get scalar. Define the feature list once in a macro generating the
tested predicates and literal target attributes, with tests over injected feature sets and a text rule
confining both mechanisms. Check human CPU descriptions against the table.

### Proofs at intrinsic calls

`cpu.rs::{Avx,Avx2,VectorIsa}` has private proof constructors and `K/isa.rs` maps the proofs to layouts.
`K/simd/x86.rs::cpu!` nevertheless allows any expression in an unsafe block. Free functions `bf16_words`,
`halves` and `join` take no proof and are safe to call inside that module. Their current callers have
one. Require a sealed common vector proof even on helpers and limit unsafe intrinsics to the backend.
`K/simd/mod.rs::entry!` also relies on inlining the generic call chain, including closures in
`K/micro/integers.rs::quads` and `K/micro/math.rs::layer_norm_body`. An escaped call silently loses
speed. Use a generic-baseline assembly check plus the emulation checks in `reference/whisper-cpu.md` and
`.github/workflows/sandy-bridge.yml`. Text lints alone cannot verify instruction selection.

### Worker CPUs and the build baseline

Selection is once per engine in `engine.rs::Engine::load` or explicitly through
`bench.rs::Compute::with_level`. Proofs travel to every worker. This assumes the same usable features
across all CPUs the process can run on, including after affinity changes. A compiled baseline above the
destination CPU can fault even with scalar requested. `lib.rs`, `cpu.rs`, the engine README and
`reference/whisper-cpu.md` warn about the baseline. `rost-bench/src/{kernel,report}.rs` reports the
algorithm, not the baseline. Record target features and build flags in benchmark provenance and check the
portable build on the oldest target. No Rust type proves future host scheduling. Require a common feature
set in deployment or restrict execution to verified CPUs.

### Enumerating the supported levels

`cpu.rs::{KernelLevel::ALL,KernelLevel::name,Isa::all,Isa::detect,Isa::level}` and
`K/simd/mod.rs::entry!` enumerate the levels separately. Omitting a future variant from ALL could leave
forced support working but automatic selection and tests blind.
`cpu.rs::tests::the_best_level_is_detected`,
`engine/tests.rs::the_requested_level_is_checked_before_opening_the_model` and
`rost-bench/src/transcribe.rs::counting_is_decoded_again_by_a_clear_margin` assume support is an ordered
prefix. The last spells out just Avx and Avx2 and passes without assertions on scalar after reading the
WAV. Generate the enumeration and test actual membership including masked combinations. Make missing
vector coverage explicit. `K/mod.rs` broadly expects dead_code on non-x86_64, so unrelated unused items
can be hidden there. Narrow that exception to generated vector-only items and check both feature builds
on scalar.

### The CI level expectation

The test in `cpu.rs` locally allows `std::env::var_os("ROST_TEST_KERNEL_LEVEL")`. Missing skips the host
expectation, empty and non-UTF-8 compare unequal and fail. This is one read, with a meaningful
distinction. `.github/workflows/{linux,arm,sandy-bridge,macos,windows}.yml` set it. Linux, ARM and Sandy
Bridge also pass the level separately to `.github/transcribe.sh`, which greps the literal log syntax from
`roest-dictation/src/stt.rs::decoders`. Derive both expectations from one job field, require it in CI and
test missing, empty and unknown values. Check a structured compute record instead of tracing punctuation.
Keep the production engine free of environment reads with the existing lint.

### Linux topology and fallback

`cpu.rs::physical_cores` reads `available_parallelism`, falls back to one on error, then on Linux takes
the lesser of that and distinct raw sibling strings for `/proc/self/status` Cpus_allowed_list using
`/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list`. Missing files, invalid masks or a
single unreadable sibling silently drop all topology information. Empty identical sibling files count as
one, equivalent lists formatted differently count separately. `cpu_list` accepts descending ranges as
empty and eagerly expands ranges without a bound. Process leader affinity can differ from the calling
thread. `cpu.rs::tests::cpu_lists_parse` independently expects a successful host query. This can
oversubscribe or underuse cores, especially with constrained affinity, quotas or unlike cores.
`engine.rs::EngineOptions` permits explicit threads, `roest-dictation/src/stt.rs` always uses defaults
and logs only the count and level. Inject the topology reader and quota, normalize and validate lists
with bounded expansion, report the source and fallback reason through the engine and test partial,
malformed, restricted and absent topology. The real optimal count cannot be linted.

## Encoded shape, state and publication

### Audio units and the context ceiling

`lib.rs` owns 16000 samples/s, 160 samples/frame, two frames/position and 30 seconds via
WINDOW_POSITIONS. `units.rs::{Frames,Positions,ContextLength}` consumes them, `mel.rs::BATCH_FRAMES` and
`roest/src/transcribe/policy.rs::LONGEST_CLIP` derive their limits. `roest/src/audio.rs` independently
needs 16000 when the engine dependency is disabled. Its conditional const equality is the correct
mechanical bridge. `lib.rs::FRAMES_PER_SECOND` and `units.rs::FRAME_MILLIS` both truncate divisions.
Assert exact divisions, including an integral number of positions per full window.
`model.rs::Dims::validate` permits audio context up to 65536, `loader/file.rs::check_contexts` requires
exactly 1500 after vocabulary validation, `encoder.rs::encode` infers the ceiling again from positional
weights. Those checks serve different layers. Represent a validated loaded context by the single
full-window type, keep a smaller synthetic model constructor for tests. Keep independent timestamp checks
in `vocab.rs`, `token_model/scoring/tests.rs`, `loader/tests.rs::{Sample::new,check_norwegian_model}` and
the full-window fixtures in `model.rs`, `engine/windows.rs`, `engine/tests.rs`,
`token_model/scoring/tiles.rs` and `K/tests/attention.rs`. Assert their 1500/3000 contract explicitly.

### Convolution support and padding

`model.rs::CONV_KERNEL`, `loader.rs::{Weights::convolution,frames_first}` and `encoder.rs::encode` share
width 3. `between_zeros` independently adds two and splits one row off each side. The first stride is one
bin row, the second is FRAMES_PER_POSITION times state. With 2P frames, the second convolution ends on
frame 2P-1, so its trailing zero row is never read. A wider kernel would exceed the padding, a narrower
one would shift the alignment. Express width, left and right support and stride together and derive the
allocation and row views, or assert kernel 3 and stride 2. Keep `mel.rs::MelSection::copy_to` silence
distinct from true zero padding. `reference.rs::{Tiny::new,Tiny::encode,convolve}`,
`loader/tests.rs::{Sample::new,convolutions_get_whole_frames,check}` and
`K/tests/gemm.rs::window_products_match_row_blocks_bit_for_bit` intentionally spell out the independent
geometry. Add first/last impulse and decreasing-length reuse tests.

### Mel filter dimensions

The input contract also repeats `FFT_SIZE / 2 + 1` in `mel.rs::FREQUENCIES` and
`loader/file.rs::read_mel_filters`, checked again by `mel/filters.rs::MelFilters::new`.
`mel/fft.rs::HALF` and `mel.rs::LEAD` both use half the window for different purposes. Derive frequency
count once, check even FFT size, retain 201 as an independent file fixture in
`loader/tests.rs::{Sample::new,unusable_files_say_what_is_wrong,damaged_lengths_allocate_nothing}`.

### A completed window has no model identity

`encoder.rs::{EncoderState,encode,finish,context}` carries nullable length, separately writable rows and
a private capacity. `engine/pass.rs::{Workspace,Engine::stream,Pass::pair}` relies on re-encoding before
decoder creation. `decoder.rs::{Decoder::new,next_window}` requires the same model but `finish` checks
only lengths. A different model with the same state width can silently use the wrong rows. There is no
public Engine route to substitute a model today. `decoder/tests.rs::audio` actually fabricates the fields
separately, leaving context zero. The max with encoded length in `context()` is redundant after any
successful production encode and hides this fixture exception. After cancellation the old capacity or
partially computed rows can remain. Replace the optional readiness flag and max fallback with a returned
window tied to its plan, plus a checked test constructor. Make `finish` consume that proof. Compile-fail
tests for unready state, model identity tests like `engine.rs::checked_options`, and existing
cancellation/reuse tests enforce this.

### Reconstructing the shape at every stage

`encoder.rs::{encode,finish}` reconstruct shapes from conv2 output rows, position table length, decoder
norm gain, decoder layer count and audio norm. `layers/encoder.rs::{audio,self_attention,feed_forward}`
derive state again from each norm, hidden from expansion, row count via division.
`K/gemm/inputs.rs::{normalize,shared,attend,gelu}` do the same from norm, queries, source and
contraction. `model.rs::{Dims,EncoderWeights,DecoderWeights,AudioProjection,FeedForward}` and
`loader.rs::Weights` have the actual dimensions. Decoder heads can differ from audio heads, as
`reference.rs` deliberately demonstrates. Pass checked shapes including the correct side's head count
through the plan. Validate all widths and bias lengths once. Test same-state/different-head models and
invalid adjacent layers. In particular `Inputs::normalize` checks multiples before checking nonzero
state, and `Compute::layer_norm` and `micro/math.rs::layer_norm_body` validate gain/bias separately while
`scalar.rs::layer_norm` just zips.

### Stack order and destination order

`K/stacked.rs::{Qkv,Kv}` owns widths and offsets but
`loader.rs::Weights::{self_attention,audio,projections}` separately orders query, key, value and decides
key has no bias by string comparison in one case and boolean in the other.
`model.rs::{SelfAttention,AudioProjection}`, `layers/{encoder,decoder}.rs`,
`K/key_values.rs::Shape::scatter`, `K/gemm/encoder.rs::{audio_rows,VectorGemm::audio}` and
`K/key_values/audio.rs::Write::split_heads` depend on the same order. Flat head task i means layer i /
heads and head i % heads only because the producer visits caches then heads. A swap can keep every size
correct. Generate tensor names, bias requirements, checked widths and destinations from projection roles.
Yield explicit layer/head coordinates with each destination. Preserve independent checks in
`K/stacked.rs::tests`, `reference.rs::{Attention::packed,Tiny::new}`,
`loader/tests.rs::{check_self_attention,check_linear,stacks_stop_at_changes_of_cross_attention_format,check_norwegian_model}`
and `layers/tests.rs::stacked_audio_matches_independent_products_bit_for_bit`. Use distinguishable
sentinels for each role and layer.

### Expansion and key/value widths

`model.rs::Dims::hidden` defines four times state. `reference.rs::Hidden::new`,
`loader/tests.rs::Sample::new` and `rost-bench/src/kernel.rs::{HIDDEN,feed_forward_encoder}` repeat it.
The benchmark also writes twice state independently in `attention_audio`, `attention_audio_layers` and
`cache` but uses Qkv for `attention_encoder`. Keep the oracle and fixed historic benchmark geometry
independent of changing production defaults. Give the benchmark dimensions one hidden and KV method,
assert its frozen shapes in a case contract test and require new case names on change. `layers/tests.rs`
deliberately uses other legal hidden widths, so four is a model constraint, not a kernel constraint.

### A subview can escape its logical rows

`K/rows.rs::Rows::strided` checks addressability with checked arithmetic, important to the unsafe pointer
walk in `K/micro/floats.rs::float_tile`. `Rows::slice` checks only first and backing storage. A one-row
slice of a ten-row matrix can be sliced back to ten starting at zero. `columns` does respect its logical
parent. This can expose other positions within initialized storage, not an out-of-allocation read. Check
count against parent count minus first. Test nested dense, overlapping and shortened views. `Rows::dense`
accepts divisibility of an empty slice then fails the nonempty assertion in strided. Make the nonempty
contract explicit.

### Quantized subviews lose their column bounds

`K/gemm/mod.rs::BlockRows::{new,starting_at,row_start}` uses the remaining flat slice as both storage and
metadata. Starting at column k drops k elements from the front but leaves row stride unchanged.
`K/gemm/encoder.rs::{BlockWeights::with,integers,VectorGemm::audio}` and `K/gemm/decoder.rs::integers`
recover counts by division on complete views only. `K/micro/integers.rs::integer_tile` then limits a row
by group length. A shifted view would undercount using that division, and a long request can reach the
next row. Store count and remaining columns, hand out bounded row ranges and reject invalid subviews.
Test a final one-block slice after multiple K tiles.

### Commit does not prove coverage

`K/key_values.rs::Cache::{begin,store}` and `Write::commit` structurally hide a suffix on unwind.
`WindowCache::store` and
`K/key_values/audio.rs::{AudioCache::store,write_heads,Write::split_heads,AudioHead::write}` still rely
on a callback writing every column in every position. An empty project callback commits the entire
length, including previously initialized data. `Head::put` silently truncates strided float or rounded
writes via zip, while contiguous floats and bf16 use indexing. `Head::write` takes a bool and a raw
column without checking the head width, and `TextCache::append_row` trusts the step table geometry.
`VectorGemm::audio` picks shape from caches[0] and checks only layer count at this point. Current
`EncoderState::finish` checks or rebuilds all caches first. Make the destination drive enumeration of
exact K/V ranges, accept a complete strip result per range and validate write widths before begin. Use
poison, missing, duplicate, wrong-head and unwind tests. No data race observed.

### Partial publication across layers

Publication differs across paths. `AudioCache::write_heads` commits all layers of one stack after the
pool returns. `K/gemm/encoder.rs::audio_rows` commits chunk by chunk per layer.
`layers/encoder.rs::audio` commits one stack before the next. An interrupted write can leave some caches
updated and others old, even though individual writes have guards. `decoder.rs::next_window` consumes the
decoder and `engine.rs::run` drops a panicking workspace, shielding current callers. `engine/pass.rs`
explicitly depends on replacing everything on reuse. Use one generation or finished projection set across
both paths, publish only after final cancellation check. Inject failure after a chunk, head and stack and
compare the following shorter window against fresh storage.

### Logical length and physical storage

`K/key_values/shape.rs::{Shape,Elements,Slot}` encodes rows and panels in one shape. `row`, `chunk_line`,
`key_lines` and `Elements::lines` depend on debug-only layout or divisibility checks.
`K/key_values.rs::{WindowCache::lines,TextCache::lines,Source::floats}` and
`K/key_values/audio.rs::source` return the full high-water storage. `K/attention/encoder.rs::flash_body`
and `K/attention/decoder.rs::attention_in` rebase the data then pass local positions to absolute-looking
offsets. They can read old final panel keys and depend on clipping before normalization and value
multiplication. The NaN poison test `K/tests/attention.rs::flash_matches_scalar_across_tiles` is
valuable. Return a bounded row or panel view with a valid last-lane count and tile-local indices. Extend
poison tests to shrinking direct and mixed audio projections in both formats, including reuse after
error.

### Impossible storage combinations

`K/key_values/audio.rs::{Compute::audio_cache,AudioCache::fits,AudioCache::source,AudioCache::store,Write::split_heads}`
independently maps format, layout and storage. Rounded is only created for scalar. `split_heads` requires
panels yet groups Rounded with Floats and would bypass rounding if ever reached. This arm is impossible
under current constructors. Encode the three valid combinations in a single enum that also owns layout,
precision and conversion. Remove the impossible combination by type.
`K/key_values.rs::{WindowCache::fits,TextCache::fits}` and `AudioCache::fits` also choose >= for
window/audio and equality for text. Preserve that real capacity distinction using reserve versus semantic
context types. Test larger reused caches, transitions between formats and scalar/vector mismatches.

### Run construction and compatibility checks

`K/key_values/{run.rs::WindowCache::all,audio.rs::AudioCache::all}` duplicate nonempty checks and Run
construction. `TextCache::run` constructs another version. `K/attention/mod.rs::check_runs` checks
counts, heads and state but omits layout. `K/attention/encoder.rs::heads` asserts acceptance, while
scalar `Run::rows` and vector `K/attention/decoder.rs::attention_body` panic later. `WindowCache::store`
accepts any Compute for scheduling. `K/matrix.rs::Compute::bind` separately panics on incompatible
weights. Bind to a validated layout once, sharing vector layouts deliberately. Centralize run
construction. Keep `K/tests.rs::vector_levels_can_share_weights_and_caches`, add negative and positive
window/audio combinations. Zero-query runs are deliberately supported by
`K/key_values/tests.rs::runs_can_be_cut_anywhere`, so restrict `Run::most_seen` to nonempty sliced runs.

### Repeated product and bias scheduling

`K/gemm/encoder.rs::{VectorGemm::strip,floats,integers,gather}` and
`K/gemm/decoder.rs::{Finish::panel,floats,integers}` independently map the first column to a panel, clip
the last bias, zero sums, advance K and apply the epilogue.
`K/matrix.rs::{matrix_f32,matrix_q5_0,Matrix::read_row}` repeats the addressing in both directions. Keep
the different scheduling loops but give packed matrices checked panel ranges and one bias view. Enforce
with typed offsets and `K/tests/gemm.rs::window_products_match_row_blocks_bit_for_bit`. Add no-bias cases
and an independent reference for partial panels. `K/micro/integers.rs::unpack_body` zips source and
destination without a length check, so a short source leaves reused groups stale. Require exact lengths
there and in `K/scalar.rs::dot`, whose independent chunk and tail zips can silently truncate mismatched
rows. Test mismatched internal calls separately.

### Lazy quantization across stacks

`K/gemm/inputs.rs::Shared` uses a boolean and the current contents of two retained arrays for lazy
materialization. `Inputs::gelu` panics as unreachable if handed a scalar expansion and a vector block
consumer. `layers/encoder.rs` supplies the same compute today. The `audio` comment about quantizing at
most once holds for vector Shared, but scalar q5_0 uses `K/scalar.rs::ScalarProduct::linear` to quantize
every chunk for every quantized stack. `K/gemm/encoder.rs::Consumer::Floats` conflates scalar quantized
and float storage. Represent producer and consumer pairings in the plan and scope a lazy block view to
the current normalized rows. Count conversions under alternating formats, including scalar. Reuse scalar
blocks where profitable or qualify the promise.

## Numeric contracts and error paths

### File blocks, packed panels and masks

`K/q5_0.rs::{BLOCK,BLOCK_BYTES,F16::scale,unpack,dequantize}` specifies 32 weights, 22 bytes, two scale
bytes, four high bytes and 16 nibble bytes. `K/matrix.rs::Packed::{set_file_block,get,set}` spells out
the same offsets with destructuring, 4-byte quads, paired rows of nibbles and masks.
`K/micro/integers.rs::{quads,unpack_body,packed_tile,integer_tile}` reverses four pairs with masks 0x0f
and 0x10. `K/gemm/mod.rs::InputBlock`, `K/matrix.rs::{Packed,Group}`, `K/simd/mod.rs::Simd` and
`K/simd/x86.rs::{to_bytes,bytes,store_bytes,repeat}` repeat 4, 8, 16 and 32 in array shapes, shifts and
store offsets. Derive file bytes from field sizes, expose a borrowed block split once, and give a quad
and register payload named types. Keep specialized immediate masks and independent file decoding where
needed. Existing Packed size and BLOCK == 4 * LANES checks, `K/q5_0.rs::bits_go_to_the_right_weights`,
`K/matrix.rs::packed_file_blocks_match_unpack_then_pack_bit_for_bit`, `rows_read_back_from_every_layout`
and `K/tests/gemm.rs` compare several routes. Add one-hot tests for all five bits of every lane through
both vector products.
`loader/tests.rs::{Tensor::new,Tensor::values,quantized_blocks_are_read_as_ggml_writes_them,unusable_files_say_what_is_wrong}`
should keep independent wire literals 32/22/offsets. The hand-built block there and `K/q5_0.rs` are
useful independent fixtures.

### Two validation paths for the same weights

`loader/file.rs::{TensorType::bytes,ModelFile::take,half,check_finite}` checks alignment, byte lengths
and scales by widening each half. `K/matrix.rs::{Compute::matrix_q5_0,check}` repeats the shape
arithmetic and scans scales again by exponent mask. `loader.rs::Weights::matrix` concatenates the checked
bytes and expects success. Its F32 expansion calls `K/q5_0.rs::dequantize` which asserts lengths but by
itself accepts nonfinite scales. `Compute::matrix_f32` accepts nonfinite weights that
`loader/file.rs::floats` refuses. File checks need tensor context and the separate bench API needs
validation, but they can use one checked block view with a stacking operation. Return the first bad block
and tensor offset through `error.rs::ModelError::NonFiniteTensor`. Currently that error keeps the tensor
only while `MatrixError::NonFiniteScale` knows the block. `MatrixError::Shape` also loses whether length
counts bytes or floats. Test identical refusals for direct and file paths, including a bad second tensor,
and distinguish any intentionally unchecked synthetic constructor.

### Binary16 conversion and denormals

`K/q5_0.rs::{F16::is_finite,From<F16> for f32}` uses the binary16 exponent mask, 10 fraction bits, biases
15 and 127, shift 13 and 2^-24. `K/simd/x86.rs::floats!::load_f16_scales` independently uses shift 3,
mask 0x0fff_ffff and 239 << 23. This second widening only works for finite scales.
`K/tests/gemm.rs::packed_scales_widen_exactly` walks finite half encodings in steps of 8 and skips 0x7c00
patterns. `K/matrix.rs::nonfinite_scales_are_refused_in_every_layout` covers three invalid values. Use a
finite-scale newtype at packing, derive bias conversions where possible and test all encodings against
independent categories. Retain the specialized vector sequence for CPUs without F16C. The vector path
multiplies an intermediate f32 subnormal for half subnormals. A host embedding with denormals treated as
zero can lose weights. State the required floating point environment and check a known subnormal at
integration startup where foreign code participates.

### Bfloat16 layout and overflow

`K/buffer.rs::{Bf16,Bf16Line::set,get}` stores even-rounded upper halves in opposite halves of one word,
with 0x7fff, low retained bit, quiet bit 0x0040 and shifts by 16.
`K/simd/x86.rs::{bf16_words,Avx::load_bf16,Avx2::load_bf16}` duplicates word order, high mask and shift.
`K/key_values/tests.rs::bf16_rounds_to_nearest_even_and_preserves_nan` pins slots 3 and 11 and explicitly
expects f32::MAX to become infinity. `K/tests/attention.rs` compares bf16 with rounded f32, using the
same rounding helper. Keep this as a distinct format from binary16. Add independent lane-pattern and
halfway tests through both vector readers, and refuse finite-to-infinite projection conversion or signal
it before publication. `CacheFormat::Bf16` halves panel storage only. `AudioData::Rounded` keeps four
bytes per element on scalar, as the enum documentation acknowledges. Include actual storage bytes in
diagnostics and memory planning.

### Attention scaling and output coverage

`K/key_values/shape.rs::Shape::attention_scale` already owns reciprocal square root of head width for
`K/attention/{encoder.rs::flash_body,decoder.rs::attention_in,scalar.rs::attention}`.
`reference.rs::Attention::run` and `K/tests/attention.rs::attention_gives_each_run_its_own_view` divide
by the square root independently, including a literal 3 for a three-wide test. Keep these independent,
test widths 1, 3, 17 and 64 with nonuniform scores. The precision-loss allowances for head width and norm
length in shape, scalar and micro math rely on model limits that the public bench constructors do not
apply. Check lossless conversion or impose explicit benchmark bounds.

`K/attention/encoder.rs::heads` takes a separate per_head even though the output shape is fixed by the
sink. It pads its table with empty destinations and iterates `chunks_exact_mut` without checking a
remainder. `window_attention` checks the float length and `K/gemm/inputs.rs::Inputs::attend` computes the
quantized one separately, gating fusion on head_width being a multiple of BLOCK. A mistaken short buffer
can leave an empty destination or skipped tail. Make each sink declare its width and require exact output
coverage at the common entry. Test both fused and fallback paths with a partial final query block.

### Activation scale and rounding

`K/scalar.rs::quantize` and `K/micro/integers.rs::quantize_body` each spell 127 / largest and largest /
127, threshold comparison and zero policy. `K/matrix.rs::Matrix` documents the order, SMALLEST_ACTIVATION
1e-30 and LARGEST_ACTIVATION 1e25. The latter is compiled only for tests or bench and never limits
production. `K/simd/x86.rs::to_bytes` relies on ambient round-to-nearest for cvtps, `scalar::quantize`
explicitly rounds ties even, while `Simd::round` explicitly requests nearest for exp.
`K/scalar.rs::quantize` silently drops a partial block, vector rejects it.
`K/gemm/mod.rs::Blocks::covering` checks the normal call path. Share the checked block type, scale pair
and ceiling derived from i8::MAX, pin the operation order and require the standard Rust floating
environment on all participating threads. Check the environment in a host integration test, never
silently change a caller's mode. `K/tests/gemm.rs::every_kernel_quantizes_activations_alike` already
compares ties, threshold, both scales and corrections. Add both adjacent representable floats at each
boundary.

### Integer range proof

`K/q5_0.rs::unpack`, `K/matrix.rs::Packed::{get,set}`,
`K/micro/integers.rs::{quantize_body,quads,integer_tile,packed_tile}`, `K/scalar.rs::dot_block` and
`K/simd/x86.rs::{to_bytes,dot_pairs,add_16,widen}` share the signed offset 16, unsigned max 31 and
activation bound 127. The shift by four in the correction and pair arrangement are part of the numerical
proof. The per-lane bound is 32512 and the pair bound 7874. AVX uses saturating addition, AVX2 wrapping.
They agree only within the proof. Const-assert the bounds, including the exact f32 integer conversion,
and keep adversarial order, sign, pair and packed/unpacked tests in
`K/tests/gemm.rs::{packed_and_scratch_tiles_agree_at_the_integer_limits,every_kernel_quantizes_activations_alike}`.
The integer kernels separately apply the same scale product and accumulation order. Share that operation
or require bit equality for identical ISA and different packing paths.

### An upper limit without a column bound

`K/matrix.rs::LARGEST_ACTIVATION` claims no overflow whatever the weights. This holds for a single block
and the intended model widths, not arbitrary `bench::Compute::linear` widths. With a scale of 65504, all
weights -16 and activations -1e25, one 32-value block contributes about 3.35e32. A little over a million
such blocks in one row exceed f32::MAX. The shape checks allow that row on a sufficiently large host.
State the supported width alongside the activation bound, prove their combined worst-case product at
compile time for model dimensions, and use a checked analytical bound or explicit numeric error for
arbitrary bench inputs. The limit test in `K/tests/gemm.rs` tests quantization only.

### Nonfinite values can disappear

Invalid arithmetic can disappear. `loader/file.rs` checks finite weights but a finite large dot can
overflow. `K/scalar.rs::quantize` reduces abs with max ignoring NaNs and an all-NaN block becomes zero.
In `K/micro/integers.rs::quantize_body` a NaN in the first vector can be overwritten by later zero maxima
via x86 max, also taking the zero path. A nonzero block can instead reach `to_bytes` with invalid input.
This violates its documented precondition and defeats the implication in `K/micro/math.rs::exp` that NaNs
reach decoding. A concrete path is an overflowing normalization or GELU feeding
`Inputs::{normalize,gelu,attend,shared}` and a quantized projection.
`token_model/scoring.rs::Groups::normalise` only catches invalid totals that survive to scoring. Errors
then say window/step/row via `error.rs::Error::Scores`, with no encoder layer. Return a numeric error
before lossy conversion, with window, operation, layer, row and block, and check final projections. Test
NaN in every lane, all NaN, infinities, out-of-range finite values and finite overflows through an engine
fixture. Avoid logging the offending speech-derived values.

### Attention overflow at the tile boundary

`K/attention/encoder.rs::flash_body` has two distinct behaviors at 64/65. For width 1, query and keys
zero, values all 1e37, 64 positions normalize first and yield about 1e37. At 65 the vector path sums
unnormalized ones times 1e37 before dividing, overflowing f32. `K/attention/scalar.rs::attention`
normalizes first throughout. Also a first tile consisting entirely of negative infinity followed by a
finite score produces negative infinity minus negative infinity in `micro::powers`, poisoning later
rescaling. The scalar full-row softmax handles that mask.
`K/attention/decoder.rs::{attention_in,merge_body}` has the same empty-piece risk for split scores.
Encoder keys are normally unmasked, so this second case requires exceptional scores. Use a numerically
bounded accumulator or refuse unsupported ranges. Represent a tile with no finite mass explicitly if
masked scores are supported. Test both examples, large jumps in maxima and the 64/65, 256/257 transitions
against f64.

### Exponent handling before masking

`K/micro/math.rs::exp` computes range reduction and `Simd::power_of_two` before masking below -87.
`K/simd/mod.rs` specifies integral exponents -126 through 127, but `K/simd/x86.rs` converts even negative
infinity to integer on ordinary masked tails from `powers` and `add_powers_body`. The result is discarded
under normal masked exceptions. The intrinsic can set invalid-operation status and a trapping foreign
environment can fault. Constrain the input before conversion, preserve NaN propagation and mask using the
original input. Both AVX implementations also duplicate exponent bias 127 and shift 23. Tie those to
binary32 definitions, keep the independent -87 test in
`K/tests/math.rs::exponentials_are_right_over_their_whole_range` and add infinities and huge negative
inputs. `K/scalar.rs::{softmax,log_sum_exp,gelu}` use host exp/ln with no such cutoff. Expect numerical
differences across backends and platforms, never infer cross-host bit identity from thread invariance.

### Two maximum and power reductions

`K/micro/math.rs::{highest_body,scale_scores}` use opposite max operand orders. Only highest preserves a
prior finite maximum across a NaN in the same lane. `powers` and `add_powers_body` separately implement
exponent accumulation, `K/log_sum.rs::VectorIsa::log_sum` and `micro::total` separately add lanes, and
`K/scalar.rs::{softmax,log_sum_exp}` independently handle the scalar reductions. `log_sum_unit`
deliberately avoids the all-negative-infinity case for log sum. Keep the distinct domains explicit and
share max and power primitives with an optional output sink. Test invalid scores in each lane for
attention as well as `K/tests/math.rs::a_log_sum_with_an_invalid_score_is_not_a_number`. `K/log_sum.rs`
requires max to be an upper bound but checks only part alignment. Provide a bound from the reduction
itself or debug-check it.

### Normalization and reduction order

`K/mod.rs::LayerNorm::EPSILON` 1e-5 is already shared by `K/scalar.rs::layer_norm` and
`K/micro/math.rs::layer_norm_body`. `reference.rs::normalize` repeats it in f64 as an oracle.
`roest/src/wake/classifier.rs` has an independent model epsilon, which should remain independent. Add a
near-zero variance fixture sensitive to epsilon. `K/micro/math.rs::{layer_norm_body,total_of_four}`
spells four accumulators in chunk length, two arrays and tree reduction. `K/scalar.rs::dot` spells eight
in both chunkings and its array. These are rounding choices. Name each locally and type the reduction
tree, separately from SIMD width. Test cancellation-heavy sums and signed zero.
`K/scalar.rs::ScalarProduct::linear` adds positive zero when bias is absent while
`K/micro/finish.rs::finish_body` skips that addition. This can change signed zero, though the kernels
already allow rounding differences.

### GELU accuracy and oracle limits

`K/mod.rs::Isa::gelu` and `bench.rs::Compute::gelu` say exact GELU. The erf form is the intended model,
but `K/scalar.rs::{ERF,ERF_P,gelu}` and `K/micro/math.rs::gelu_of` use an approximation with different
polynomial evaluation orders, plus the vector Cephes approximation and cutoff. The coefficients are
already shared and attribution is in `roest-whisper/THIRD-PARTY-NOTICES.md`. Distinguish formula from
accuracy. Keep `reference.rs::gelu` independent, extend `K/tests/math.rs::gelu_matches_known_values` with
dense f64 error checks near zero and the tails. `reference.rs::assert_close` divides by the largest
absolute expected value, so even a correct all-zero result fails with 0/0. Add an absolute floor and test
zero tables. `reference.rs::Attention::run` exponentiates raw scores, so stabilize that oracle before
relying on it for extreme cases.

## Resources, failures and visibility

### Allocation limits for weights

`model.rs::Dims::validate` caps dimensions independently, including state 16384 and up to 256 layers per
side. `loader/file.rs::TensorType::bytes` and `K/matrix.rs::check` check individual source sizes.
`loader.rs::Weights::{matrix,projections,convolution}` materializes all parts, concatenates or widens and
then packs. `K/matrix.rs::matrix_f32` rounds rows up before multiplying, `matrix_q5_0` pads groups,
`K/key_values/shape.rs::{Shape::new,size}` checks element arithmetic but panics and does not test
allocated bytes against isize or a budget. `K/buffer.rs::{zeros,reserved,grow,reuse}` and
`K/key_values/audio.rs::{audio_cache,initialize}` allocate infallibly. Even one layer at the allowed
width has a `4 * 16384 * 16384` float expansion, 4 GiB. A checked record may still expand beyond the host
address space, especially on a 32-bit scalar build. A large valid or sparse file can provoke a capacity
panic, allocator abort or OS kill instead of a model refusal. Plan checked padded bytes for live and peak
staging, use fallible reservation and a caller-supplied memory ceiling before building, and pack
incrementally. Unit-test budgets and 32-bit layout arithmetic with synthetic dimensions without
allocating. No check guarantees resident memory under host overcommit.

### Workspace sizing and reservation

`encoder.rs::{between_zeros,encode,finish}`, `layers/encoder.rs::{self_attention,feed_forward}`,
`K/gemm/inputs.rs::{floats,blocks,normalize,attend,gelu}`,
`K/gemm/encoder.rs::{audio_rows,strip,integers}`, `K/attention/encoder.rs::heads` and
`K/key_values/audio.rs::split_heads` separately multiply positions, widths, layers or heads and reserve
scratch. `EncoderState` reserves for the full model even for fitted windows, with one self cache and
`decoder.rs::Storage::cross` one audio cache per text layer. Small f32 panel audio alone reserves
`1504 * 768 * 2 * 12 * 4 = 110886912` bytes per stream. `engine/pass.rs::Pass::pair` can keep two.
`K/buffer.rs::reserved` says unused pages cost nothing. No initialization is guaranteed by the code, but
zero physical cost is allocator and OS dependent, and virtual space is consumed. Include all these sizes
in the plan, expose the estimate by component and test fitted versus full, padded narrow heads and paired
recovery. `K/key_values/tests.rs::only_chunks_that_were_written_are_initialized` measures logical length,
not physical memory.

### Ownership of reusable memory

`engine.rs::Engine::run` takes and replaces one spare under a short mutex and drops the displaced
workspace outside the lock. It does not hold that mutex across inference. The spare limit does not limit
simultaneous active workspaces. `engine/tests.rs::overlapping_calls_can_both_return_their_workspace` even
exercises reentry from Cancel. `K/buffer.rs::{LINES,INPUTS,GROUPS,reuse}` additionally retains high-water
vectors by OS thread and nesting depth, including on long-lived caller threads after an engine is
dropped. `Inputs` retains floats and blocks simultaneously, and `Buffer::grow` never shrinks. Fixed model
and bounded callers do not imply a per-window leak. Unbounded concurrent or nested requests have no
aggregate limit. Use plan-owned scratch leases, a retained byte cap and fallible admission for concurrent
work. Never wait on a lease while reentering from cancellation. Test concurrent, nested, unwinding and
large-to-small uses. The current TLS pop drops its RefCell borrow before work and an unwind drops that
buffer, which are sound properties to retain.

### Unbounded clip retention

Windowing bounds the encoder but not its upstream inputs. `engine/clip.rs::GrowingClip::append` keeps all
samples, `mel.rs::{Input::new,log_mel}` allocates the whole spectrogram before the first window,
`engine.rs::{transcribe,preview,transcribe_range}` and `engine/first_window.rs::run` use clip-sized work.
A streaming caller that never rolls over grows without bound. The engine README growing example appends
and requests the entire clip on every chunk, despite the warning in `engine/clip.rs`. Provide a bounded
rolling API or a caller-defined maximum with explicit refusal and an example using it. Check long
synthetic streams and checked sample-to-bin arithmetic. Preserve whole-clip normalization semantics when
changing storage.

### Cancellation granularity and warmup

`cancel.rs` promises a check at least per encoder layer. `encoder.rs::encode` checks before the
convolutions and at each layer start. No check splits the convolutions, self-attention and feed-forward
within a layer, or precedes publishing length after the last layer. `decoder.rs::Decoder::new` can
prepare beam storage before `EncoderState::finish` checks again. `finish` brackets the entire stacked
projection, including all mixed stacks in `layers/encoder.rs::audio`. On scalar or a large model a stale
preview can occupy the worker through this whole operation. The current documented frequency is met.
Introduce explicit bounded checkpoints between stages and batches on the calling thread. Test with the
existing counter injection in `encoder.rs::a_cancelled_window_is_no_window` and
`engine/tests.rs::the_caller_can_stop_it_at_any_point`, asserting the last completed stage, not just
counts. `engine/first_window.rs` intentionally fixes never-cancel for timing.
`roest-dictation/src/stt.rs::decoders` fixes it for warmup too and says it tries previews, but only runs
final options. Test the actual warmup paths and pass shutdown through if startup must be interruptible.

### Public benchmark panics

The normal API provides checked `ContextLength`, prepared options and loader-validated dimensions. The
overlong-window panic test in `encoder.rs` is for a tiny private model. I found no way for a normal
Engine caller to hand `encode` mismatched bins or a 1501-position context. The optional public `bench.rs`
surface is different. `K/rows.rs::{dense,row}`, `K/stacked.rs::Qkv::{new,width}`,
`K/matrix.rs::{bind,read_row}`, `K/mod.rs::layer_norm`,
`layers/encoder.rs::EncoderScratch::feed_forward`,
`K/key_values.rs::{Cache::new,begin,WindowCache::store,TextCache::store}`,
`K/key_values/audio.rs::{all,store}`, `K/key_values/run.rs::causal`,
`K/attention/{mod.rs::attention_blocks,encoder.rs::window_attention}` and `K/gemm/decoder.rs::linear`
accept raw conflicting dimensions, empty caches, invalid ranges or incompatible layouts and assert. Bench
clients can trigger panics, including in worker callbacks. Move validation to checked constructors
returning a shared shape/layout error with expected and actual dimensions, or expose only prepared
benchmark operations. Test negative inputs through the public feature. Keep internal assertions for
broken proofs.

### Recovery loses the failure cause

`engine/pass.rs::Pass::{window,pair}` hands a Result to `engine/recovery.rs::Split::settle`. Every error
except cancellation becomes `report.rs::Recovery::DecodeFailed`, discarding the reason.
`TranscriptionReport::work` reports a failure count only. This will also swallow newly introduced encoder
failures unless classified. Keep the original text for an optional retry, attach bounded structured
failure metadata to the window and propagate fatal resource and model failures. Test a failed half,
cancellation and future error variants with an exhaustive match.

### Operator diagnostics

No direct printing, process termination, entropy, wall clock, filesystem writes, locale, timezone or
home-directory lookup in the encoder arithmetic.
`roest-dictation/src/stt.rs::{decoders,log,log_failures}` is the relevant operator channel. It logs
kernel and thread count at info, prints the whole `WindowReport` by Debug at debug, shows retry errors
inline at warn and final failures with id and piece at warn. Recovery failures are buried in Debug
without the cause. The report has no encoded length, projection precision or selected fallback path. Keep
the library quiet. Expose bounded compute and window fields through the existing reports, and emit
consistent structured failure fields including operation and retry disposition. Test captured events and
forbid print macros or a logging dependency in engine production paths. Whether the wording is actionable
needs human review.

### Speech data in Debug output

`WindowReport` currently contains no text.
`report.rs::{TranscriptionReport,Transcript,Segment,WindowSegment}` derive Debug including text.
`encoder.rs::{EncoderState,Audio}`, `layers/encoder.rs::EncoderScratch`, `K/gemm/inputs.rs::Inputs`,
`K/gemm/mod.rs::InputBlock`, `K/rows.rs::Rows`, `K/buffer.rs::{Buffer,Line,Bf16Line}`,
`K/key_values.rs::{Cache,WindowCache,TextCache,StepTable,Source}`,
`K/key_values/audio.rs::{AudioCache,AudioData}`, `K/key_values/run.rs::Run`, `decoder.rs::Storage` and
`mel.rs::{Mel,MelSection}` can dump speech-derived data including stale positions and scratch.
`K/mod.rs::{Linear,LayerNorm}` and `K/matrix.rs::{Matrix,Weights,Plain,Panels,Block,Group,Packed}` can
also generate huge dumps of weights. These are exposure paths if formatted, not evidence of production
transcript logging. Use size-only Debug implementations and explicit allowlisted log fields. Test with
synthetic markers and bound formatted lengths after long-to-short reuse. A text rule can guard derives
and Debug logging at these sites. Memory erasure on release is a separate retention decision that tests
cannot prove across all allocator copies.

### An unbounded queue after transcription

Following failures downstream, `roest-dictation/src/output.rs::{spawn,typist}` drains into an unbounded
channel of finished personal text. It announces queued before sending and ignores a disconnected receiver
with `.ok()`. A slow typist accumulates text outside the driver's update budget, a panicked one loses
later outputs and is reported only at join. Bound queued bytes, define the full/disconnected disposition,
report success only after acceptance, and propagate worker failure. Test stalled and dropped receivers
without logging contents.

## Benchmarks, fixtures and writes

### Model test writes into build output

`engine/tests.rs::load` constructs `CARGO_MANIFEST_DIR/../../target/whisper-{pid}-{ThreadId:?}.bin`,
creates the directory, overwrites a predictable name and removes it only on reaching the cleanup line.
This assumes the workspace layout, writable checkout, stable thread Debug and unique process namespace.
It disregards a redirected build directory. A panic leaves a file and an existing name is overwritten.
Cargo owns target. Use the existing `loader.rs::read` or `ModelFile::open` with a Cursor over
`loader/tests.rs::sample_model` for repeated tests. For the public path integration test use a test-owned
exclusive directory under ignored project `data/tests/roest-whisper/` with create-new and a drop guard.
Test collisions and unwind cleanup. A path-scoped text rule can forbid reaching into target.
`loader/tests.rs::a_file_that_cannot_be_read_is_not_a_bad_model` also assumes a named missing entry in
the manifest directory. Supply a missing child inside the owned fixture directory.

### CI transcription output

`.github/transcribe.sh` writes fixed `target/transcription.txt` and `target/transcription-log.txt`, cats
both and greps them. Linux, ARM and Sandy Bridge workflows invoke it. Concurrent invocations in one
checkout collide. The current recording is public. Keep any future personal input out of this output
channel. Use a CI-step-owned unique directory under project `data/ci/transcribe/` with an exit trap, or
capture the two streams without writing build output. Check for forbidden target writes and test two
concurrent synthetic runs. The Sandy Bridge workflow's separate compiler control uses runner-owned
scratch.

### Fixture locations and host packages

`loader/tests.rs::check_norwegian_model` and the small, medium and large ignored tests resolve
`../../models/stt/nb-whisper-{size}-q5_0.bin` at compile-time manifest depth.
`rost-bench/src/transcribe.rs::counting_is_decoded_again_by_a_clear_margin` repeats the small path and
assumes `brokkr.d/speech/counting.wav`. Absent files fail when selected. `config.toml`,
`brokkr.d/bench.toml`, `brokkr.d/bench_tests/{encode,transcribe}.lua` and
`.github/actions/download/action.yml` independently spell the small deployment location.
`roest-dictation/README.md` gives installation names. These are separately deployed config, fixed
benchmark inputs and test fixtures. Keep explicit production model paths and benchmark inputs, add a
shared test-only directory resolver with specified missing/empty/non-UTF-8 behavior and extend the
existing brokkr fixture path rule beyond ONNX. Check names against the download action and fixture table.
`.cargo/config.toml` defaults BLAS_INCLUDE_DIRS to a Debian x86_64 location, so building the full
benchmark package elsewhere may fail even for pure Rust kernel cases. Separate the whisper.cpp adapter
into an optional target and check the kernel-only build without native dependencies.

### Engine defaults and benchmark parsing

`engine.rs::EngineOptions` defaults derive from `loader.rs::WeightFormat::AsStored` and
`K/key_values/audio.rs::CacheFormat::F32`. `rost-bench/src/cli.rs::{Weights,Cache}`,
`brokkr.d/bench.toml` and `rost-bench/src/score/run.rs` duplicate names or defaults.
`rost-bench/src/{encode,engine/rost}.rs` independently construct the same options, `transcribe.rs`
resolves optional flags, `brokkr.d/encode.lua` forwards them.
`rost-bench/src/cli.rs::bench_toml_offers_exactly_the_values_the_commands_take` checks static choices,
necessary because brokkr offers them before building.
`benchmark_defaults_follow_the_transcription_policy` checks beam, margin and fallback but misses engine
weight and cache defaults. Lua argv tests pin literal defaults. Add parsed-default equality tests against
EngineOptions including score, one Rust builder and a schema test of what actually reached the engine.

### Which weights the encode benchmark measures

`loader.rs::{build,Weights::decoder,Weights::audio}` puts the final encoder projection under
decoder_weights. `model.rs::AudioProjection` documents it and
`loader/tests.rs::each_side_has_its_own_weight_format` pins it. `engine/first_window.rs::run`,
`rost-bench/src/encode.rs`, `brokkr.d/bench.toml` and `reference/whisper-omissions.md` include that
projection in encoding time. Thus encoder-weights=f32 on a q5_0 file can still time a quantized
projection. Neither that harness nor `rost-bench/src/engine/rost.rs` sets decoder_weights.
`rost-bench/src/report.rs::Encode` omits both weights and cache, `Transcribe` includes cache only. Name
the projection policy explicitly and record all resolved precisions. Test a q5_0 fixture under both
flags. `Weights::audio` groups by file key kind even under forced F32, so mixed source groups stay split
after expansion. `Weights::matrix` also rejects mixed quantized and float parts in one QKV or KV even
when all would be expanded. Document the refusal in the public load contract or stack by effective format
after validation. Add mixed-file tests under both policies.

### Historical names and routes

`cpu.rs::KernelLevel::name` provides lowercase names to `rost-bench/src/kernel.rs::{level,run}`,
`rost-bench/src/report.rs::compute`, `error.rs` and the application. `rost-bench/src/report.rs::build`
maintains a separate capitalized spelling and historical rost-whisper label. Keep that versioned
serialization independent for old records, pin each mapping with snapshot tests. `brokkr.d/bench.toml`
and `rost-bench/src/kernel.rs::Kernel` retain attention-encoder through decoder attention beside
attention-encoder-v2 through window attention. Expand also uses decoder linear. They are still selectable
and intentionally measure different work. Mark historical cases in listings and test the route.
`every_kernel_runs_and_gives_the_same_on_more_threads` in kernel.rs runs only six named cases. Add a
small-shape route test over all variants or rename the test.

### Repeated generators and fixtures

`rost-bench/src/kernel.rs::{random,noise}`, `K/tests.rs::noise`, `reference.rs::Random` and
`mel/tests.rs::noise` implement the same xorshift shifts 13,17,5 and signed high-word scaling by 32768,
with a fixed initial seed in mel. `K/tests/gemm.rs::quantized_products_are_close_to_exact_ones` and
`kernel.rs::q5_0` independently use half 0x2c00. `K/tests.rs::quantized` deliberately varies scales and
`reference.rs::Plain::new` uses 0x2400. Preserve independent expected outputs and frozen benchmark
streams. Share a deterministic test/bench-only generator or pin common prefix bits with a known-answer
test. `reference.rs::bits`, `K/tests.rs::bits` and `K/matrix.rs::tests::bits` also duplicate the same bit
extraction and can use one test helper. No production random source is required.

### What the cancellation fixture proves

`engine/tests.rs::the_caller_can_stop_it_at_any_point` explains the lower bound of six stops as three
windows with at least two layers each. `loader/tests.rs::{Sample::new,sample_model}` supplies one encoder
and one decoder layer, two across both stages. Checks also happen at mel, stream and decoder boundaries,
so the total cannot establish encoder coverage. `encoder.rs::a_cancelled_window_is_no_window` similarly
counts an initial check alongside layer checks. Use an instrumented checkpoint sequence and assert a
visit to each intended boundary. The two stop-at-index loops could share a helper with a finite expected
checkpoint bound.

### Timing, storage and measurement checks

`rost-bench/src/encode.rs` grows two time vectors with passes up to NonZeroU32, the mel callback can
allocate inside the timed pass. `brokkr.d/encode.lua` checks only pass_us length,
`brokkr.d/bench_tests/encode.lua` checks a missing mel field but no mismatched lengths. Validate a
bounded measurement plan, reserve fallibly before timing and test both lengths and each mel duration
against its pass. `rost-bench/src/kernel.rs::feed_forward_encoder` warms scratch outside timing, while
`attention_encoder` warms cache data but leaves first attention scratch allocation inside `repeat`.
Record cold versus warm semantics per case. The count multiplier and threads_used in `Kernel::team`
describe allocated team size, not measured parallel occupancy, as `brokkr.d/bench.toml` explains. Check
the benchmark contract mechanically. Throughput still needs measurement.

### Unused and test-only paths

`bench.rs` reexports `loader::load` and opaque `model::Model` for stage measurements. The workspace
benchmark calls `Engine::load` or `FirstWindow` and imports individual kernels. I found no workspace
load-only benchmark client. The loader function itself still serves tests. `decoder.rs::next_window` has
a production call from new and direct continuation coverage in `decoder/tests.rs`, while `engine/pass.rs`
starts new each time. `layers/encoder.rs::convolve` supports quantized synthetic convolutions used by
`reference.rs::Tiny`, but `loader.rs::Weights::convolution` always takes floats. These are candidates to
narrow or move to test-only adapters, alongside the context fallback and impossible Rounded branch above.
Keep proof via a compile test of the actual benchmark consumer and the no-bench sweep. Public
reachability and installed model populations cannot be disproved by a repository search. In particular
scalar, AVX, mixed stacks, unaligned heads, bf16, decoder_weights and `Matrix::read_row` are not
established dead. The last is used in `decoder/activations.rs` for embeddings.
