# Decoder step ownership and host assumptions

Static reading only. No builds, tests or benchmarks run. Paths below start at
`crates/roest-whisper/src/` unless rooted elsewhere. Names identify functions and types so the report
survives line movement. Cases described as internal require a new caller or a change to an existing one.
The public engine, the optional public benchmark API and private test seams have different exposure.

I would replace the parallel arrays and mutable protocol around a pass with three owners. A loaded
decoder owns checked geometry, layout and vocabulary. A pass owns the participating streams, cache
transitions, row ranges and score requests. A scored batch owns the association between each result and
its storage. Keep independent arithmetic implementations where they buy something, with the same
observable contract tested across them. The main risk is losing the correspondence between rows while
each individual slice remains valid.

The workspace already denies many Clippy mistakes including unwrap, discarded must-use results and
several casts. It permits indexing, assertions, expect in many functions, synchronous locks around
callbacks, infallible allocation and derived Debug. The disallowed methods cover exit and environment
reads. Brokkr's dependency rule rules out adding a helper crate to the engine. Its code-region text
rules and the with/without-bench sweeps can police boundaries and dead code, but numerical equivalence,
ownership of an index and schedule independence need types and tests. Enforcement below is proposed
unless explicitly described as existing.

## What constitutes a pass

* **Four ways to start one operation.** In `decoder.rs`, TokenModel::prefill and prefill_batch
  independently check, clear scores, reset and pass Some(want) with empty requests. TokenModel::step and
  step_batch independently check lengths, clear, begin and pass None with requests. advance/forward
  accept both independent arguments and infer mode repeatedly. Prefill depends on an empty request slice
  evading the length assertion in `token_model/scoring/tiles.rs` Tiles::score via find_map. A future
  fused prefill would distribute by tokens.len() in the fused branch and by want.len() in the ordinary
  branch. Even today any all-Raw request count passes Tiles::score itself. Encode Prefill { prompt,
  positions } and Continue { rows } as alternatives with one validation and dispatch path. Make
  single-stream calls use it too. Test empty, repeated and permuted positions, including a pair with
  fewer or more requested positions than tokens.

* **The prompt score layout is another protocol.** `decoding.rs` decode_one and `decoding/batch.rs`
  decode_pair spell the last prompt position then prompt.start. Session::new takes row 0 as first choice
  and 1 as no-speech, Session::verify skips row 1 via accepted + 1, and Session::next resumes at 0.
  English-only timed prompts in `vocab.rs` transcription_prompt can make both positions identical. Both
  projections still run. Give PromptTokens in `decoding/plan.rs` a projection plan with named indices,
  deduplicate coincident positions and test English-only, multilingual, user prompt and draft cases.
  Preserve the distinct diagnostic roles even if storage is shared.

* **A row has several independent addresses.** `token_model.rs` Step has separate parents and tokens.
  `decoding/search.rs` Attempt::pick appends and truncates each, updates Attempt::row and live, then
  Attempt::selections reconstructs requests later. `decoding/batch.rs` Session::selections and
  decode_pair concatenate in model order. `decoding.rs` decode_one collects separately. `decoder.rs`
  step_batch checks only the global request sum. `decoder/activations.rs` forward, self_attention and
  cross_attention separately flatten, filter and partition. Decoder::forward counts again, computes
  prompt indices using inputs[0].len(), distributes and commits. Same-length swaps are silent, even
  between windows with different timestamp limits. Submit a continuation record containing parent, token
  and selection, with a checked row range per stream. Use one iterator over these ranges for
  projections, runs and results. Test deliberately distinct progress, raw and ranked rows, unequal
  lengths and both stream orders.

* **An idle stream changes on success, differently by path.** step_batch skips checking and opening
  empty steps, even ones with stray parents. In forward the fused loop clears every output list, but
  only resizes raw storage for rows it copies. The ordinary loop clears every secondary logits vector,
  resizes every output list to its count (zero for idle) and uses the first stream's logits for the
  entire batch even if it is idle. Thus an idle stream loses its prior scores either way, with different
  data retained. On failure before distribution an idle stream can still have its old rows. decode_pair
  never consults a finished stream again, so this is observable internally, not evidence of a wrong
  transcript. Remove finished streams from the batch or explicitly invalidate all results at one
  boundary. Require an Idle variant with no parents. Test score visibility after success, cancellation
  and unwind on either side.

* **Empty and heterogeneous batches are representable.** advance indexes models[0], Streams::collect
  expects a live stream, Rows::dense/strided in `kernels/rows.rs` reject zero rows. decode_pair alone
  guards the all-finished case. Activations::forward divides by text.beams() even for an empty input. It
  asserts pointer equality of weights only after opening caches. The first Compute supplies all products
  and reductions for tiles, while Decoder::reductions supplies each Session with its own ISA. AVX and
  AVX2 share layout but differ in arithmetic. `engine/pass.rs` Pass::pair constructs both from one
  engine today. Give the batch one model and compute, require a nonempty active set, and validate before
  disturbing any storage. Test zero active rows and incompatible kernels. An array of one or two is
  enough for current production callers.

* **Sizes re-derived from tensors.** `model.rs` Dims and `loader.rs` decoder, decoder_layer,
  self_attention, projections, feed_forward and layer_norm define the dimensions. `engine.rs`
  prepare_options uses dims.text_context. Decoder::new recovers it by positions.len() / norm.gain.len(),
  reads layer count and heads, and forward and vocab_size separately read embedding.weight.rows().
  `encoder.rs` EncoderState::finish reconstructs the same decoder shape for cross attention. Activations
  and `layers/decoder.rs` recover state from each norm or queries and hidden width from expand. Loader
  checks make these agree in production. Same-width audio of a different model still passes finish.
  Attach one validated shape and model identity to weights and encoded window, use a typed position
  table with exact rows and a vocabulary tied to the embedding. Test mismatched same-width models,
  truncated rows and unequal audio/text head counts. Keep the independent small reference in
  `reference.rs`.

* **Step versus prefill inferred by division.** Activations::forward computes tokens.len() /
  text.beams() for position modulo, Decoder::forward repeats it for commit, BeamCache::layer chooses
  causal versus branching from paths[0], and commit enforces one added position only on the branching
  path. There is no exact division check. Current callers provide either one beam with all prompt tokens
  or one token per child. A one-beam begin can accept several positions internally. Make the cache
  transition supply the position iterator, expected number of writes and increment. Test that a single
  continuation cannot publish a prompt-sized write.

* **Capacity has two meanings.** `options.rs` BeamWidth::MAX and FALLBACK_BATCH_CAP both say 8.
  TemperatureLadder::batch_size clamps to the latter. Plan::new takes the larger of that and beam width,
  Session::next uses that larger capacity for retries. Raising just the beam cap can therefore exceed
  the stated fallback cap. Lowering the fallback cap alone has the same problem. `decoding/plan.rs`
  for_model additionally clamps only in tests. `engine/first_window.rs` FirstWindow::run reserves only
  the requested beam, unlike Pass::stream, appropriate for a benchmark stopping before search. Store
  retry width independently of storage capacity or define a single physical path limit. Test
  artificially unequal limits and a long ladder. The ladder itself is caller-sized, validated for
  positive finite values but unlimited in length, so attempt count and runtime have no system ceiling.
  Provide a caller budget if accepting externally configured ladders. Cancel already enables an injected
  deadline.

* **Validation is split across phases.** Decoder::new, Compute::beam_cache and BeamCache::prepare check
  positive width. Decoder::check_step and BeamCache::begin repeat count, live parent and space checks
  with different messages. Only begin checks stepping, after the decoder clears scores. check_tokens and
  Matrix::read_row recheck bounds. Plan::prompt, TokenLimit, decode_one, `decoding/draft.rs` Draft::new
  and check_prompt together protect the last cached position. The last cached token can predict one
  more, correctly reflected in the plan. Have the cache validate and return a transition before mutation
  and use validated token rows. Preserve bad_calls_panic_and_change_nothing and
  after_a_cancel_only_a_new_prompt_works in `decoder/tests.rs`, extend them to a bad second stream.
  These are private programmer errors. PreparedOptions identity and option validation already shield
  normal API users.

## Raw, ranked and sampled scores

* **The choice is described twice.** `decoding/search.rs` Choice::pick_raw and Attempt::selections
  separately map Likeliest to RankRequest and Draw to a raw row. Attempt::pick accepts any
  Scored::Ranked without checking what was requested. `token_model.rs` Scored::raw panics on the
  opposite mismatch. `token_model/scoring.rs` Output and Scored are parallel owned and borrowed enums
  with raw storage out of band in Decoder::scores. A ranked answer for a draw would bypass randomness.
  Derive selection and consumption from one choice, bind answers to requests and test an intentionally
  inconsistent scripted model. Keep rank's allowed raw fallback for scalar execution.

* **Two reductions under a shared rule.** In `token_model/scoring.rs` Rules::restrict calls groups on
  the entire row and re-finds the maximum through Isa::log_sum_exp. Tiles::score uses mask_words and
  extend_best on earlier tiles and takes their maximum from best.first(), groups on the suffix, then
  tiles::finish folds maxima and calls VectorIsa::log_sum over chained slices. Groups::normalise and
  RankRequest::finish already share timestamp competition, ending merge and ordering. The prefix is
  excluded by a flag while the tail is physically masked. The raw path has no separate prefix. The two
  paths currently agree in the supplied parity cases. Give both a common masked-part summary and ordered
  reducer with one finalization step. Test timestamp victory over a strong earlier tile, equality, all
  masks, equal scores across boundaries and greedy versus multiple candidates.

* **The set of projected tokens depends on the whole batch.** Tiles::score uses the first rank's
  end_token to choose last, skips earlier tiles only when all ranks disallow words, and takes the
  maximum Rules::limit or full vocab for Raw. `token_model/scoring/rules.rs` mask_words and mask_suffix
  independently have to mask what a neighbour caused to be computed. The shortcuts reuse allows_words
  and limit, a good existing safeguard. No type ties every Rules::special to product.rows(). A different
  end tile would invalidate offset subtraction, slices or classification. `vocab.rs`
  SpecialTokens::for_vocab_size and `loader/file.rs` check_contexts currently pin three layouts and
  timestamp count. Build the tile ranges from that checked vocabulary, derive pruning and masking from
  one allowed range description and compare a row alone, beside Raw, and beside every Last including
  Closing. Include untimed, short context and earliest past latest.

* **Raw extraction has temporal preconditions.** Tiles::raw loops over all retained tiles, divides
  scores.len() by rows.len() and assumes a complete raw projection in the most recent call. A
  suffix-only call leaves the other tiles stale or empty. All-raw bypass leaves the entire old set.
  Calling raw for a ranked row can expose already masked data. Decoder::forward currently calls only for
  Output::Raw of a successful mixed call. It computes the destination from rows.len() while
  Decoder::scores reconstructs it from row times vocab. Late raw rows leave holes for ranked rows and
  repeated resize can reinitialize large gaps. Return borrowed raw views or a consuming mixed-result
  object with explicit ranges, allowing raw extraction only for present raw rows. Test reused tiles
  across mixed, closing-only, all-raw, then mixed with different counts.

* **Tiling still keeps a full score matrix.** Tiles retains scores for every projected tile and Summary
  per row per tile, including raw requests. finish revisits scores for the denominator.
  Tile::rows.resize_with drops best vectors when width shrinks. Summary carries unused times on word
  tiles and unused best on the suffix. Decoder::forward also keeps ordinary logits, copies secondary
  rows and reassembles mixed raw rows. Session::new copies the first row when fallback is enabled,
  Attempt::pick copies raw again and draw allocates weights. This is bounded for real models. At 16 rows
  and 51,865 tokens one full f32 matrix is about 3.17 MiB. Separate raw output ownership from temporary
  masked scores, store only needed summary fields and reuse a compact row arena. Measure retained
  capacity after alternating workloads. Any streaming replacement must preserve the global maximum and
  lane order, verified bitwise.

* **Log sum has an unchecked input contract.** `kernels/log_sum.rs` VectorIsa::log_sum checks only that
  non-final parts are lane-aligned. It trusts the separately supplied max. Too low violates the domain
  of `kernels/micro/math.rs` exp, too high can lose the entire mass. Isa::log_sum_exp obtains it from
  micro::highest, tiles::finish from summaries, `kernels/scalar.rs` from a fold. log_sum_unit already
  handles all negative infinity versus NaN in both. Couple the maximum to the exact parts, add a debug
  recomputation and test wrong maxima, invalid scores and partition invariance. `kernels/tests/math.rs`
  already tests bad cuts, masked extensions and invalid values. Scalar exp and vector exp with its -87
  cutoff and lane reduction can differ. Preserve distinct implementations and tolerance across ISAs,
  exact equality within one ISA.

* **Large finite scores can overstate confidence.** Finite logits with a large common offset lose the
  log normalizer correction in f32. For two equal logits of 1e9 and the rest masked, ln(2) + 1e9 rounds
  to 1e9. `decoding.rs` probability gives 1 instead of 0.5, and Attempt::pick subtracts an already
  rounded Ranked::total, giving zero log loss. Groups::normalise also compares a rounded timestamp log
  sum to a word maximum. Converting to f64 after the addition cannot restore the correction. Keep a
  shift and a relative log mass through comparison and subtraction. Test shift invariance with tied
  logits and timestamp competition. This is a numerical counterexample, not a claim about measured
  Norwegian models.

* **Nonfinite handling depends on the stage.** `loader/file.rs` check_finite rejects bad stored numbers.
  `kernels/matrix.rs` Matrix documents unspecified q5_0 results beyond LARGEST_ACTIVATION or for NaN,
  but the upper bound exists only under test/bench. `kernels/gemm/mod.rs` InputBlock::with_rows,
  `kernels/micro/integers.rs` quantize_body and `kernels/scalar.rs` quantize do not refuse them. For
  example a scalar all-NaN block folds to largest zero and becomes an all-zero block. Finite weights can
  overflow intermediate products. Later mask_words/mask_suffix overwrite invalid excluded logits,
  whereas no-speech probability checks the whole row. An unmasked NaN or positive infinity reaching
  log_sum is caught. Define which intermediate failures invalidate a row, carry a numerical failure flag
  through products and test finite extreme inputs with scalar, packed and unpacked quantization. Check
  only rows the search actually consumes so unused drafts and speculative retries cannot veto a winner.

* **Error detail disappears.** InvalidScores in scoring/rules.rs unifies empty support, invalid totals
  and failed draws. probability, Groups::normalise and search::draw create it. Session::new, verify,
  next and Attempt::pick map it to `error.rs` Error::Scores with window, depth and row but no operation
  or temperature. Restart rows share index 0. decode_pair's finish order can discard a second error.
  `engine/recovery.rs` Split::settle keeps cancellation and collapses other errors to
  Recovery::DecodeFailed. `report.rs` work counts failures but loses half, cause and fallback work.
  `crates/roest/src/transcribe/filter.rs` filtered forwards Window, `crates/roest-dictation/src/stt.rs`
  log uses Debug for the whole window at debug level, while RetryFailed and final gaps warn. Keep
  optional recovery nonfatal, carry a compact typed reason, half and attempt through WindowReport, and
  emit structured fields for a failed recovery through the existing observer. Test error ordering, cause
  retention and absence of token content. Whether a recovered failure merits a warning needs operator
  judgment.

* **Coverage is split at exactly the interesting seam.** `token_model/scoring/tests.rs` compare uses f32
  zero weights and bias, `token_model/scoring/tiles.rs` tests use f32 with width one. `decoder/tests.rs`
  mixed rows use a tiny f32 vocabulary within one tile. `kernels/tests/threads.rs` products_and_norm
  checks both products across schedules but compares each output with itself across runs.
  `kernels/tests/gemm.rs` checks packed versus scratch limits. `engine/tests.rs`
  paired_windows_match_standalone_with_and_without_retries compares final answers. Add a direct q5_0
  tiled versus raw test with real vocabulary widths, nonzero inputs, mixed streams, 5 and 6 rows, 16
  rows, depth across INTEGER_DEPTH, each supported vector ISA and both region modes. Compare score bits
  as well as ids, since float equality in best and raw assertions misses signed zero.

## Cache, attention and failure boundaries

* **Open, abandoned and empty all look alike.** In `beams.rs`, reset sets live = 1 and stepping = true.
  prepare calls reset, Decoder::new calls next_window which resets again, and either prefill resets
  again. After cancellation a partially written step also has stepping = true. begin and rewind refuse
  it, but layer can still write unvisited layers and len/beams still describe something. Decoder::text
  and text_ref unwrap a persistent Option with expect. Decoder::forward publishes rows before committing
  all caches. A panic during a later commit can leave earlier streams committed and rows visible on
  uncommitted streams. Normal cancellation occurs earlier. Use a borrowed pending pass that owns cache
  writes, validates every layer and stream before publishing any output, and invalidates on drop. A
  ready decoder can hold an initialized cache reference directly. Inject unwind after layer, projection,
  distribution and each validation in a pair. `beams.rs` partial-write tests and decoder cancellation
  tests cover only part of this.

* **A prompt checkpoint is a convention.** TokenModel::rewind promises a prefix of the last prefill.
  BeamCache::rewind checks the current shared prefix in layer zero, which grows during greedy steps and
  common-row promotion. Thus prefill two, append one greedy token, rewind to three succeeds beyond the
  documented checkpoint. Session::verify and next currently pass valid lengths. Make prefill return a
  checkpoint with a generation and allowed extent. Share reset/rewind's path, packed, live and length
  initialization. Test over-rewind, stale checkpoints and rewind after packing.

* **Two coordinate systems in one vector.** BeamCache::begin, layer and commit compute recent depth from
  paths[0].len() - packed, indexing steps with depth - 1. Branches::len, panel and row interpret the
  first packed indices as panel slots and the rest as step slots. begin rotates descriptors, copies
  common rows, deduplicates by parent and swaps paths and next. Reuse leaves unreachable panels, tables
  and paths in place. BeamCache::fits checks layer zero only, sound because construction is uniform.
  Make ancestry and recent slots distinct, keep depth once per generation and expose only live slices.
  Check all layers' lengths and every live path in debug builds. Extend the independent history tests to
  collapse, regrow, prepare with a different width, then repack across several boundaries. The local
  Checked::check in beams.rs hardcodes panels empty and indexes steps for the entire suffix, so it
  cannot be the oracle after packing. `kernels/tests/attention.rs`
  shared_histories_match_independent_caches_bit_for_bit already checks packed results separately.

* **Partial writes are hidden at two levels.** `kernels/key_values.rs` Cache::begin immediately shortens
  visible length and Write::commit publishes one range. BeamCache::layer commits individual
  TextCache::store or StepTable::store before BeamCache::commit checks completeness. A partial branching
  layer even builds a Run from paths[..live][..rows.count()] before the late count check.
  TextCache::append_row reconstructs head offsets and pairs separately from Shape::store/scatter. The
  current private protocol relies on reset on interruption. Bind a layer writer to the expected count
  and source shape, reject incomplete ranges before attention, and reuse a single slot writer. Retain
  the abandonment tests in beams.rs and `kernels/key_values/tests.rs`. For the bench API, document
  truncation on a failed overwrite or validate row width before Cache::begin. Today a wrong-width row
  reaches Kv::split after the old suffix is hidden.

* **Cache capacity is also a policy limit.** TextCache::fits requires equality while WindowCache::fits
  and `kernels/key_values/audio.rs` AudioCache::fits accept excess capacity. Decoder::context_limit uses
  physical prefix capacity, so relaxing equality would allow indexing past positional embeddings. Keep
  distinct logical limit and allocation extent, with a checked fit function. Test a longer then shorter
  context with otherwise identical geometry. Keep text F32 through promotion even when audio is BF16.
  CacheFormat, AudioData and Head::Rounded versus Head::Bf16 intentionally produce equal rounded values
  on different layouts. Scalar uses full float storage, so the memory saving disappears. Existing
  rounded-float and BF16 tests keep this duplication honest.

* **Prefix length has two owners at read time.** BeamCache::layer puts prefix.len() into
  Branches::prefix_len. TextCache::branching in `kernels/key_values/run.rs` only debug-checks it before
  TextCache::run also sets Run::len. Run::rows, seen and `kernels/attention/decoder.rs` attention_in use
  Run::len. Panels::new, score_panels and sum_panels use branches.prefix_len. A disagreement shifts
  absolute positions or underflows. Construct a single history view from the prefix and local suffix,
  passing relative ranges to both panel operations. Test every offset modulo LINE at each split,
  including a piece wholly in the suffix.

* **Causal offsets and packed traversal are separately reconstructed.** Run::slice and
  Group::starting_at each shift before by skip. Run::seen encodes before + i + 1 while attention_in and
  causal_values infer visibility from the first row plus i. score_panels and sum_panels repeat panel
  blocks, lanes and adjacent path grouping, advancing destinations by a running count versus an absolute
  formula. Recent keys and values separately use start + recent - run.len + j. Scalar attention uses
  Run::rows and Branches::row. Keep scalar as an independent oracle, centralize subruns and expose one
  ordered span iterator with query, key and value ranges. Existing runs_can_be_cut_anywhere,
  causal_tiles_follow_each_query_across_partition_boundaries and shared-history tests are useful. Add
  poisoned future rows, nonzero starts and repeated slicing.

* **Scratch readers and writers compute the same offsets independently.** In attention/decoder.rs
  compute allocates 1 + ceil(width / LINE) lines per row. Batch::part, attention_in, Batch::finish and
  merge_body independently derive group offsets, statistics at [0] and [1], strip stride and piece
  stride. Whole leaves statistics and other pieces unwritten, then finish walks from at + count to the
  end of the entire allocation relying on zip to stop. `kernels/buffer.rs` reuse explicitly supplies old
  contents. Use a bounded per-group view with typed stats and strip accessors shared by writer and
  reader. Poison the entire scratch with NaNs before mixed whole/split cases and test both scheduling
  arms. A text rule cannot verify these offsets.

* **Layout checks happen at different times.** `kernels/attention/mod.rs` check_runs validates total,
  state and heads without Shape::accepts. Run::rows and attention_body panic inside work on incompatible
  layouts. `kernels/attention/encoder.rs` heads checks accepts first. `kernels/matrix.rs` Compute::bind
  checks bias and layout, but `kernels/gemm/decoder.rs` linear binds inside product per block.
  Decoder::forward probes vector_product even for raw prefill then binds again on fallback. Bind once to
  typed compatible runs and products before scheduling. The benchmark exports in `bench.rs` expose these
  panics for caller-supplied shapes, widths, biases, cache ranges and layout combinations. Give the
  public constructors and entry points checked errors or restrict them to validated operands. Keep
  AVX/AVX2 sharing tested in kernels/tests.rs. Internal assertions alone do not show an Engine input
  crash.

* **Two range checks admit logical spill.** `kernels/rows.rs` Rows::slice checks first and backing
  storage via strided but omits count <= self.count() - first. A slice of an earlier slice can recover
  rows past its logical end. `kernels/gemm/decoder.rs` VectorProduct::logits checks width <=
  layer.weight.rows() - first without first <= rows, which can wrap in optimized builds before later
  indexing fails. Both are internal and current ranges come from valid plans. Use checked subranges
  before forming views. Test with spare backing rows, overlapping strides, and first past the matrix on
  both profiles. Likewise replace attention check_runs' saturating sum with checked coverage and reject
  or explicitly omit zero-query runs before most_seen subtracts one.

* **Full prompt intermediates scale with model input.** `layers/decoder.rs` project holds count * 3 *
  state products and count * state normalized floats for the whole batch even though linear blocks the
  product. Activations::start, part, finish_some and Decoder::forward also multiply untyped counts.
  `model.rs` Dims::validate admits 65,536 text positions, 16,384 state and 256 layers separately.
  `loader/file.rs` check_contexts fixes audio length and a text minimum only. Even one unpadded F32 text
  prefix at those width and context limits needs 8 GiB per layer, before divergent paths. Smaller widths
  with many heads can spend much more than the raw state on padding. `kernels/key_values/shape.rs`
  Shape::new and size check some element arithmetic but `kernels/buffer.rs` Buffer::reserved uses
  infallible Vec::with_capacity. Address-space pressure or a 32-bit host can produce a capacity panic or
  allocation failure, and successful reservation does not guarantee later page commitment. The claim in
  Buffer::reserved that unused pages cost nothing assumes allocator and OS behaviour. Check padded byte
  totals including both recovery streams, scratch and planned width before execution, offer a memory
  budget and fallible reservation, and test with a small injected budget and narrow address limits.
  Bound projection scratch by blocks. No absolute host memory guarantee is mechanically possible.

* **Retention outlives a dictation.** `engine.rs` Engine::run keeps one spare Workspace and allows
  additional simultaneous ones. `engine/pass.rs` Workspace retains both Storage instances.
  BeamCache::reset and prepare, TextCache::truncate, StepTable::clear, Activations::part, decoder logits
  and Tiles keep high-water allocations. buffer::reuse keeps LINES, INPUTS and GROUPS per thread even
  beyond an engine on a surviving caller thread. Clearing logical lengths does not erase speech-derived
  tensors. This is bounded by shapes, concurrent jobs, threads and nesting, not a queue growing on each
  ordinary step. Define a retention budget and a way to discard sensitive scratch including thread-local
  buffers. Test retained capacities after large-to-small workloads. If erasure is required, dropping
  alone cannot prove it.

* **Private data in diagnostics is latent.** Decoder::check_tokens includes the offending id and
  check_step dumps the parent slice. Debug derives on Storage, Activations, BeamCache/Layer/Branches,
  Tiles/Tile/Summary, Output/Ranked, Run/Source, TextCache/StepTable/Cache/Buffer and audio storage can
  print ids, scores, encoded audio and old backing data. Draft and DecodedWindow derive Debug too. I
  found no production decoder log printing these. The public bench Run and TextCache can be formatted by
  a caller. Use shape-only Debug, bound panic messages, and check sentinel values never appear in
  formatting. A Brokkr code-region ban on direct print/dbg macros in engine production plus a test of
  actual observer payloads can enforce the channel. Human review still decides what metadata is safe.

* **A user callback runs under exclusive scheduling.** Decoder::advance enters Pool::region in
  `pool/region.rs`. `pool.rs` dispatch holds turn while Activations::forward calls Cancel::check before
  each layer. `cancel.rs` documents the quick nonblocking requirement. A callback waiting for another
  thread needing the same pool can deadlock. Two engines whose callbacks synchronously enter each other
  can also lock in opposite order. Same-thread same-pool reentry has special handling. A single
  worker-free pool avoids this lock. Poll an owned atomic inside the region or leave the region for
  arbitrary callbacks. Test reentry and competing callers with bounded synchronization. Cancellation
  also goes unchecked through embedding, the last layer's remaining work, normalization, vocabulary
  product, copying and commit. The documented pass guarantee holds, but latency depends on prompt and
  CPU. Test cancellation at projection boundaries and before publication. Engine::spare is correctly
  released before this work.

* **A reusable buffer is detached manually.** Decoder::forward takes models[0].storage.activations and
  restores it before propagating Result, but unwind drops the allocation. That differs from
  cancellation. More importantly, the borrow exists because Activations::forward takes entire Decoders
  while it needs only weights, audio and text. Put scratch on the batch, borrow only those fields and
  let Rust enforce disjointness. Test cancellation and panic followed by reuse. In
  decoder/activations.rs start resizes to the exact length while part only grows, so alternating prompts
  and short steps zero some already allocated rows on regrowth. Use a single active-prefix helper and
  check that every consumed element is overwritten.

* **The fast path can still make a full copy.** Activations::finish_some always gathers into queries,
  including the 0..total identity mapping for every ordinary step. layers/decoder.rs project also copies
  strided Qkv queries to dense storage while the encoder can use the view. These copies serve different
  lifetimes. Normalize a dense all-rows variant directly, and consider consuming projected queries
  within the scratch borrow together with the cache runs. Test the identity mapping against a gather and
  retain the existing repeated, permuted and empty gather tests. Use measurements to decide whether
  extending the QKV borrow is worthwhile.

## Sizes, host selection and measurement

* **There is no complete tuning index.** `reference/tunables.md` points to
  `reference/whisper-tunables.md`, which covers search and pool limits but omits the following decoder
  choices. It names LATEST_FIRST_STEP where scoring/rules.rs defines LATEST_FIRST. The one-second value
  agrees with decoding.rs. Index the declarations by purpose and classify output-changing constants
  separately. A build test can check symbol names and declared values or generate the table from an
  explicit registry. No lint establishes that a tuning rationale is still valid.
  * `kernels/mod.rs` PRODUCT_BLOCK 12 for layers/decoder.rs feed_forward, for_blocks FEWEST 4 and two
    shares per thread, normalize_rows ROWS 4 and SERIAL 12. The 3072-wide example occupies 144 KiB or
    about 147 kB. `kernels/gemm/decoder.rs` LINEAR_BLOCK 48, INTEGER_DEPTH 32 groups, SPARE 4 outside a
    region versus one range per thread inside it. `kernels/gemm/mod.rs` FLOAT_DEPTH 256 shared with
    encoder, `kernels/scalar.rs` TASK 256. The encoder's POSITIONS 48 and BLOCKS 16 in gemm/encoder.rs
    have different scheduling constraints. Equal numbers here need not track each other. Assert nonzero
    depths, block minima and supported tile counts at compile time and compare results with alternate
    schedules.
  * `kernels/attention/mod.rs` ATTENTION_BLOCK 24 bounds both Run::slice storage and the group array in
    decoder::compute. TOGETHER = 4 * LINE in sum_values assumes page-separated chunks and an eight-way
    first-level cache. The encoder's QUERIES 24 and POSITIONS 64 are independent.
    `kernels/attention/decoder.rs` score_keys specializes five queries of width 64 with more than one
    key line. Different widths or beam counts use generic tiles. `kernels/micro/floats.rs` FLOAT_INPUTS
    6 assumes 16 registers. Cache associativity, line size, register pressure and NUMA differences can
    silently change speed. Benchmark on representative hosts. Compile-time bounds and parity tests can
    establish correctness, never optimality.
  * PIECES 3 and WHOLE 256 in attention/decoder.rs choose rounding partly for 16 or 20 heads on six
    cores. compute changes scheduling when heads divide evenly by pool threads, keeping the partition
    fixed. Split::of, positions and merge_body must remain independent of thread count. Existing const
    checks cover lane fit and nonempty parts. pieces_cover_every_position_in_order_and_none_is_empty
    stops at 3000 even though text can reach 65,536. Exercise the validated maximum, boundary
    neighbours, several head counts and scheduling modes. Pin a numerical fixture separately from
    schedule parity, since changing the split changes both sides of that comparison.
    `reference/whisper-omissions.md` records why small score shifts matter.

* **A panel is several different units.** `kernels/simd/mod.rs` LANES 8, `kernels/buffer.rs` LINE = 2 *
  LANES and aligned Line/Bf16Line, `kernels/mod.rs` PANEL = LINE, `kernels/matrix.rs` GROUP = LANES.
  TextCache::panel, BeamCache::begin, Branches::len/row and attention Panels use LINE or PANEL even on
  scalar ancestry storage. VectorProduct::prepared chooses LINE for floats and GROUP for q5_0.
  Tiles::WORDS 1024 asserts a multiple of PANEL, enough for GROUP and log_sum's LANES only through these
  definitions. Use distinct cache and product units with a common output alignment derived from both
  product widths and the reduction width. Add explicit const assertions there. Existing Line alignment,
  x86 vector size and encoder STRIP assertions protect portions. Fixed repr alignments 64 and 32 are
  needed literal ABI spellings. Bind both to size and alignment assertions. Wider hardware cache lines
  affect locality rather than layout validity.

* **The q5_0 implementation changes with batch size.** gemm/decoder.rs integers uses packed_products
  through PACKED_INPUTS 5, otherwise clears scratch and unpacks chunks. `kernels/micro/integers.rs`
  packed_tile and integer_tile separately implement correction, scale multiplication and accumulation
  with different quad traversal and initial sums. The former overwrites, the latter adds.
  `kernels/simd/x86.rs` INTEGER_INPUTS is 2 or 4. `kernels/micro/mod.rs` sized/in_tiles already
  const-check the literal specialization lists, which need separate instantiations. Preserve the exact
  integer bound and block order with the existing integer-limit, scale, quantization and thread tests.
  Add paired raw/ranked production cases crossing this threshold. PACKED_INPUTS 5 and score_keys'
  five-query fast path are performance choices independent of the default search width.

* **Five has several audiences.** `crates/roest/src/transcribe/policy.rs` DEFAULT_BEAM owns dictation's
  5. `crates/roest-dictation/src/config.rs` default_beam_size and beam_size read policy and TryFrom,
  stt.rs options forwards it. `config.toml` comments show a greedy override.
  `crates/roest-dictation/README.md` shows 5 and 1 to 8. `crates/roest-whisper/README.md` shows 5 as an
  example, while options.rs TranscribeOptions::new defaults to greedy.
  `crates/rost-bench/src/score/run.rs` uses policy, `brokkr.d/bench.toml` window.beam must duplicate
  bounds and default before Rust runs. `crates/rost-bench/src/cli.rs`
  benchmark_defaults_follow_the_transcription_policy already checks default and upper bound but spells
  lower bound 1. BeamWidth::from_str and error.rs OptionError::BeamWidth separately render the range.
  Derive both messages and CLI test bounds from GREEDY and MAX, and parse documentation examples in a
  test. Keep historical measurements and specialized kernels independent of the app default. The engine
  cannot import roest policy under the dependency rule.

* **Tests copy layout boundaries.** scoring/tests.rs compare pins 1023, 1024, 2047, 4096 and 2050, and
  tiles.rs tests use 51865 and Frames::new(3000). scoring/tests.rs lists all three vocabulary sizes and
  timestamp 1500. vocab.rs tests, loader/tests.rs, model.rs tests, decoding/tests.rs and
  decoding/draft.rs use literal vocabulary fixtures. `units.rs` ContextLength::FULL and lib.rs
  WINDOW_POSITIONS own window length. kernels/tests/math.rs uses 8, 1024 and nearby cuts,
  tests/threads.rs uses 16 and the five-row cutoff, tests/attention.rs uses 24 and 256/257. These tests
  can keep passing while no longer crossing the intended boundaries. Generate boundary neighbours from
  constants and a supported vocabulary iterator, retaining independent known-format examples. Likewise
  keep `reference.rs` normalize's independent 1e-5 against LayerNorm::EPSILON, the independent Q/K/V and
  hidden dimensions in reference.rs and layers/tests.rs against kernels/stacked.rs Qkv/Kv and
  Dims::hidden. Those are oracles. Direct constant and layout tests plus existing reference comparisons
  keep them honest.

* **CPU and availability.** `cpu.rs` supported actually requires SSSE3 and SSE4.1 with AVX, and
  additionally AVX2 and FMA for the higher level. The engine README's 'AVX alone' misses these
  predicates. Auto selection falls back to scalar on other architectures or missing features. Explicit
  unsupported levels fail before opening the model. `engine.rs` load resolves threads via
  physical_cores, Linux /proc/self/status and /sys/devices/system/cpu/cpuN/topology/thread_siblings_list
  capped by available_parallelism, with logical or one-thread fallback on failure. There is no decoder
  topology probe. Scalar skips fused scoring, allocates per-query/head score vectors in
  attention/scalar.rs and has different rounding. Native build instructions can still fail on older
  hosts. Keep runtime predicates and feature entry points tested via `reference/whisper-cpu.md` and the
  Sandy Bridge workflow. Exercise forced scalar and each vector variant. Isa::all filters and
  vector-only loops in tiles.rs, scoring/tests.rs and kernels/tests.rs otherwise pass vacuously.
  reference::compute and beams.rs Checked::new use detect only. Require an executing backend per
  designated CI job and report which ran.

* **Benchmark names hide different work.** `crates/rost-bench/src/kernel.rs` Kernel, measure, linear,
  attention_text, attention_audio, attention_audio_layers, cache and scores freeze SMALL/MEDIUM, STATE,
  HIDDEN, HEADS, VOCAB 51,865, AUDIO 1500, BEAMS 5, TEXT 32, LONG_TEXT 400 and PROMPT 224 for
  cross-commit comparison. Beam5 arms also pass literal 5. `brokkr.d/bench.toml` data.kernels duplicates
  names and comments. attention-text uses five independent contiguous histories, no ancestry. logits
  cases time ordinary linear without fused ranking. They run outside Decoder::advance's region, changing
  SPARE. attention-encoder is explicitly historical decoder attention, superseded for measuring encoder
  execution by attention-encoder-v2. Both are registered and exercised, so neither is demonstrably
  unused. Keep frozen baselines labeled and add actual branch, region, mixed and fused cases.
  every_count_in_bench_toml_is_one_a_kernel_takes checks one direction only. Test exact case-set
  equality and frozen input dimensions or digests. `reference/performance.md` audio kernel numbers apply
  to the named case only.

## Test ownership, residual paths and boundaries

* **A test writes to the build tree.** `engine/tests.rs` load, used by engine(),
  windows_leave_nothing_behind_and_threads_change_nothing and
  paired_windows_match_standalone_with_and_without_retries among others, creates
  CARGO_MANIFEST_DIR/../../target, writes whisper-<pid>-<Debug thread id>.bin, reopens it through
  Engine::load and removes it. This assumes workspace depth, write permission, a stable filename
  representation and exclusive ownership. A relocated build still writes there, a packaged crate can
  reach an unrelated parent, and read-only sources fail. write truncates an existing name. Panic or
  write failure can leave debris, cleanup failure can obscure the load result. Use the engine test's
  owned in-memory Cursor over sample_model via the existing test-only loader.rs read helper, which
  already calls ModelFile::open and build for computation tests. Keep public path tests in an
  exclusively created, guarded directory under a project-owned ignored `.test-data/roest-whisper/`
  supplied by the test harness, with cleanup on unwind. Cargo owns target. Ban literal target joins and
  direct fixture writes outside the helper by Brokkr text rule. Test concurrent creation, existing names
  and cleanup after failure.

* **Other fixture assumptions.** `loader/tests.rs` check_norwegian_model and the three ignored
  the_norwegian_model_loads_* tests require ../../models/stt/nb-whisper-{size}-q5_0.bin.
  `crates/rost-bench/src/transcribe.rs` counting_is_decoded_again_by_a_clear_margin assumes the same
  root, small model and brokkr.d/speech/counting.wav and explicitly checks only vector levels. Missing
  files fail exercised cases. Root README describes overrides for ONNX fixtures. Brokkr's
  model-tests-use-directory-overrides covers those alone. Supply a shared test harness root for STT,
  define missing versus explicitly requested fixture behaviour and guard path spellings with a text
  rule. No production decoder file access follows from those tests.

* **Leaked fixtures and duplicate utilities.** `decoder/tests.rs` fresh uses Box::leak for every decoder
  made through decoder(), paired make(), fresh comparison and cancellation sweep. Storage survives until
  process exit. stop_everywhere repeats with no bound if the check count keeps increasing. Use scoped
  owned storage or a fixture lending a decoder, forbid Box::leak here and bound the sweep by a
  successful reference pass. `reference.rs` Random/noise/bits, kernels/tests.rs noise/bits, mel/tests.rs
  noise with fixed seed and `crates/rost-bench/src/kernel.rs` random/noise repeat xorshift
  initialization, shifts and signed high-word conversion. Share the test stream internally and pin
  benchmark output separately or expose a bench-only generator. Test golden bit patterns.
  reference::assert_close divides by zero for an all-zero reference, rejecting even exact zeros. Add an
  absolute zero case and test it.

* **Residual machinery.** Decoder::next_window runs in new, but direct reuse of a live Decoder across
  windows occurs only in decoder/tests.rs the_next_window_leaves_nothing_of_the_last. Production
  Engine::stream constructs anew. Fold the operation into initialization and test the actual reuse
  route. Activations::start and feed_forward have one internal caller each, the latter only forwards.
  Streams::Many has no production caller supplying three active streams, since decode_one supplies one
  and decode_pair two. PRODUCT_BLOCK in kernels/mod.rs serves only layers/decoder.rs. Localize these or
  deliberately support and test larger batches. A type restricting the stream count and the existing
  no-bench lint sweep can enforce removal. No evidence warrants deleting public kernel exports based on
  in-tree counts alone.

* **No ambient decoder service found.** The scoped production files do not resolve environment
  variables, paths, clocks, locale, time zone, process status, identifiers or retry sleeps. Compute,
  cancellation, weights and audio format arrive from the caller. Sampling randomness is deterministic in
  decoding/search.rs Random::for_attempt, with context supplied by Plan. No direct printing or recording
  writes were found here. Keep those boundaries with the existing dependency and disallowed-method rules
  plus scoped text checks for filesystem, environment, clock and output calls. No second decoder logging
  framework is needed.
