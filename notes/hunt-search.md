# Search ownership and host assumptions

Static reading only. No builds or measurements. Paths below are relative to
`crates/roest-whisper/src` unless prefixed by R (`crates/roest/src`), D
(`crates/roest-dictation/src`), B (`crates/rost-bench/src`) or a repository
directory. README names identify their crate. Examples describe synthetic
cases or code paths. Measurements cited in the references are historical
evidence, not defaults to keep synchronized.

I would make a prepared search own the complete decision policy and have it
produce a text-free decision record alongside the chosen tokens. Use that
same record to advance the clip, explain a choice and account for work.
Separate model geometry, quality policy and resource budgets. Give the
scheduler a batch of independent attempts with explicit identities and
return typed results to each. This would replace much of the current
coordination between Plan, Session, Attempt, Pass, Split and the reports.

All four manifests inherit the workspace lints. The no-dependencies rule in
`brokkr.toml` rules out adding random, logging or test fixture crates to the
engine. The without-bench sweep, rustdoc checks, source text rules and
Clippy disallowed methods are useful here. They do not verify prose,
numerical agreement, callback safety, `expect`, indexing or arithmetic.
The checks below are proposed unless identified as existing. Tests can pin a
decision and human-key comparisons can measure it. Neither can establish
which thresholds are best for unseen voices.

## Search settings and their copies

- `reference/tunables.md` delegates context policy to
  `reference/whisper-tunables.md`. That table points to nonexistent
  `LATEST_FIRST_STEP` in `token_model/scoring/rules.rs`. The actual name is
  `LATEST_FIRST`. The table omits the default Full versus fitted dictation
  policy, prompt budget, retry stream, search ordering and most recovery
  settings. The long explanation on the test-only `decoding.rs::decode_window`
  disappears from normal builds. Put the contract on the production entry
  point and generate or check a delimited reference table from named policy
  values in a workspace test. Check identifiers too. Rustdoc link checking
  cannot check a backticked name in a separate Markdown file.
- `lib.rs` defines 16000 samples/s, 160 samples/frame, two frames/position,
  30 seconds and derived 1500 positions. R `audio.rs` must also define 16000
  because the engine is optional and cannot depend on R. Its transcribe
  feature already const-checks equality. `units.rs` truncates milliseconds
  per frame and `lib.rs` truncates frames/s. Add exact divisibility assertions
  like R's nanosecond assertion. Existing `units.rs` tests check 50 positions
  per second, 70 ms and 30 s. `loader/file.rs::check_contexts` refuses a
  different window and asserts the inclusive timestamp suffix from
  `vocab.rs::for_vocab_size`. Keep those independent format checks. R
  `wav/mod.rs` spells 16000 in the refusal message, D `pulse/{fake,tests,wire}.rs`
  use 16000 as test input. B `engine/whisper_cpp.rs` uses 16000 in a policy
  test. Format messages and incidental one-second fixtures from SAMPLE_RATE.
  Keep literal wire goldens. The engine README example, `lib.rs`, `engine.rs`,
  `engine/clip.rs`, R and D READMEs and B `encode.rs`, `transcribe.rs`,
  `windows.rs`, `score/run.rs` repeat the input convention. A raw f32 slice
  supplies neither channels nor rate. Stereo or another rate silently changes
  timing, cuts and words. Offer a checked mono input constructor at the
  boundary and test refusals. No test can infer the real rate of unlabelled PCM.
- The 30 s model limit in `model.rs`, `options.rs`, `engine.rs`, the root,
  engine and R READMEs, B `engine/whisper_cpp.rs`, `score/run.rs`,
  `transcribe.rs` and `brokkr.d/bench.toml` is distinct from R
  `transcribe/policy.rs` reserving 100 positions (2 s), leaving 28 s.
  R `segmentation.rs::PIECE_FRAMES` floors to detector frames, and
  `Boundary::finish` accepts a partial frame. R `live/mod.rs`, R README and
  `reference/whisper-omissions.md` round this to 28 s. The latter also
  explains the partial-frame exception. Do not infer that the engine
  enforces 28 s or that a custom margin changes piece sizing. R
  `live/dictation.rs::PreviewPolicy::default` reads the same margin.
  R policy tests check the conversion. Add a boundary test including the
  final partial frame and a changed preview margin. B `kernel.rs::AUDIO`
  and `brokkr.d/bench.toml`'s 1500 encoder rows are fixed workload shapes.
  Pin these to a versioned workload, not a moving model default.
- `options.rs::TranscribeOptions::new` gives greedy, Full, Recover,
  suppression off, repetition stop on. R `transcribe/policy.rs::Policy`
  chooses beam 5, Fit and suppression on. D `config.rs::default_beam_size`,
  `stt.rs::options` and B `score/run.rs` read the policy. D README spells
  5 and 1 to 8, root `config.toml` shows 1 as an override, engine README
  shows 5 and 100 as examples. D config tests pin 0, 1, 8, 9.
  `options.rs::BeamWidth`, its parser and `error.rs::OptionError` own
  range and diagnostics. B `cli.rs` tests already compare
  `brokkr.d/bench.toml` window beam, margin, fallback, replay defaults
  and enum choices with Rust. Static copies are needed before compilation
  and across commits. Lua fixtures in `brokkr.d/bench_tests/{encode,transcribe,live}.lua`
  also pin defaults. Extend equality tests to B `score/run.rs`'s literal
  on and f32 defaults, engine cache default and the D README config block.
  Test both engine and dictation defaults separately.
- `options.rs` defines -1, 0.6, 2.4 and [0.2, 0.4, 0.6, 0.8, 1].
  `options/thresholds.rs` wraps the first three, `decoding/batch.rs`
  compares strictly below and above, `decoding/search.rs::is_loop`
  strictly below. `reference/whisper-tunables.md` repeats them.
  `decoding/tests.rs::a_bad_text_is_tried_again_at_each_temperature`
  independently tests against -1. B `engine/whisper_cpp.rs::parameters`
  passes thresholds through but repeats five literal temperatures, their
  count, initial zero and 0.2 increment plus range in the error. This is
  a real compatibility boundary. The foreign API takes an increment.
  Keep an independent supported-ladder check, derive its message and
  increment together. Existing acceptance and refusal tests protect
  default/off and custom refusal, not the actual increment. Add a mapping
  test. Do not promise identical search from matching parameters. Native
  advancement, repetition, sampling and symbol suppression differ
  (`vocab.rs::HALF_A_NOTE`, `reference/whisper-omissions.md`,
  `brokkr.d/bench.toml`). The engine README's shorthand needs that qualification.
- `decoding/search.rs::TAIL` is 32, `LONGEST_PHRASE` is 8.
  `Search::stop` and `is_loop` separately require more than 32 and take
  suffixes differently. The former tests exact periods, the latter token
  frequencies without EOT. `Text::avg_logprob` includes EOT. Timestamps
  count in all three. Limits precede clip end then repetition and EOT
  bypasses all three. The statement that the default entropy always
  rejects an eight-token cycle means it fails the test, not that it
  disappears. The last attempt wins even if bad. With entropy zero a
  repetition stop alone need not even retry. Turning the stop off leaves
  entropy ranking and retries active. Copies in `options/thresholds.rs`,
  engine THIRD-PARTY-NOTICES, `reference/whisper-tunables.md`,
  `decoding/tests.rs::repetition_stops_early_and_is_tried_again` (33, 32,
  64), search tests (32, 8, 9) and B `transcribe.rs`'s ignored counting
  test (default minus 0.3) assume aspects of this. Return a shared tail
  assessment, assert period <= tail and test 32/33 with EOT, threshold
  equality, custom entropy, exhausted retries and simultaneous stops.
  Check the default threshold against ln(8). Keep attribution historical.
- `decoding/draft.rs::DRAFT_TOKENS` also equals 32 for a different
  reason. `Plan::new` calls room before the last prediction `draft_tokens`
  even when larger than 32. `Draft::new` and `decode_one` each truncate.
  `reference/whisper-tunables.md` gives the pass cap. Store one effective
  verification budget min(32, limit - 1) on the preview plan. Retain a
  bounded stored hint across plan changes. Existing draft and context
  tie tests cover each separately. Test a shorter new prompt budget on a
  warm clip. Do not tie this to repetition.
- `decoding/plan.rs::prompt` prepends one space, allows floor(context/2)
  minus one user tokens and adds previous-text and transcription tokens.
  `options.rs::Prompt` trims and treats blank as absent. D
  `config.rs::vocabulary` and `stt.rs::prompt` instead validate list
  entries and add commas and a period. B `score/run.rs` and
  `transcribe.rs` take raw prompts. The same visible names can therefore
  get different token counts. Document the input formats and test the
  resulting token stream. `loader/file.rs::check_contexts` requires
  strictly more context than the bare untimed prompt, while Plan accepts
  equality and `TokenLimit` permits the extra prediction. A multilingual
  context of four fails loading even though preview search can use it
  (see `decoding/tests.rs::draft_and_search_share_the_limit_and_context_wins_a_tie`).
  Decide if the extra slot is a file requirement and use a common function
  or test the deliberate difference with a minimal file.
- `decoding/plan.rs::prompt` checks length only after `format!` and
  `vocab.rs::encode/split/merge` materialize the whole input, character
  table and bounds, repeatedly scanning and removing merge boundaries.
  An enormous single word can cost quadratic work before refusal.
  `Prompt::new`, D's list join and R `transcribe/filter.rs::Cleaner::new`
  add copies or repeat preparation for the full-context retry. Bound bytes
  before tokenization using maximum piece size and token budget, stop
  between parts, share prepared prompt data. Test huge single and many
  small parts with work counters. The 448 and 222/223 examples in
  `decoding/tests.rs`, 448 in search RNG tests and `model.rs` tests are
  fixtures. Actual context comes from the model, up to 65536 in
  `Dims::validate`. Keep nonstandard-context tests.

## Attempts, scoring and retries

- `decoding/search.rs::Random::{for_attempt,new,next}` is SplitMix64.
  Retry i starts at state increment times i times model context modulo
  2^64, adds the increment before mixing and divides the high 53 bits
  by 2^53. `decoding/batch.rs::Session::next` starts i at zero for every
  session. No clock, entropy source or global mutable RNG. A nonempty
  prompt and `TokenLimit` bound draws to one context. Changing prompt
  length does not shift the next retry. Changing context does.
  `options.rs::TemperatureLadder` documents this, `brokkr.d/bench.toml`
  mentions repeatability. `engine/pass.rs::pair` gives both halves the
  same draws, also reused by other windows, clips and R's full retry.
  Independent decoding does not give independent randomness. Identical
  distributions can repeat identical choices. There is no production
  seed or scripted draw injection. Make stream selection an explicit
  prepared policy with today's replay mode and an optional caller seed
  and stable stream key. Keep batch order out of that key. Existing
  contiguous-sequence, frequency, capacity, range and paired tests compare
  implementations to themselves or statistics. Add fixed output-bit
  vectors, non-448 strides, paired restart and early-stop tests. The u32
  Random in `reference.rs` is a different test generator.
- `Choice::pick_raw` applies `token_model/scoring.rs::Rules::restrict`
  before temperature. Timestamps beat the best word as a group on strict
  greater-than at temperature one. Losing words are removed from draws
  but remain in the confidence denominator. `draw` uses a second softmax,
  f64 cumulative subtraction and the last positive token on roundoff.
  `decoding.rs::probability` uses all raw scores for no-speech.
  `kernels/{scalar,log_sum,micro/math}.rs` and `cpu.rs` make reduction
  order and exponential approximations host dependent, including vector
  cutoff below -87. Equal seeds do not promise equal text. Very small
  positive temperatures are allowed (test 1e-40). Represent model
  confidence and draw weights as distinct outputs. Test ties, masked
  mass, tiny temperatures and fixed draws on every supported ISA. Pin
  within-level replay, measure cross-level differences.
- `decoding/batch.rs::next/finish` and `search.rs::best` split the quality
  decision. Non-loops outrank loops, then average score for paths with
  words or sum otherwise. The winner retries for a loop even in silence,
  or for unlikely text without silence. Dropping needs silence AND unlikely.
  The first acceptable attempt wins in ladder order, unless an earlier
  error takes precedence. A later speculative error can disappear when
  an earlier result wins. The last attempt bypasses quality acceptance.
  `Session::verify` bypasses retry assessment entirely. Entropy has no
  effect on a greedy preview with no retries despite being copied by
  `PreviewOptions`. Make a single assessment with explicit reasons,
  distinguish inapplicable fields, test the truth table including errors
  in both finish orders and silence plus loops. Current silence and
  batch-order tests do not cover the whole product.
- `options.rs::FALLBACK_BATCH_CAP` and `BeamWidth::MAX` independently equal
  8. `TemperatureLadder::batch_size` caps at 8, `Plan::new` takes the max
  with beam width and `Session::next` uses that capacity as batch size.
  Raising only beam max or lowering the batch cap silently overrides the
  latter. The default ladder length assertion does not prevent this.
  Separate allocated rows from scheduling width and test unequal caps.
  `Plan::for_model` clamps rows only in tests. The scripted capacity 5
  and 40-attempt tests exercise batching. The ladder itself is unlimited,
  cloned with owned options and can run to exhaustion per window and half.
  Give preparation an attempt or work budget and test refusal and cancellation.
- `engine/first_window.rs::FirstWindow::run` sizes storage from beam alone.
  B `encode.rs` with greedy prepares one row while default fallback in B
  `transcribe.rs` reserves five. B `cli.rs::Window::fixed` deliberately
  fixes one length for both engines. FirstWindow also encodes clips the
  engine skips and does no prompt prefill or tail planning. Label the
  measured subset in `brokkr.d/bench.toml` and use a prepared capacity
  or explicitly report allocated rows. Test one and five with retries.
  `engine/tests.rs::with_fresh_state` also hardcodes two decoder rows,
  reconstructs the Recover gate, omits split recovery and uses the
  test-only clamp. It is not a full fresh-state oracle. Run the same
  production pass with fresh storage and compare reports on a real split.
- `token_model/scoring.rs::RankRequest::{count,finish}` takes width + 1
  except for greedy, merges equivalent endings only for beams and breaks
  equal logits by lower ID via insertion order. `token_model/scoring/rules.rs::merge_endings`
  separately keeps the first maximum. `decoding/search.rs::Attempt::pick`
  stably sorts sums, stops scanning at width live paths, terminates at
  width endings or no survivors. `Search::best` keeps first on rank ties.
  More than one candidate can end per parent (periods, limits, timestamps).
  Thus "every ending" in the comment means only considered candidates.
  Encode the ordering and stopping contract in a small exhaustive oracle
  over tied parents, EOT, limits and multiple endings. Retain
  `token_model/scoring/tests.rs` raw versus tiled equality checks.
- `merge_endings` assumes equal words and advance suffice. After first
  words EOT can yield a segment through the whole span while a closing
  timestamp within 100 ms gives an earlier end. They also differ in stop
  and counted tail. With 32 words a closing timestamp triggers entropy
  evaluation while EOT does not. A lower scoring non-loop can be pruned
  before `Search::best` would prefer it. Define equivalence over downstream
  ranking and output or document deliberate pruning. Test 32 repeated
  tokens, both endings and a competing path.
- `Search::best` uses `unwrap_or_default` on no endings. Default Text,
  `report.rs::StopReason` and the max(1) denominator manufacture a
  zero-score EOT without a token. Valid rows should never require this.
  `Session::finish` instead expects a winner. Use nonempty ranked and
  completed sets or propagate InvalidScores. Test an empty ranked row
  with a scripted model. This is an internal invariant, not a demonstrated
  bad-file panic.

## Window boundaries and recovered text

- `token_model/window.rs::TOO_SHORT` is ten complete frames. `can_start`
  uses > 10 and `first_clip_end` rounds remaining minus ten up to a
  position. `engine/windows.rs` and `TailPolicy::plan` use these helpers,
  `decoding/search.rs::stop` exempts the first token, and
  `decoding/segments.rs::cut` and `merge_endings` interpret the boundary
  again. `token_model/scoring/rules.rs::limit` caps the first timestamp at one second
  and the encoded length, not remaining real audio. `decoding.rs`,
  `engine.rs`, `bench.rs`, both Whisper references and engine README
  variously spell 100 ms, ten, 11 to 99, 50 positions or one second.
  The README leaves out the no-window floor. 1759 samples give no text,
  1760 permit a window. This concerns remaining clip length, so Fixed
  can encode less than ten frames while more remain. Test these exact
  sample counts. Existing window, scoring, decoding and engine tests
  cover odd rounding, 10/11, 100/102, 2181/1086 and short tails. Keep
  independent boundary goldens, derive fixture conversions such as
  `decoding/tests.rs::t` (floors odd frames), `engine/windows.rs::scripted_on`
  (divides milliseconds by 10) and `engine/tests.rs::check_windows`
  from the typed clock where they are not the subject of the test.
- `Search::stop`, `Progress::push`, `Rules::mask_suffix` and
  `segments::cut` allow a first opening at or beyond the real end,
  followed by words. Clamping both endpoints to whole then emits a
  nonempty zero-duration segment. `decoding/tests.rs::finished_segments_and_where_the_next_window_starts`
  explicitly expects (100,100), despite `every_segment_takes_time`.
  `report.rs::Segment` also describes all segments as between timestamps
  even in untimed and unfinished output. Give inferred spans an explicit
  representation or require positive spans and constrain openings.
  Test exact end, padding and a one-position Fixed context.
- `decoding/segments.rs::cut` reconstructs progress after search, drops
  whitespace-only segments but keeps their effect on finished time and
  advance. This can glue adjacent words despite `transcript.rs::join`,
  `report.rs::Transcript::text`, R `transcribe/filter.rs::join_and_filter`
  and `reference/dictation-filtering.md` preserving spacing of rendered
  segments. `Text::rank` treats any text token as words, even whitespace
  or the empty vocabulary piece allowed by `vocab.rs::encoder`.
  `Rules::mask_words` excludes only the lone space at token zero, not
  after an opening. Track visible text separately, test empty and blank
  tokens including a whitespace-only middle segment, and state whether
  dropping that separator is intentional.
- `vocab.rs::text` decodes bytes lossily per segment. `segments::cut`
  strips every trailing U+FFFD only on the final open segment, also on
  normal EOT. A valid literal replacement character is lost there and
  incomplete bytes at a closing timestamp are handled differently.
  Joining cannot repair characters already split by timestamps. Trim
  only an incomplete byte suffix on truncation before conversion.
  Test literal U+FFFD, invalid bytes and a multibyte character split
  at EOT, token limit and segment boundary. Existing HALF and vocabulary
  tests cover only part of this.
- `engine/windows.rs::TailPolicy::{DEFAULT,OFF,plan}` hardcodes one
  second, 20 through 26 inclusive and a derived four-second intention.
  `engine.rs::run` gates on Recover and plan excludes Fixed even at FULL.
  `options.rs::Timing` bundles this with recovery and disables both
  for explicit token budgets. The references and engine README repeat
  the policy. `reference/whisper-omissions.md` says the last window then
  has at least four seconds. This is true of the remainder at the cut,
  not a guarantee on subsequent decoder advances, as
  `engine/windows.rs::a_short_tail_created_by_the_decoder_is_still_decoded`
  illustrates. Prepare separate tail and recovery policies. Check
  candidate range and padding against full length at construction and
  test 10, 11, 99, 100 and a decoder reopening the suffix.
- B `cli.rs::Tail::set` repeats 0, 50, 100, 300 and force variants
  behind second-based names. `bench.rs::set_tail_policy` asserts that
  list on public bench input. The same cases appear in `engine/windows.rs`
  tests and a subset in `engine/tests.rs`. B `windows.rs` changes the
  engine after Cleaner preparation, B `score/run.rs` relies on all
  previous Arc owners having vanished before mutation. A prepared plan
  thus does not capture this choice. `--live` tail comparisons cannot
  reach a 30 s tail with normal piece sizing. Expose a typed benchmark
  override per prepared plan, test every CLI variant and reject or label
  ineffective comparisons. Force is live in benchmarks only.
- `engine/pause.rs::Power` and `levels` own a 100 ms half-width (separate
  from TOO_SHORT), p10/p90 order statistics at floor(n/10), floor(9n/10),
  strict high > 16 low, high * 100 >= reference and mean <= reference/10.
  `depth_db` converts the ratio for observation. `engine/recovery.rs`
  searches floor(n/3) up to but excluding floor(2n/3), tail planning uses
  an inclusive interval. Both pick the earliest absolute minimum and
  only then test activity. A failed side can veto another equally quiet
  valid cut. Side slices include the half-pause and the tail reference
  uses the entire remainder. `reference/whisper-omissions.md` and
  `bench.rs::CutObserver` give rounded descriptions, engine window and
  recovery tests hand-build ten-frame half gaps. Make a validated pause
  policy with explicit ratio units and tie rule. Test ties with one
  invalid side, exact 16, 10 and 100 boundaries and odd thirds.
  `energy` indexes centre +/- width and `levels` indexes nonempty data
  on faith in both callers. Have Power produce legal centres itself.
- `engine/pause.rs::Power::new` filters nonfinite samples and squares
  finite f32 directly. Large finite samples overflow, tiny ones underflow
  and comparisons with infinite power can accept or miss a pause.
  `mel.rs::window_of/log_energy` uses f64 and finite replacement.
  R `audio.rs` assumes unit scale, the engine documents only f32.
  Use the same sample treatment and f64 power, compare numeric energies
  instead of unsigned bit ordering. Test extreme finite, all nonfinite,
  zero and gain-scaled clips against the same boundaries.
- `engine/pass.rs::window/pair` slice `mel.rs::Mel::section` after
  whole-clip scaling. The last retained frame centred 160 samples before
  the cut sees through sample cut + 39 (LEAD 200), the first right frame
  sees 200 earlier samples. Other audio can set the global peak.
  `engine/tests.rs::a_full_context_planned_window_cannot_hear_the_later_audio`
  preserves peak and edits a distant second. The paired test also uses
  shared mel. `engine/recovery/tests.rs::recovery_ends_at_the_planned_boundary_even_with_full_context`
  checks only split selection. The disjoint ranges and independent
  decoders in the reference do not isolate waveform input. Specify
  frame-level boundaries, test impulses immediately across both edges
  and a changed peak. Recompute edge transforms if isolation is required.
- `engine/recovery.rs::Split::find` gates on full advance, EOT, last
  retained segment, >=9 s, gap >=3 s, activity from end +1 s and a
  middle-third pause. `credible` reuses GAP in the opposite direction,
  requires a segment, full advance, last end within bounds, average >=
  -0.5, letters and the speed ceiling. `reference/whisper-omissions.md`
  repeats this, omitting the nonempty alphanumeric requirement.
  `Split::find` assumes slack < gap and sufficient samples, otherwise
  `active_from` can slice past the end or pass an empty slice to levels.
  Validate coupled inequalities once. Test exact 9/3/1 and -0.5,
  including the f64 to f32 rounding in `Session::finish` before comparing
  recovery confidence. Keep confidence on the window at decision precision
  instead of reading the final segment's rounded copy.
- `credible` never checks how the half stopped. A ContextLimit or
  Repetition finish on unclosed words can be extended to whole by
  `segments::cut`, pass timing and confidence and replace the original
  if word checks pass. For example take the accepted halves in
  `engine/recovery/tests.rs::keeps_both_pieces_on_one_clock_even_when_the_original_was_the_suffix`
  and change one stop to ContextLimit. The result is unchanged.
  `only_a_full_advance_at_the_end_token_can_trigger_recovery` checks the
  original only. Represent natural completion separately from consuming
  audio. Require an eligible stop in both halves and test every stop.
  On acceptance `Split::replace` changes only segments, leaving
  `DecodedWindow::tokens` and ordinary stop/temperature about the old text.
  The report documents ordinary metadata and previews cannot recover,
  so no current draft corruption. Split original evidence from selected
  output and test agreement of the selected tokens and segments.
- `engine/recovery.rs::words` and B `score/align.rs` independently split
  on non-alphanumerics, discard empty words and lowercase. Share that
  iterator through `transcript.rs` or test parity if the scoring baseline
  must stay fixed. Punctuation separates rather than disappears inside
  words. Unicode lowercasing is locale independent but not full case
  folding or normalization. Combining marks can change boundaries.
  Test composed/decomposed Norwegian, punctuation and digit cases.
  `recovers/retains` demand a nonempty original, net +3, no two disjoint
  equal eight-word spans, at least half in order (literal factor 2) and
  at most two missing. The reference's repetition wording omits disjointness,
  clarified by the tunables table. Keep distinct from R
  `transcribe/filter.rs`'s consecutive whitespace groups of 3 to 10
  repeated more than twice and the token period 8. Test overlapping
  copies, exact half, two omissions, punctuation-only original and +2/+3.
- `transcript.rs::fits_speech_rate` multiplies two usize values unchecked.
  On 32-bit, 268436 letters overflow the left and 214748365 samples
  the right. Public input can panic in checked builds or wrap to a
  wrong verdict. R Cleaner uses original samples while recovery uses
  whole frames. Both read 20 from `lib.rs::MAX_LETTERS_PER_SECOND`,
  repeated in both Whisper references. Keep one rate function, widen
  before multiplication and test usize::MAX samples and equality.
  `units.rs` public seconds, samples, frames, duration and arithmetic
  likewise overflow on unconstrained counts. Add checked conversions
  at external boundaries. B `score/run.rs::items` and `windows.rs::run`
  duplicate milliseconds * SAMPLE_RATE / 1000, the latter also adds
  start without checking. Share checked conversion, test very long
  durations and specify millisecond truncation.

## State, errors and visibility

- `decoding.rs::decode_one` and `decoding/batch.rs::decode_pair` both
  request [len - 1, prompt.start]. `Session::new` interprets raw rows
  0 and 1, `verify` independently maps accepted > 0 to accepted + 1
  and rewinds prompt length + accepted. These positions can coincide
  for English-only timed input. `token_model.rs::Scored::raw` panics
  on a ranked answer. The assertion for a greedy untimed no-retry draft
  repeats `options.rs::PreviewOptions::into_options` after prefill.
  Return typed prefill rows and a checkpoint from one constructor, allow
  verification only on a prepared preview. Test repeated positions,
  caller prompt, full context, mismatch and no-room draft, single and pair.
- `token_model.rs::Step` keeps parallel parents and tokens, selections
  come later from `Attempt::selections`. `Attempt::pick` appends both,
  truncates both on completion and reassigns row offsets. `Session::next`
  compacts active attempts, `decode_pair` chains left then right,
  `decoder.rs::step_batch/forward` splits in that order and assumes
  models[0]'s weights and compute. Equal lengths cannot detect swapped
  requests. `Choice::pick_raw` and selections separately build rank
  requests. Use a batch builder carrying parent, token, request and
  stream identity per row. Return typed raw draws versus ranks. Differential
  test mixed beams, draws, a finished first stream, errors and reordering.
- `engine.rs::run` takes and replaces one spare under short locks and
  drops the displaced workspace outside. Cancellation returns partially
  written storage. `engine/pass.rs::Workspace/stream/pair`, `decoder.rs::new`,
  `beams.rs::prepare/reset/rewind` rely on fresh encoding, audio projection,
  reset then prefill. The second encode overwrites shared scratch after
  the first projection. Make uninitialized storage yield a ready stream
  only after successful setup. Existing cancellation, reuse, paired and
  nested tests are useful. Add cancellation during the right half and
  immediate reuse with changed width. The scripted and real decoder
  contracts currently depend on call order after error.
- `engine/clip.rs::draft/remember` correctly copies under a short lock
  and checks engine identity and start. `Engine::preview` unconditionally
  publishes even when no window ran. A too-short request at a different
  start evicts a useful draft, and a concurrent short call can republish
  a stale copy. Same-start sequential testing hides this. Last writer
  need not have the longest prefix. This affects reuse. Publish only a
  newly produced hint, specify ordering and test interleaved completions.
  `engine/tests.rs::a_clip_remembers_the_last_completed_preview_of_one_start_and_engine`
  uses cancellation-call count as a speed proxy and retries every Err
  forever until Ok. Count model passes directly, fail unexpected errors
  and bound the cancellation sweep from a successful trace as in
  `decoding/tests.rs::it_can_be_cancelled_at_every_token`.
- `mel/spectrogram.rs::section` holds a try-lock over transform, pool
  waits and caller cancellation checks. Contention bypasses the cache
  with a complete extra calculation, poison clears it. `decoder.rs::advance`,
  `decoder/activations.rs::forward`, `pool.rs::dispatch` and
  `pool/region.rs::region` call cancellation under the pool turn with
  spinning workers. `cancel.rs` asks callers to be quick. Same-pool
  nesting has an owner path, but two callbacks entering each other's
  engines can wait for opposite turns. Use atomic cancellation inside
  exclusive work and poll arbitrary callbacks outside, publish prefixes
  after computation. Test concurrent bypass, panic, nested use and lock
  order with controlled barriers. No lint proves arbitrary callbacks
  nonblocking. `await_holding_lock` does not cover these synchronous calls.
- `token_model/scoring/rules.rs::InvalidScores::at`, `decoding.rs::probability`,
  `token_model/scoring.rs::Groups::normalise`, `search.rs::draw/Attempt::pick`,
  `batch.rs::Session::{new,next,verify}` and `error.rs::Scores` collapse
  invalid normalization, no mass and bad probability into window frame,
  depth and transient row. Row 1 can be prompt or beam, restarted draws
  share row 0 and compacted rows change meanings. Add phase, cause,
  attempt index and temperature without logits or words. Test Display
  and structured context for no-speech, draft, mixed and restarted errors.
- `decode_pair` retains pick errors until both finish, then left error
  wins. Setup and model pass errors return immediately. `Split::settle`
  propagates cancellation and swallows every other error into DecodeFailed,
  including future variants. Keeping the original is documented. Losing
  cause, side, work and the successful partner's evidence is avoidable.
  R `transcribe/filter.rs::Cleaner::clean` instead exposes RetryFailed
  with the error. Use one explicit speculative-error classification,
  attach a typed failure to recovery, test both sides, cancellation
  precedence and retained original. Skip remaining partner work once
  replacement is impossible if measurement semantics permit.
- `report.rs::WindowReport/Recovery`, `Session::finish`, `Split::find/settle`
  and `engine/windows.rs::transcribe_windows` omit span, actual advance,
  cut, rejection gate, entropy, no-speech and confidence for dropped
  text. NotAttempted conflates disabled and ineligible. A winning
  temperature cannot identify duplicate ladder positions. Fallback
  count includes speculative starts and successful pair work even if
  discarded. `Work` excludes failed pairs as documented in
  `brokkr.d/bench.toml`, and loses MelWork.cache_bypassed.
  `bench.rs::observe_windows/observe_cuts` add separate function pointer
  channels. Only B `windows.rs` uses the former outside tests. No in-tree
  non-test caller installs observe_cuts (engine tests do), so depth_db
  and the cut hook are test-only in practice. Fold both into ordinary
  structured observations and test aggregate counts against events.
  Do not infer that externally visible report fields are dead.
- `report.rs::Work::add_assign` and `TranscriptionReport::work` manually
  accumulate unchecked usize fields. Overflow is observable with public
  counters, repeated jobs or 32-bit totals. New fields can silently stay
  zero via Default. B `report.rs::Work` needs a serde mirror to keep
  dependencies out of the engine. Exhaustive destructuring and its schema
  equality test already tie it to `brokkr.d/bench_lib/report_schema.lua`,
  consumed by `brokkr.d/bench_lib/report.lua` and exercised by live and transcribe
  Lua fixtures. B `engine/rost.rs` and `live/clock.rs`, R Cleaner add work.
  Use checked wide counters and exhaustive aggregation, test nonzero
  contributions from each field and overflow. Distinguish unavailable
  failed work from zero. The transcribe Lua fixture allows one half though
  engine accounting adds two per pair.
- The scoped production engine has no direct printing, logging, exits,
  environment reads or wall-clock retry delays. Preserve that with a
  brokkr code-region text rule for output macros, clocks and direct
  environment access alongside Clippy's existing exit and var bans.
  R `transcribe/filter.rs::filtered` forwards final windows. R
  `live/dictation.rs` sends preview text through preview_text and work
  without window notes. D `stt.rs::decoders` separately loops over
  warmup windows. Its comment says it tries previews but calls only
  final_options. D `stt.rs::log` dumps a long Debug window at debug,
  including DecodeFailed, while a failed full retry warns and
  `log_failures` warns with dictation and piece. Ordinary notes lack
  that context, pass role and whether replacement won. Expose compact
  typed fields and a shared severity rule to D, distinguish warmup,
  preview, speculative and committed work. Test captured levels, context,
  bounded line size and actual warmup calls. Choosing useful wording
  still needs review.
- `report.rs::{TranscriptionReport,Transcript,Segment,WindowSegment}`,
  `decoding.rs::DecodedWindow`, `decoding/draft.rs::Draft`,
  `engine/windows.rs::Windows` and `options.rs` prompt and option Debug
  output expose text, vocabulary or reversible token IDs. D currently
  logs only WindowReport, which has no text. Keep that boundary with
  redacted Debug and sentinel tests. Engine README and `lib.rs`
  examples intentionally print text. B `windows.rs::whole/cleaned/pieces`
  prints entire segments, repeated texts and Debug reports, B
  `score/run.rs::run` prints prompts, keys and transcriptions even for
  routine counts. These diagnostic commands differ from explicit
  show-text in B `transcribe.rs` and `live/mod.rs` and digest-only timed
  output in B `report.rs::Verdict` and `main.rs`. Make content opt-in
  and incompatible with stored runs. Capture stdout and stderr on
  success and failure. A stable digest still reveals equality.
- B `windows.rs::pieces` duplicates B `live/mod.rs::complete_text`'s
  failure check and rendering, feeds before draining updates and can
  bail before explicit join. B `score/run.rs::transcribe` and D
  `stt.rs::run_file` drain concurrently. R `live/dictation.rs` has a
  finite update budget so long diagnostic inputs can be abandoned.
  B windows also discards RetryFailed while printing only a TooLong
  boolean, score clean ignores all notes. Share a drain-and-join runner
  with a typed error outcome. Test failed pieces and slow consumption.
  D `output.rs::spawn` then hands personal text to an unbounded typing
  queue and ignores send failure. Slow or lost typing can retain many
  dictations or discard them. Use byte-bounded delivery and report
  refusal by ID. Test with a stalled and disconnected consumer.

## Host and resource contracts

- `engine.rs::Engine::load` resolves ISA then opens the model then
  resolves threads. `cpu.rs::physical_cores/linux_cores/cpu_list` reads
  Linux /proc/self/status Cpus_allowed_list and
  /sys/devices/system/cpu/cpuN/topology/thread_siblings_list, counts
  distinct raw strings and caps by available_parallelism. Proc status
  can describe the main thread rather than the loading thread. Missing
  files, permission, unsupported syntax or non-Linux silently use
  logical availability, which itself falls back to one and may reflect
  a quota. Reversed ranges contribute nothing, enormous ranges expand
  into a Vec. No cache topology is consulted here. EngineOptions and
  engine README simplify this to physical or logical. D `stt.rs` and B
  `report.rs::compute` show the result without the reason. Inject a
  bounded topology reader, normalize sibling sets, report provenance
  and test missing, partial, malformed, quota and per-thread affinity.
  `cpu.rs::cpu_lists_parse` expects available_parallelism even though
  production tolerates its failure. Use injected values in that test.
- `engine.rs::EngineOptions::threads` accepts any NonZeroUsize.
  `kernels/mod.rs::Compute::new` passes it to `pool.rs::Pool::new`
  which calls Vec::with_capacity(threads - 1) and
  `pool/region.rs::Region::new` allocates a signal per worker before
  thread creation can return Error::Threads. usize::MAX panics on
  capacity, smaller extreme requests may exhaust memory. Validate a
  resource limit and reserve fallibly before starting workers. Test
  refusal without spawning. The engine's
  `bench.rs::Compute::with_level` uses the same path.
- `cpu.rs::supported` requires x86_64 AVX plus SSSE3 and SSE4.1, or
  additionally AVX2 and FMA. Engine README says AVX alone. Automatic
  detection degrades to scalar elsewhere, explicit unsupported levels
  refuse even before path errors. The compiler baseline can still
  require newer instructions. Keep the existing ordering test in
  `engine/tests.rs`, `reference/whisper-cpu.md` checks and
  `.github/workflows/sandy-bridge.yml`. The CPU test's Clippy exception
  reads ROST_TEST_KERNEL_LEVEL via var_os, absent means no expectation,
  empty or nonmatching values fail. No production copy found. B
  `transcribe.rs::counting_is_decoded_again_by_a_clear_margin` checks
  only detected vector levels and silently runs zero comparisons on
  scalar hosts. Include scalar or explicitly signal missing coverage.
  Test matrix coverage mechanically. Hardware representativeness remains
  a human judgement.
- `engine.rs::Engine::load` takes a caller path, `loader.rs::open`
  opens it against current working directory and `loader/file.rs`
  needs a readable seekable stable file. Missing access or seek fails
  with path and source, opening a blocking special file can wait.
  No search-owned home directory, install layout, timezone, locale,
  sibling checkout or production file write found. Resolve relative
  paths at the application boundary, offer a reader constructor for
  embedders. Test seek failures and supplied base directories. Engine
  README's relative example, R README's models path, D README and
  `config.toml`'s models/stt are caller conventions, not engine fallback
  paths. `loader/tests.rs::check_norwegian_model` and B
  `transcribe.rs`'s ignored counting test separately assume
  CARGO_MANIFEST_DIR/../../models/stt/nb-whisper-{size}-q5_0.bin.
  Missing fixtures fail when selected. B also requires repository
  brokkr.d/speech/counting.wav. Give the workspace fixture harness
  one explicit model root and test resolution. The existing brokkr
  model-tests-use-directory-overrides rule covers ONNX sites only.
- `engine/tests.rs::load` creates CARGO_MANIFEST_DIR/../../target and
  writes then removes whisper-PID-ThreadId.bin. That is Cargo's build
  location by convention, unrelated to the configured target directory.
  It assumes a writable two-level checkout even in packaged sources.
  A moved checkout or registry tree can fail or write in another tool's
  area. PID namespaces, reuse and stale paths can collide. fs::write
  truncates an existing file, cleanup is skipped on unwind and removal
  failure can obscure the load error. Use in-memory sample_model through
  `loader.rs::read` or ModelFile::open plus a shared engine constructor.
  Keep one file smoke test in a uniquely created fixture directory
  owned by the project test harness under the checkout, for example
  `crates/roest-whisper/test-scratch/`, using create_new and a cleanup
  guard. R `wav/writer.rs::recording` uses create_new and a guard but
  writes name-PID.wav in the crate root and ignores removal errors.
  D `config.rs`, `audio/tests.rs`, `playback/clip.rs` create tempdirs
  directly there too. Give each its own harness scratch directory.
  Text-lint target and manifest-root writes, test collision, unwind and
  read-only source with a supplied writable project fixture root.
- `engine/clip.rs::GrowingClip::append` retains all samples,
  `mel/spectrogram.rs::section` keeps the longest stable prefix for one
  start and allocates a scaled copy on each call. `mel.rs::log_mel`
  allocates for the whole clip before windowing. `engine/windows.rs`
  collects all reports and segments. `Engine::run` limits idle workspace
  count to one but allocates per concurrent call before pool serialization.
  `engine/pass.rs::Workspace` retains a second decoder after a split.
  The engine README's growing example repeatedly requests 0..len
  without rotation despite the clip rustdoc recommending pieces.
  Long-running input consumes unbounded memory and repeated full-prefix
  previews can do quadratic work. Offer bounded clip rotation, workspace
  admission and streaming output. Preserve whole-clip scale explicitly
  with a two-pass option. Test retained bytes, bypass and concurrency
  high-water marks. The synthetic `engine/tests.rs::sound` also narrows
  frame-derived counts to u16, so it fails beyond 6553 frames. Use a
  wide test counter for longer coverage.
- `transcribe_windows` asserts forward progress. `segments::cut` can
  advance just one position after an unfinished segment, so the same
  real frames may be decoded about 1500 times with full windows.
  This is bounded progress, not an infinite loop. `Attempt::pick` also
  keeps an arena and materializes all endings through the last depth.
  `engine/recovery.rs::words/recovers/retains` allocates strings and
  scans repeated spans and LCS quadratically without cancellation.
  `model.rs::Dims::validate` permits 65536 context and
  `loader/file.rs::LONGEST_PIECE` permits 1024 bytes per token.
  "A few hundred tokens" in `Text::avg_logprob` is conventional, not
  enforced. The original can be large even though credible halves
  have a rate check. Reject impossible retention by length before LCS,
  bound token, output, overlap and comparison work and check cancellation
  inside long comparisons. Test tiny advances and large synthetic pieces
  with injected budgets. Never silently skip speech to meet a budget.

No evidence of a superseded public search API from absence of in-tree
callers. `decode_window` and `Plan::for_model` are explicitly test-only
and used. `FirstWindow`, forced cuts and window observation have benchmark
callers. The constant zero temperature in `Path::finish` is overwritten
for draws, and zero also appears in `WindowReport`'s default and the
whisper.cpp adapter. Make initial versus sampled an enum carrying a
positive temperature and ladder index, converting to zero only at a
compatibility boundary. Test round trips. This removes a sentinel and
prevents an uninitialized report from posing as a successful greedy run.
