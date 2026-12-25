# Tooling review

Static reading of the working tree. No build, model download, transcription, test or benchmark run. The observations below distinguish code paths and checked-in examples from outcomes that would need a particular machine to reproduce. No claims about current runner availability, remote file contents or installed model bytes.

Paths below use B for `crates/rost-bench/src`, W for `crates/roest-whisper/src`, R for `crates/roest/src`, A for `crates/roest-dictation/src`, D for `brokkr.d` and G for `.github`. The five platform workflows are G/workflows/{linux,arm,macos,windows,sandy-bridge}.yml. Each item includes its enforcement mechanism. Where the judgement is empirical I say what a check can actually establish.

## What should own the work

I would rewrite the harness around three explicit inputs. A reviewed asset manifest identifies bytes, roles and provenance. A resolved experiment describes the exact audio source, engine plan, driver mode, clock, warmup and observation interval. An output type distinguishes a measurement safe to retain from an interactive inspection. Generate the pre-build tables and language-specific adapters from these inputs where possible. Keep independent test oracles independent. Put the file driver and the construction of dictation options where the app and benchmark can both use them. Neither library needs a dependency on brokkr, the app, serde or the machine running CI.

There is no inventory answering "what can I tune here?" D/bench.toml covers timed runs, B/{cli,score/run,windows}.rs add experiments, B/live/{clock,mod,screen}.rs define measurement policy, B/kernel.rs defines workloads, G/actions and workflows define resources, and the model and hardware tests have private environment contracts. reference/{tunables,whisper-tunables}.md cover the product, reference/{performance,whisper-omissions}.md record selected measurements. Make the experiment description printable before execution and include units, defaults, bounds, source, effective values, ignored settings, fingerprint and retention policy. Check a generated inventory against clap, TOML, test environment readers and the workflow matrix. No lint can decide which calibration is meaningful.

## Model identity and placement

### Model revisions and file hashes

G/actions/download/action.yml pins five SHA-256 values and URLs. D/bench.toml data.models and data.vad pin xxhash for small, medium and Silero. The small URL at revision e9bb5cb83cb74c96239fd506163aa97cff2fce4c and Silero v6.2.1 URL are comments there. Medium has no pinned source there. crates/roest-dictation/README.md uses moving main for small in both installation and the table, and for medium and large. crates/{roest,roest-whisper}/README.md point to model families. W/loader/tests.rs checks selected values in small, medium and large, no full file identity. B/transcribe.rs checks behavior on small. B/{encode,live/mod,windows,score/run,engine/rost,engine/whisper_cpp}.rs accept paths directly. The same basename can therefore name different bytes between install, CI, local tests, standalone score and brokkr.

Put revision, filename, role, size and both hashes in the asset manifest. Generate installer and runner inputs and verify both hashes on the same download in CI. Retain arbitrary model paths for exploration and record their actual identity. Never make the general library loader require the benchmark list.

### Topology fingerprints and trained weights

Silero has a third notion of identity. R/vad/file.rs KNOWN calls 0xf1f5_d315_aa77_10fb "5.1 to 6.2.1" and blanks weight payloads. R/vad/silero.rs hardcodes it again as evidence for the 6.2.1 golden file. It cannot identify that export. R/wake/{front_end,tests,fixtures}.rs likewise exercise structure, mutable weights and numerical outputs. Root README.md, both ONNX consumer READMEs, config.toml, G/actions/download/action.yml and D/bench.toml name specific versions or ranges for different purposes.

Give the supported topology a named constant and bind each golden to the exact external bytes separately. Test same topology with changed weights, and a manifest row for each supported export. The existing golden comparisons are useful independent checks, especially since the action never runs ONNX Runtime.

### Deployed model names

The five names are also a deployment contract. G/actions/download/action.yml writes models/wake_word/{melspectrogram,embedding_model,hey_jarvis_v0.1}.onnx, models/vad/silero_vad.onnx and models/stt/nb-whisper-small-q5_0.bin. See config.toml, A/config.rs default_models_dir, WordConfig::path_in, VadConfig::default and their tests, A/{wakeword,vad,stt}.rs, R/wake/front_end.rs MEL_FILE and ENCODER_FILE, R/wake/fixtures.rs JARVIS, R/vad/silero.rs, W/loader/tests.rs, B/transcribe.rs, D/bench.toml, D/bench_tests/{encode,transcribe,live}.lua and the installation README. The app appends .onnx even to an absolute classifier name, so copying the downloaded filename literally adds a second extension. Library README examples also use flatter paths.

Test resolving the checked-in config and extracted install example against the manifest, including dotted stems, absolute paths and a supplied extension. A/config.rs shipped_config_parses only deserializes. Distinguish a stem from a complete path in the type.

### Which config wins

Where files are found differs too. A/config.rs Config::load/read uses an explicit file exclusively, else absolute nonempty XDG_CONFIG_HOME or absolute HOME/.config, then cwd only for a missing installed file. Paths are config-relative, classifier paths relative to models_dir. A/env.rs preserves non-UTF-8. crates/roest-dictation/README.md installs unconditionally under ~/.config even when absolute XDG_CONFIG_HOME points elsewhere. A/lib.rs help omits XDG. README.md and brokkr.toml bin/program.live don't force the checkout config. G/transcribe.sh explicitly does. A developer can edit the checkout and test installed settings or the reverse.

Give installation and launch the same resolver, report the selected path and source, and table-test explicit missing, unreadable, empty, relative, non-UTF-8, XDG plus HOME and cwd cases. Avoid reading home variables when an explicit file wins.

### Download and replacement failures

The install block says four files but downloads five. Its wget -O can truncate an existing good model before failure, while -P can leave a new numbered sibling and the old active word. No checksums or fail-fast guard for a failed cd. G/actions/download/action.yml fetch similarly writes the final path before checking it. curl retries even permanent errors five times with no total transfer or size budget beyond job timeout. Its string switch downloads Whisper only for exact true and silently accepts typos as false.

Stage under a unique installer-owned directory on the destination filesystem, validate all required files, publish a complete set and clean failed stages. CI should own a fresh per-job model directory and explicitly hand it to tests and generated config. Validate the switch, cap time and sizes, test interrupted download, bad hash, bad input, existing set and repeated install. Keep SHA tooling differences in the one action.

### Fixture roots and environment overrides

R/wake/fixtures.rs model_dir and R/vad/silero.rs tests::model separately choose nonempty var_os ROST_TEST_WAKE_MODEL_DIR and ROST_TEST_VAD_MODEL_DIR, else manifest directory plus ../../models/{wake_word,vad}. Relative overrides follow the test process cwd. They bypass clippy.toml with local allows for good dependency reasons. W/loader/tests.rs check_norwegian_model and B/transcribe.rs counting_is_decoded_again_by_a_clear_margin instead always climb to models/stt. B/corpus.rs tests and B/transcribe.rs also climb to D/speech. A packaged crate's grandparent can be a registry directory. A relocated test binary still uses its build host's paths.

Provide an explicit fixture root, role overrides including STT and a documented empty/relative policy. Resolve once in the test harness. Generate dependency-free test helpers into the published crates if sharing source would break packaging. Extend brokkr.toml model-tests-use-directory-overrides beyond four named files and literal ONNX spellings, ban direct manifest-relative model reads elsewhere, test from a different cwd and from unpacked packages.

### Successful skips in selected tests

Missing is success even on an explicit request. R/wake/fixtures.rs installed/model/front_end return None, R/wake/tests.rs word_loader_names_the_failed_model only does its first assertion, wake_word_matches_onnx_runtime, wake_word_chunking_and_reset_preserve_the_embedding_windows and word_loader_distinguishes_weights_from_operations return early. all_installed_words_give_a_score separately handles missing directory and zero matches, treats every other lowercase .onnx as a classifier, including unrelated exports, and ignores uppercase extensions. R/listen/words.rs jarvis skips word_held_across_a_front_end_error_only_rises_again_after_reset, word_scores_do_not_depend_on_how_the_audio_is_cut and word_scores_follow_the_callers_clock_across_resets. The chunking test even reloads on every size. R/vad/silero.rs silero_gives_what_onnx_runtime_gave and streams_do_not_affect_each_other_and_forget_bad_audio do the same. Skip messages go to captured stderr. Linux, ARM, macOS and Windows ignored sweeps do not request uncaptured output. Download validation catches a missing download but cannot prove the test opened it.

Use ignore as the opt-out, make selected fixtures required, split local classifier discovery from the fixed suite and keep the invalid-mel assertion unconditional. Test a missing override, empty directory, partial set and permission error. Read once instead of try_exists followed by open, and name the path on metadata and classifier failures.

### Ignored Whisper checks

W/loader/tests.rs the_norwegian_model_loads_{small,medium,large} fail when explicitly run without files. B/transcribe.rs counting reads the clip then silently runs zero model checks on scalar. It loads once per supported vector level with automatic threads even though D/bench.toml calibrates six. No workflow runs these four ignored tests. Linux already has small and vector instructions. ARM and Sandy also have small.

Run the applicable small tests explicitly, give scalar an explicit applicability result, and expose optional medium/large lanes with checked prerequisites. Assert a nonzero execution count per expected level. Document the selections beside the ONNX recipe in README.md. The model-free test command and a successful transcription do not establish retry margin or loader bit patterns.

### Golden shape validation

R/vad/silero.rs golden comparison uses zip and increments compared by the expected state size even if the row was short or long. Duplicate valid frame indices can replace another. It asserts 60 probabilities and five rows but does not assert the actual number of frame comparisons. R/wake/tests.rs checks used row lengths but ignores extra rows. R/{vad,wake}/golden.txt, the manifest includes and the test-local signal generators, tolerances and indices form one fixture.

Store generator/version, runtime, model identity, exact shape and unique frame IDs with each golden. Reject truncated, extra, repeated and nonfinite data in parser tests. Preserve independent expected numbers. R/vad/silero.rs describes two seconds but emits 60 * 512 samples, 1.92 s. Use FRAME_SAMPLES and a pinned signal digest.

## Which program is measured

| Entry and implementation | Effective experiment | Mechanical check |
|---|---|---|
| A/commands/run.rs, A/{listener,microphone,stt,output}.rs | Listener, configured words and endpoint, nonblocking push, no previews, one-second final warmup, typing | Use this as a named profile with fake devices and a recording. Assert effective settings, drops and output. |
| A/live_test.rs and brokkr.toml program.live | Listener, displays previews, no typing. Not the benchmark named live. | Test both aliases and print source and preview mode. |
| A/commands/transcribe.rs, A/stt.rs run_file, G/transcribe.sh | Whole, configured VAD threshold, no previews, warmup, one detector frame per feed, concurrent reader. | Compare with file profile on the same config and clip. |
| B/live/{mod,clock}.rs, D/live.lua and D/bench_lib/live_replay.lua | Whole, default threshold, previews always on, no wake, endpoint silence, submit, cancellation word, typing or explicit warmup. Paced blocking feed. | Add listener/push and no-preview profiles. Record the selected mode and compare final and overflow behavior under a scripted load. |
| B/score/run.rs How::Live, B/windows.rs pieces | Whole, default threshold, no previews, feed whole slice in one-second batches, no warmup. Windows trims first and drains late. | Drive all file modes from one tested runner with an explicit batching policy. |
| B/score/run.rs Raw and Clean, B/windows.rs whole and cleaned | Whole clip as a single engine input, with native window planning, optional cleaner, no quiet-piece omission. | Compare each with a direct engine/cleaner call and label the mode in the result. |
| B/transcribe.rs and B/engine/{rost,whisper_cpp}.rs | Fixed context for every window, raw result, no VAD or cleaner. fit-then-full times both and joins both outputs with newline. | Test actual calls and contexts on a short clip, a multi-window clip and a short remainder. Include call count and separate verdicts. |
| B/encode.rs, W/engine/first_window.rs | Whole spectrogram, one fixed first window, no decoding, even for audio too short to transcribe. | Compare first decoder state or first logits against an ordinary prepared pass outside the timer. |

### Startup and typed output

D/bench.toml, B/main.rs, B/live/mod.rs and B/score/run.rs describe variants as what rost types. Even --clean alone lacks the driver. Actual typing can include gap markers, suppress an all-failed result and be changed by ydotool and layout as the program README says. None of these measurements observe keystrokes. A/stt.rs decoders says it tries the previews too but only calls transcribe with final_options. A/commands/run.rs starts capture before model loading and warmup, so startup can fill the bounded A/audio.rs queue on a slow host. Benchmark startup never exercises that.

Separate decoded, rendered, submitted and observed output. Test the warmup call trace and a delayed startup with a fake source.

### Prompt construction and language

A/stt.rs options/prompt, A/config.rs vocabulary, R/transcribe/policy.rs, B/cli.rs live_options, B/transcribe.rs calls, B/score/run.rs run_options and D/bench.toml data.prompts differ. Config trims entries, validates them, joins with comma-space and adds a period. The tools pass raw prompt strings, including a words preset without that terminal period. Score takes language from fasit.json, other speech benches and windows take policy Norwegian even on synthetic English. Config can override beam and language. B/live and windows cannot select those overrides.

Share a resolved policy builder including a vocabulary constructor, preserve a separately named raw prompt experiment, test resulting tokens and language for all entry points. Record a safe prompt ID. The same trained model with a different prompt is a different experiment.

### Fixed contexts and the short tail

B/cli.rs Window::fixed, B/transcribe.rs ContextMode, B/encode.rs and W/engine/windows.rs TailPolicy::plan make both timed fit and full disable pause planning on the first call. The second fit-then-full call is AudioContext::Full via R/transcribe/policy.rs and can use the new cut, even if both lengths equal 1500. D/bench.toml explains fixed length and unconditional retry but comparing that mode as two identical full calls is now unsafe. W/engine.rs, CHANGELOG.md and reference/whisper-omissions.md describe why.

Compare fixed and adaptive plans explicitly and regression-test a 30.25 s input with a pause. Record planned spans and advances.

### Mutable tail experiments

B/cli.rs Tail::set and W/bench.rs set_tail_policy maintain the same discrete 0/50/100/300 mel-frame table, with force combinations and names, while W/engine/windows.rs owns the 1 s default. W/bench.rs accepts any Frames then asserts, so an external bench caller can panic and force at zero is meaningless. B/windows.rs mutates an engine through all tails then runs pieces under the last one only. B/score/run.rs changes shared state through Arc::get_mut after earlier decoders must have gone away. It can return a lifecycle error. In fact --live --tail and the pieces part cannot exercise the cut with R/segmentation.rs and R/transcribe/policy.rs current 28 s piece limit. reference/whisper-omissions.md confirms this.

Reject or identify inert combinations, make the experiment a typed per-plan option, test order independence, current default and invalid values.

### Cropping before diagnosis

B/windows.rs speech uses its own eight-frame roll, any single above-threshold frame, whole frames only, and resets Silero for every slice. R/vad/{silero,policy/clip}.rs use a padded tail, minimum speech, silence grouping and 300 ms default padding. R/segmentation.rs uses yet another decision for quiet pieces. Even the pieces comparison first removes audio and restarts VAD.

Make this an explicit crop mode, print original and retained offsets for all emitted times, test partial frames, silence, one-frame spikes and no-crop parity. Its start, kept, window, segment and cut clocks currently have different origins.

### Decoder capacity in encode

W/decoding/plan.rs reserves max(beam, fallback.batch_size()), W/options.rs defaults to five retries with batch cap eight. W/engine/{pass,first_window}.rs both call Engine::stream but FirstWindow passes only beam. B/encode.rs at beam 1 prepares one row where production with fallback prepares five. Default beam 5 agrees. W/engine/tests.rs a_first_window_is_made_ready_whatever_the_clip only checks callback count.

Share a prepared plan, test widths below and above the ladder, and declare a new timing version if the work changes.

### Pass timing boundaries

B/engine/rost.rs reuses W/engine.rs spare workspace after the first pass. B/engine/whisper_cpp.rs creates a fresh state inside every timer, clones params, collects segments and lossy strings and joins them. State destruction falls outside pass_us but inside process wall. Rust options and C++ parameters are prepared outside passes. B/encode.rs includes the mel callback's vector push in pass time. B/windows.rs observe_windows prints synchronously inside whole and cleaned timings, pieces includes feeding, scheduling and cut output but stops before join. Terminal speed and run order affect these comparisons.

Give allocation, destruction, preparation, observation, cold and warm costs explicit boundaries, buffer observation outside timers and test with fake stages and clock. Keep separately labelled native lifecycles where reuse cannot be equivalent. No test proves a fair speed comparison.

### Native parameter translation

B/engine/whisper_cpp.rs parameters checks the literal ladder against W/options.rs, uses 0.2 increments, greedy best_of 1 or patience -1, native window advancement, repetition and retries. It installs process-wide logging hooks and uses default context parameters. B/transcribe.rs checks capabilities again after reading the WAV. D/transcribe.lua validates neutral keys before build, then omits unsupported flags. A prompt key named none with nonempty text would be dropped for C++ and sent for Rust.

Keep the external API translation and explicit refusal, test actual parameters and empty mapping, not just acceptance in the two Rust tests. Put global hook setup at process entry for that backend. Capture safe load and native error detail. Verify native CPU/backend configuration against the reported build.

### Stochastic comparisons

D/bench.toml and reference/whisper-omissions.md warn that wider C++ search samples and later windows can reuse context. Both B/engine implementations reject any varying pass, while --show-text forces a new single pass. An allowed stochastic configuration can fail the benchmark and the rerun need not explain the original.

Separate deterministic acceptance from distribution measurements. Report distinct output counts and seed control or lack of it, test a varying fake engine. Keep beam 1 and fallback off as a distinct comparison. A digest establishes neither correctness nor identical work.

### Failure context per pass

B/engine/rost.rs "work changed between passes" omits pass, counters and differences. Its decode errors lack pass and first/retry context unlike C++ full, whose segment conversion errors still lack pass/index. B/encode.rs and B/live/mod.rs omit pass or replay index on failure. B/windows.rs errors can omit start, length and tail. B/score/run.rs adds item name but often relies on preceding stdout for model and variant.

Use one context wrapper per operation with safe IDs, pass, phase and changed counters. Force failures in later passes and inspect the error chain.

## Replay, timing and failure accounting

### Pacing and backpressure

B/live/clock.rs sends every overdue frame before reading one update, then timestamps receipt. R/live/dictation.rs feed waits in 1 ms sleeps for the 30 s audio budget. A/microphone.rs push reports overflow and cuts instead. Under backlog the replay can block its own observer, inflate ages and final latency, miss changes before the nominal end, or cause ConsumerLag. B/live/screen.rs LCS and optional printing run on that same thread.

Split producer, timestamped observation and subsequent metric calculation. Record lateness, refused samples and which clock produced each timestamp. Test a stalled consumer and delayed producer against scripted deadlines. Keep an explicitly lossless mode for file measurements.

### Replay clocks and deadlines

B/live/clock.rs Clock and B/live/mod.rs accept any finite slowdown >= 1. Multiplying elapsed seconds and then microseconds can overflow to infinity. Nonfinite JSON numbers become null, confused with missing observations or rejected by Lua. Slowdown also accelerates pacing, VAD, queue and observation pressure relative to audio, not just Whisper. After EOF recv_timeout uses u32::MAX seconds and retries forever.

Inject a monotonic clock and wait strategy, bound slowdown and observation times, add a progress deadline with last sample/job in the error and a process watchdog for an unjoinable driver. Test late, disconnected, extreme and stuck runs. A target-host speed estimate needs measurements on that host.

### Dropped diagnostics and repeated failures

B/live/clock.rs allocates 65536 diagnostic slots per replay and only drains after join. R/live/dictation.rs Owner::complete uses try_send and counts drops. Long runs can lose data and fail only at the end. Early exits on failed final, abandonment or disconnect skip the explicit audit. Completion::diagnostic discards the error on JobOutcome::Failed. A failed speculative job that later succeeds still fails this bench, while B/score/run.rs, B/windows.rs and A/stt.rs tolerate recovery. R/live/preview.rs, R/live/text.rs and Owner::drive/schedule can immediately retry a failed preview on unchanged input, as R/live/listener/tests.rs a_failed_preview_is_asked_for_again demonstrates. A persistent error can spin even with no new audio. Aggregate diagnostics as they arrive, preserve causes and separate failed attempts from lost finals.

Limit attempts per range until input changes. Test repeated failure, successful retry, a tiny queue and all terminal paths.

### Invisible retries

R/transcribe/filter.rs Cleaner::clean can keep the first text on RetryFailed. A/stt.rs warns. B/score/run.rs Clean discards every note, B/windows.rs cleaned only tracks TooLong and prints a second try even if it failed. Live, windows pieces and score live use R/live/dictation.rs Settings::default notes sink. W/report.rs Work counts recovery failures but loses MelWork.cache_bypassed and cannot represent a failed cleaner retry.

Add explicit attempted/succeeded/failed counters and a strict scoring mode. Test injected retry failure with usable first text. Preserve product fallback and make degraded results visible.

### Failed pieces and terminal results

B/live/mod.rs complete_text, B/windows.rs pieces and A/stt.rs log_failures implement three failure policies. The first two interpolate the first error, losing its source chain despite crates/roest-whisper/README.md guidance. The app warns per gap with Display. A/commands/transcribe.rs can return success with a gap, or without Done if no abandonment was observed. B/score/run.rs adds partial speech to the error. R/transcribe/text.rs already owns failures and render.

Provide a checked complete result preserving piece index and source, plus explicit partial rendering. Test empty, all failed, mixed, missing terminal event and nested causes. Keep A/stt.rs GAP_MARK and remove the production duplicate in B/score/run.rs. R/transcribe/text.rs tests, R/live/dictation/tests.rs, crates/roest/README.md and reference/dictation-filtering.md use the literal as examples or independent expectations.

### Update budgets and long files

B/windows.rs pieces and crates/roest/README.md file example feed all before reading. A/stt.rs run_file and B/score/run.rs feed concurrently but choose different chunk sizes. R/live/dictation.rs budgets only Text, R/live/text.rs can publish committed text even without previews. Long growing prefixes can exhaust the byte budget before the reader starts. Other events including Done with text, repeated lost/cancel/end control messages and R/live/listener.rs pending sessions have no equivalent channel bound. R/segmentation.rs Boundary retains the audio prefix. Dropping Updates makes Owner::send silently fail after publish charged bytes with no receiver to release them.

Give a file runner ownership of draining, terminal counts, stopping and joining. Bound or coalesce queued control, terminal and session data, refund failed sends and test long input, disconnected readers and slow workers. The README microphone example also ignores shown.join failure.

### Thread creation failures

R/live/dictation.rs start_with and Owner::run expect owner and worker creation. B/score/run.rs and A/stt.rs scope.spawn can panic too. A thread-poor host can abort an otherwise valid request. W/pool.rs returns a useful Threads error on spawn but allocates from unchecked NonZeroUsize before that, including Vec::with_capacity(threads - 1) and W/pool/region.rs signals. An extreme EngineOptions.threads can panic.

Use checked resource plans, fallible allocation and startup acknowledgement with teardown on partial startup. Test injected failure at each creation.

### Which screen changes count

B/live/mod.rs Replay::live restricts gaps, ages, updates, words_erased, max_erased and revisions to receipt by audio end. withdrawals counts all changes. B/live/screen.rs compares committed and tentative separately, skips range-only and gap-only changes, and sums bytes excluding the separating space. Moving the same words to committed can count as an update. R/live/dictation.rs publish also considers gaps. A/live_test.rs Display::show ignores gaps but later compares committed_with(GAP_MARK) and join. R/live/mod.rs Snapshot owns ranges and gaps.

Define one visible representation and observation interval or report both intervals. Test status-only changes, gap-only, trailing withdrawals, a separator disappearing and a final after EOF. Preserve the distinction between revision LCS and scoring edit distance.

### Timing units and missing data

B/live/mod.rs human report omits work and revision counts and displays NaN for missing times. JSON uses null, rounded floating microseconds and machine busy time. Human busy percentage uses scaled time and can include trailing cancelled work beyond Done in the numerator. B/report.rs micros truncates Duration and saturates. D/bench.toml describes busy time and upper median, reference/performance.md uses selected observations. Compute one typed summary with named units, interval and missing values, test even medians, rounding, trailing cancellation, zero and one update, and render both from it. A percent needs the same interval on both sides.

## Scoring and growth

### Seconds to samples

B/score/run.rs items and B/windows.rs at duplicate Duration::try_from_secs_f64, as_millis, usize conversion and multiplication by SAMPLE_RATE before division by 1000. Sub-millisecond samples disappear despite "exactly". A representable duration can overflow the multiplication, on 32-bit after about 268 seconds, panicking with checks or silently selecting another span without them. Windows also adds before clamping.

Validate finite positive lengths and nonnegative offsets before loading models. Convert once with checked wide arithmetic and declared sample rounding. Test a one-sample offset, 300 seconds with a simulated 32-bit bound, NaN, huge and out-of-range values.

### Empty and overlapping comparisons

B/corpus.rs Key permits empty lists and duplicate files. the_committed_clips_match_their_key checks language and loads listed WAVs only. It never checks the expected set, duplicates, or B/score/align.rs Reference::new on real accepted spans. B/score/run.rs joined drops starts with fewer than two clips or more than one second of spare time per gap, even an exact single-clip fit. It cycles at most once, excludes only byte-empty text and weights overlapping starts and repeated lengths repeatedly. An impossible length among several disappears silently. Zero items prints zero errors and skips even opening each Whisper model.

Reject empty experiments and duplicates by default, print coverage and exclusion reasons per requested length, test single, empty, whitespace, no-fit and mixed lengths. Validate the shipped key and the five NPSC files as a set in a build test.

### Accepted and ignored words

B/score/align.rs words splits on non-alphanumerics then lowercases without Unicode normalization. occurrences uses exact case and punctuation on the original. ignore strings split into individual words and are removed only from the hypothesis. Reference::joined unions ignores across clips. A word ignored in one clip but required in another is removed even from a perfect joined transcript. Empty accepted forms intentionally allow deletion, punctuation-only forms can do so inadvertently. Current D/speech/fasit.json has no ignores.

Define the ignore operation as optional aligned insertions or reject ambiguous keys, test an exact self-score, multiword ignores, accepted forms crossing boundaries, decomposed letters and ties. Preserve separate human choices about equivalence. No lint determines correct dialect variants.

### Reconstructing accuracy

B/score/run.rs Counts::print gives substitutions, deletions and insertions without a reference-word denominator, individual join breakdown or mode labels. The default tail, live model, threshold, cleaning and corpus identity are absent. Item names round length to two decimals and list only first file plus count. reference/performance.md gives words per hundred and reference/whisper-omissions.md reports historical populations and acceptance rules. The totals alone cannot reconstruct those rates.

Emit versioned structured summaries with normalization policy, denominator convention for alternatives, durations, sample offsets, clip IDs, exclusions and effective plan. Test reconstruction from a tiny corpus. Historical numbers stay dated.

### Corpus memory and alignment work

B/corpus.rs load/load_clip, R/wav/mod.rs read, R/vad/silero.rs load and R/wake/fixtures.rs model read entire inputs before rejection. In particular a WAV with a small valid RIFF and huge trailing data costs the whole file. B/score/run.rs holds every decoded clip, then materializes every joined waveform and text for all lengths. Joining every start can cost quadratic sample space. B/score/align.rs retains the whole reference and does edit work for each alternative. B/live/screen.rs erased can do quadratic work on an early correction.

Add per-file and aggregate byte/sample, alternative and computation budgets before allocation. Keep the preflight identity guarantee with immutable inputs, store joins as ranges and stream one at a time. Test large declared sizes, repeated joins and early edits under small limits.

### Input file assumptions

B/corpus.rs FileName validates a lexical component using host rules, so a backslash can be a name on Linux and a separator on Windows. A symlink can point outside the advertised folder. Reads of a pipe or a device can wait or grow forever. B/{encode,transcribe,windows,live/mod}.rs and W/loader.rs open also rely on local ordinary inputs, with the latter requiring seek.

Define whether corpus membership is lexical or physical, require portable names and regular files for reproducible datasets, validate opened inputs and test aliases, links, special files and changed paths. Do not impose the corpus layout on general user file APIs.

### Run size and report memory

B/{encode,transcribe,live/mod,kernel}.rs accept NonZeroU32 passes/count and NonZeroU16 threads. Encode keeps two Duration arrays and two converted arrays, B/engine/{rost,whisper_cpp}.rs retain every duration, live retains every change per replay and every pass summary. B/report.rs materializes another JSON string and D/bench_lib/report.lua decodes it whole. Nonzero is no practical resource bound. B/kernel.rs checks count * team only after starting the pool. Even a serial kernel starts the unused workers. Estimate work and report bytes before loading or spawning, check multiplication there, stream or cap samples and reject impossible combinations.

Test maximum values and the full D/bench.toml calibration table. D/bench.toml six-round examples multiply expensive defaults far past a single run. Show rounds x arms x estimated time per host before locking. No static check can pick the right number of rounds for a measured spread.

### Validation order

B/live/mod.rs validates the JSON single-recording condition after loading both networks and preparing decoders. B/transcribe.rs opens audio before rejecting unsupported flag combinations. B/windows.rs loads both models before validating numeric ranges. Score checks joins after decoding the corpus and may emit partial comparisons before a later invalid model or prompt.

Separate pure validation, asset validation and execution. Test refusal precedence with nonexistent models and invalid options. Mark partial comparisons incomplete.

## Measurement channel and privacy

### Private answers and partial text

B/main.rs describes a digest-only contract for timed runs. B/score/run.rs unconditionally prints prompt, keyed answer and transcript, including for private folders, and puts text.render("[...]") in an anyhow error on incomplete live results. That travels to stderr. B/windows.rs always prints segments, cleaned and joined text. B/transcribe.rs --show-text and B/live/{mod,screen}.rs --show-text are explicit. The latter conflicts with --json and main.rs tests that.

Make score default to counts and windows to structural diagnostics, require explicit disclosure for text and prompts, and never include partial speech in errors. Test stdout, stderr, failure chains and serialized records with unique canaries. Raw text can also reach retained argv via score and transcribe --prompt. Support a private input handle. No digest makes a private utterance anonymous.

### Captured environment

D/bench.toml capture_env records `OPENBLAS*`, `GGML*` and `WHISPER*`. This can collect unrelated tokens, paths or prompts with matching prefixes and misses relevant execution settings outside them, for example OMP_NUM_THREADS and build CPU flags.

Keep a reviewed allowlist of safe performance variables and normalized build metadata. Check config for wildcards and run a fake capture with a sentinel. D/speech/fasit.json and G/transcribe.sh concern public corpus speech. Keep an explicit public-only allowlist for CI output, never infer it from a .wav extension.

### Output ownership and closed pipes

B/report.rs print centralizes JSON only. B/main.rs schema, B/transcribe.rs, B/live/{mod,screen}.rs, B/score/run.rs and B/windows.rs use print!/println! directly. Closed pipes can panic, and huge prompts, answers, Debug windows and repeated live text make unbounded lines. Screen and raw transcript output can contain terminal controls. A/lib.rs report::line has the same panic behavior, A/live_test.rs say duplicates it while show/erase discard errors. A/stt.rs uses tracing, the harness uses anyhow termination and C++ hooks.

Use fallible injected writers with separate measurement, diagnostic and explicitly private display methods. Make pipe closure a deliberate CLI result, escape control characters for humans and bound summaries. Deny clippy::print_stdout/print_stderr outside adapters, test a broken writer and captured channels. Readability still needs review.

### Which fields can be retained

D/bench_lib/report.lua copy allowlists names and work strips unknown keys. But B/report.rs schema derives presence from default nulls, no types or bounds. Any value under a known field can be copied, including nested text in pass_us, jobs or build. D/{transcribe,kernel}.lua and D/bench_lib/live_replay.lua return unchecked text/output as verdicts. Even raw speech satisfies presence. Unknown future Rust fields automatically become recorded after regeneration unless UNRECORDED is edited. work accepts any number and a missing Rust-engine work object passes.

Make retention opt-in by typed field, bound build identifiers and lists, require a 16-lowercase-hex verdict or the specific "no text" sentinel where appropriate, and enforce finite nonnegative integer counts with engine-specific nullability. Test hostile values inside known fields as well as existing unknown-field tests. Validation after capture cannot undo raw subprocess output, so retain the Rust-side boundary too.

### Contradictory reports accepted by Lua

D/encode.lua checks pass_us length but not mel_us length, element types, best time or parameters. D/transcribe.lua checks pass count and Rust cache only. D/bench_lib/live_replay.lua checks replay count but not slowdown, thread settings or relationships. D/kernel.lua checks neither requested ISA nor count. D/bench_tests/kernel.lua accepts count 9 for softmax configured at 2500000. D/bench_tests/transcribe.lua accepts best_pass_us 900 with minimum 1001 and the short/full/12-thread override still reports window samples, fitted context, six threads, beam five and fallback true. D/bench_tests/live.lua null tests leave other metrics from a busy replay. These are concrete accepted inconsistencies.

Check request against response, lengths, extrema, ordering, updates versus timings, even recovery halves, cancelled <= jobs and valid team sizes. Convert contradictory fixtures to negative tests. B/report.rs needs to carry the missing effective settings, including kernel name, weights, preview settings and context mode, to permit those checks.

### Schema generation and versioning

B/report.rs SPEECH_SCHEMA and KERNEL_SCHEMA, generated D/bench_lib/report_schema.lua and lua_manifest_matches_serialized_reports are a justified boundary and a good byte check. It does not detect changed meanings, type-only changes, a required field made optional through Default, or a missing version bump. B/report.rs Work exhaustively destructures W/report.rs Work, a useful compile check, but W/report.rs AddAssign is another manual list. D/bench_tests/{encode,kernel,live,transcribe}.lua duplicate versions and field fixtures.

Add serialized examples from real Rust values, contract diffs against the previous schema and tests summing every counter. Enforce LF for the generated file on CRLF checkouts. Preserve the zero-dependency engine by keeping serde in the harness.

### Historical kernel reports

D/kernel.lua version 1 adapter infers used threads by count division and keeps the old schema value. Missing or malformed counts can give a Lua arithmetic error or a fractional team. D/bench_tests/kernel.lua covers two good cases.

Keep this deliberate --commit compatibility while old comparisons are supported. Check integrality, range and exact multiple, record original schema and migration, test bad v1 and unknown versions. D/bench_lib/report.lua currently strips report_schema, so stored records lose that distinction.

### Comparisons across revisions

D/bench.toml versions transcribe 7, encode 3, live 4 and kernel 2 track work independently from schema. With --commit the working tree's timing version labels historical code. Its own changelog says builds before 2569791 scale by 32767 instead of 32768 for identical file hashes. Historical verdict drift is real even though current B/wav.rs forwards R/wav/mod.rs. Pin a workload identity from resolved parameters, input conversion, observed samples, harness revision and calibration. Refuse or visibly partition incompatible comparisons.

Test with equal bytes and different scaling. No rule can infer semantic equivalence from a name.

### Build and model identifiers

B/report.rs build keeps historical "rost-whisper, Avx2" style, compute uses W/cpu.rs lowercase level plus threads, A/stt.rs logs separate fields, B/engine/whisper_cpp.rs includes version and system info. D/bench_tests/{encode,live,transcribe}.lua imitate these strings. The Rust build string identifies no revision, profile, compiler baseline, model or linked backend.

Keep historical formatting in a renderer, test stable spellings, carry structured metadata and distinguish requested from observed thread counts. A/vad.rs already logs Silero::file_fingerprint in the same 16-digit format as B/digest.rs. Use it in score/live/windows records too. The FNV algorithm is already shared through R/digest.rs, protected by brokkr.toml and B/digest.rs vectors. Keep independent known-answer literals, test the two formatters or share a display type.

## Workload definitions, kernels and test oracles

### Pre-build parameter contracts

D/bench.toml speech/window/replay and kernel params must exist before the binary builds and across commits. B/cli.rs offered and bench_toml_offers_exactly_the_values_the_commands_take compare enum lists and kernel names. replay_defaults_match_the_driver checks margin and wait. benchmark_defaults_follow_the_transcription_policy checks beam bounds, beam, margin and fallback but supplies fit itself and inherits other defaults. B/main.rs benchmark_inputs_are_required checks required flags, not ranges or forwarding. B/kernel.rs checks scalar parsing of counts.

Extend these tests to every resolved default, dependency between flags and recording pass table. Compare the default engine weights and cache with W/{engine,loader,kernels/key_values/audio}.rs. B/score/run.rs also spells on and f32 separately, its options test excludes cache. D/bench.toml margin is u16, W/units.rs Positions parses usize for B/{encode,transcribe,score/run}.rs, live uses u16. Full still requires margin but ignores it. Validate effective domains, label saturation and suppress comparisons of inactive parameters.

### Warm files and argument forwarding

D/{encode,transcribe}.lua and D/bench_lib/live_replay.lua each duplicate warm-file selection in preflight and binary_with, flag construction, measured mode, pass extraction and count errors. The warm-cache requirement refuses inaccessible files and presumes brokkr page cache support. It says nothing about cold startup.

Consolidate input lists and speech invocation policy, keep validation before build and assert exact warm sets and measurement status in all three tests. D/bench_tests/{encode,transcribe,live}.lua pin paths, six threads, 430960 samples, default counts 130/50/2 and selected overrides before argv is visible. Independent expectations are justified by the static mock API. D/bench_tests/kernel.lua v1 repeats calibrated counts too. Generate response fixtures from reviewed workload data while retaining independent argv assertions. Check complete argv as tokens across platforms. Concatenated strings in live and kernel tests depend on quoting, order or separators and can miss extra flags.

### Frozen workload shapes

D/bench.toml data.kernels, B/kernel.rs Kernel, Dims, team and measure maintain names, shapes, dispatch, threading and counts separately. The CLI equality test covers the names only. Small 12 layers/12 heads/768, medium 24/16/1024, vocab 51865, audio 1500, five beams, text 32/400 and prefill 224 are frozen workloads. W/model.rs SMALL test, W/loader/tests.rs Norwegian expectations, W/lib.rs WINDOW_POSITIONS and R/transcribe/policy.rs DEFAULT_BEAM describe real configurations.

Keep those independent of versioned workloads. Generate names and dispatch from typed case descriptions, fingerprint shapes, seeds, cache representation, warmup and team. Require a new name/version when they change. Tests should check the model claims behind the names. W/decoding/plan.rs allows 223 user tokens for a 448-token context plus a previous-text marker. The synthetic 224-row causal case has no actual tokenization.

### Kernel dispatch coverage

B/kernel.rs every_kernel_runs_and_gives_the_same_on_more_threads exercises six of 25 names. Two more tests cover reduced encoder cases. Adding a case to both lists can leave its real dispatch untested. only_kernels_with_a_pool_get_the_threads checks two cases and team defaults every future variant to pooled. The last repeat alone supplies the verdict.

Iterate ValueEnum variants with reduced shapes, explicit exhaustive team assignment, finite/nontrivial outputs and one versus several repeats and threads. Schedule a separate full-shape check. W/bench.rs exposes low-level caches and matrices with layout and shape preconditions. W/kernels/key_values.rs Cache::new and begin assert capacity and ranges, and W/kernels/key_values/audio.rs all asserts nonempty. Carry checked shapes and layout witnesses in the bench API or keep unchecked adapters private. Test invalid sizes and cross-layout misuse.

### Setup and measured work

B/kernel.rs setup_us includes pool creation, setup and teardown outside repeat up to report construction, excludes output hashing. feed_forward_encoder explicitly primes scratch while others vary in first-use cost. Gelu and softmax include input copies and attention_audio_layers walks all layers. D/bench.toml count is scaled by team, so wall comparisons across threads change work.

Specify the timing boundary per case, report normalized per-repeat time and actual warmup count, test counter behavior. D/bench.toml attention-encoder runs decoder attention, attention-encoder-v2 runs encoder attention. The older one is a deliberate historical control with a different verdict, not evidence about today's encoder. Keep it marked as such and enforce case metadata in comparisons.

### Physical core discovery

W/cpu.rs physical_cores counts distinct raw thread_siblings_list strings from /sys/devices/system/cpu/cpuN/topology for CPUs in /proc/self/status Cpus_allowed_list, capped by available_parallelism. Missing, restricted or malformed inputs silently fall back to logical/quota count, or one on API error. The process leader's affinity may differ from the calling thread. Equivalent sibling lists with different spelling can overcount, empty strings can collapse cores, reversed ranges silently contribute none and cpu_list eagerly expands arbitrary ranges. cpu_lists_parse expects a successful API even where production degrades.

Inject topology and quota sources, parse bounded normalized sets, report selection reason, test missing/empty/reversed/partial and asymmetric affinity. D/bench.toml's "one thread per physical core" is conditional as crates/roest-whisper/README.md acknowledges.

### Thread counts and cache placement

D/bench.toml defaults six speech threads and one kernel thread, B/{encode,transcribe,live/mod,windows,kernel}.rs take explicit counts, B/score/run.rs and A/stt.rs take automatic defaults. W/pool.rs includes the caller, B/engine/whisper_cpp.rs can report only requested threads, and CI RUST_TEST_THREADS controls harness parallelism alone. No enforced equal placement or cache sharing follows from matching counts. W/kernels/buffer.rs uses 64-byte Line and 32-byte Bf16Line, W/pool/region.rs aligns Signal to 64. W/kernels/key_values/audio.rs stores rounded bf16 in f32 on scalar. Different cache lines, cores, quotas or L3 domains can change contention and apparent memory savings without changing results.

Report effective layout, affinity, backend and topology when observable. Retain existing compile-time size assertions and compare same-host, same-plan runs. No lint establishes equivalent host load.

### Instruction selection and coverage

W/cpu.rs supported requires AVX plus SSSE3 and SSE4.1, and AVX2 additionally FMA. The short "AVX alone" descriptions in crates/{roest-whisper,roest-dictation}/README.md and CHANGELOG.md omit the former requirements. W/bench.rs Compute::with_level refuses unsupported levels, but choosing scalar or AVX cannot lower compiler baseline. reference/whisper-cpu.md explains this. W/cpu.rs the_best_level_is_detected reads var_os ROST_TEST_KERNEL_LEVEL directly, treating empty as an explicit mismatch unlike model directories. Without it W/kernels/tests.rs vector_levels/vectors and B/transcribe.rs can be vacuous.

Generate the support matrix, test feature combinations and malformed expectation values, require per-level coverage in known lanes, record target flags separately from runtime dispatch.

### Repeated deterministic inputs

W/{reference,kernels/tests,mel/tests}.rs and B/kernel.rs repeat xorshift 13/17/5, the seed multiplier 2654435761 with low bit set (mel uses the seed-one result), signed high-half selection and division by 32768. R/vad/silero.rs has a separate initial state and different mapping. R/wake/tests.rs and W/loader/tests.rs use the multiplier in different signals. A/vad.rs synthetic_probe uses float sine pseudo-noise, a different portability contract.

Share the identical deterministic stream under cfg(test or bench), keep the golden signals and quantized scale choices independent, and assert known bits for each. W/reference.rs, W/kernels/{tests,matrix}.rs duplicate bits. W/{reference,mel/tests,loader/tests,kernels/tests}.rs wrap compute with slightly different ISA and thread defaults. Consolidate test support with explicit parameters and one equality test. No dependency back to roest is needed.

### Independence of the reference calculation

W/reference.rs claims no sharing with the real pass. Plain::new uses production dequantize, Tiny::encode uses real Mel::after/copy_to, positions and norms are shared with constructed weights. A common unpacking, framing or layout error can agree. W/kernels/q5_0.rs, W/mel/tests.rs and W/loader/tests.rs do give separate checks.

Keep independent f64 attention, convolution, GELU and epsilon 1e-5 versus W/kernels/mod.rs. Add a tiny independently decoded fixture from bytes through logits and intentional fault tests. W/reference.rs assert_close divides by the global absolute maximum, so exact all-zero output fails with 0/0, and a large component relaxes all smaller ones. Plain::times and add silently zip mismatched lengths. Assert dimensions and finite values, use a documented absolute floor with relative tolerances and test zero and mixed-scale rows. W/{encoder,decoder/tests}.rs consume those bounds. W/kernels/tests.rs uses absolute tolerance instead. Which tolerances are acceptable is empirical.

### Test builders and synthetic scores

R/onnx/graph.rs tests::field encodes a one-byte key while R/vad/file.rs tests::field varint-encodes both key and length. The first fails for larger field numbers.

Share a test-only protobuf fixture writer with independent boundary vectors at 15/16 and 127/128. R/listen/{listener,recording}/tests.rs, R/live/{tests,listener/tests,dictation/tests}.rs and R/vad/policy/{endpoint,clip,cut}.rs repeat synthetic 0.9/0.1 speech/quiet scores and selected endpoint values. The live listener uses 90 s before speech, listener tests one-frame limits, recording tests two seconds, product defaults in R/vad/policy/endpoint.rs are 2 s/250 ms/5 s/300 s. Use named scenario builders based on explicit overrides, check the intended frame boundaries. Keep independent tests of actual defaults including config.toml and crates/roest-dictation/README.md.

### Sample and frame constants

R/audio.rs and W/lib.rs each need 16000 because the engine has zero dependencies and roest can omit transcribe. A const assertion already connects them with transcribe. W/lib.rs sets 160 samples/frame, two frames/position and 30 s. W/mel/tests.rs repeats 480000, W/{loader/tests,model,vocab,token_model/scoring/tests,kernels/tests/attention}.rs and B/kernel.rs use 1500 or boundary indices, W/{engine/tests,mel/tests}.rs use a 512-sample offset independent of R/vad/mod.rs. B/engine/whisper_cpp.rs test spells 16000. R/wake/mel.rs 512 is a different model window.

Keep independent format vectors but derive durations elsewhere, check unit conversions and grids across crates in B. D/bench.toml and B/live/mod.rs help repeat 20 ms and 32 ms. Test these against W/units.rs and R/vad frames. The old conversion mismatch is precisely why independent byte vectors matter.

### Forwarders and unused benchmark exports

B/wav.rs only re-exports two functions, used by B/{corpus,transcribe,encode,windows,live/mod}.rs. D/live.lua delegates to D/bench_lib/live_replay.lua, whose only script caller is now live after removal of live-clock documented in D/bench.toml. Both layers have callers but own no separate policy.

Inline or give them the shared validation duties above. W/bench.rs load and Model re-exports have no B consumer, W/loader.rs load still has tests. W/bench.rs observe_cuts, CutObserver, W/engine/windows.rs observe_cut and W/engine/pause.rs depth_db have tests in W/engine/{tests,windows}.rs but no B caller, even B/windows.rs uses only observe_windows. Connect them to a real diagnostic or narrow to tests after checking external consumers. A build inventory can flag bench exports with no harness use, it cannot prove external disuse. No evidence warrants deleting public library functionality or the v1 adapter solely from local call counts.

## Files, recordings and test hosts

### Test writes in source and build trees

W/engine/tests.rs load creates ../../target and writes whisper-PID-DebugThreadId.bin with fs::write, then manually removes it. That assumes writable Cargo output at a fixed location even with a custom target directory. From an unpacked registry crate the grandparent can be Cargo's registry/src. A stale name is truncated, separate PID namespaces can collide and a panic leaks the file. R/wav/writer.rs recording creates limit-PID.wav and partial-PID.wav in the crate root. create_new avoids truncation but stale names fail and Fixture::drop discards cleanup errors. A/config.rs explicit_config_resolves_paths_and_rejects_unknown_sections, words_share_a_directory_but_allow_absolute_model_paths and explicit_path_takes_priority_over_installed_config, A/audio/tests.rs the_dump_is_a_wav_file_of_what_was_heard and A/playback/clip.rs stereo_files_become_mono_at_their_own_rate, oversized_wake_sound_is_refused and other_files_are_refused create tempdirs directly in package sources too. Read-only sources fail, writable dependency caches are polluted.

Use W/loader.rs read with Cursor and in-memory seekable WAV sinks for most tests. For path tests give the test runner ownership of an explicit project-local ignored `data/test/<run>/<case>` root, fresh exclusive names and RAII cleanup with a checked success path. Keep this separate from ongoing bench iterations. Ban test writes derived from CARGO_MANIFEST_DIR or target, test read-only source, relocated output, collisions and interrupted cleanup. A/audio/dump.rs correctly needs a sibling temporary file for replacement on the same filesystem, inside the test-owned directory for tests.

### Ambient negative fixtures

R/wav/mod.rs assumes cwd lacks "no such file.wav" and Cargo.toml is a readable non-WAV. R/vad/silero.rs similarly uses "no such file.onnx" and its own source. W/loader/tests.rs a_file_that_cannot_be_read_is_not_a_bad_model assumes a missing sibling and directory read failure. A/playback/clip.rs other_files_are_refused assumes "no such file" in cwd.

Use controlled missing and invalid fixtures under the owned test root and check error kind. B/{cli,kernel,report}.rs, A/config.rs and A/pulse/tests.rs compile checkout files into tests. A/playback/clip.rs every_promised_format_can_be_decoded reads six tone files at runtime. Check the fixture inventory and test with cwd containing decoy names.

### Workflow scratch files

G/transcribe.sh makes target and truncates target/transcription.txt and target/transcription-log.txt, independent of CARGO_TARGET_DIR. Concurrent runs can read each other's answer or logs. The script retains both on success and failure.

Put them in a unique job-owned RUNNER_TEMP directory, or the project test runner's scratch when invoked locally, with cleanup on all exits. G/workflows/sandy-bridge.yml already uses RUNNER_TEMP for control.c and control, reused serially. Isolate each control, handle expected crash artifacts in that same owned directory and disable core dumps for probes. Enforce a shell write-path rule and parallel invocation test. Never use Cargo output as generic scratch.

### Regenerating recordings

D/speech/{make,npsc}.sh both cd beside the script, use ffmpeg -y and overwrite canonical tracked clips one by one. A later failure leaves a mixed corpus. Both repeat mono 16 kHz PCM16, bitexact and metadata switches. make requires lavfi flite and slt. npsc requires realpath, trusted positional input and a specific 48 kHz stereo sitting. Neither verifies source identity, exact duration or output. Both are mode 100644 despite the npsc.sh direct usage comment. Multi-line single-quoted flite text passes backslashes/newlines to the filter parser.

Use a shared checked conversion recipe and explicit shell invocation, verify original digest and cut metadata, record tool versions and input text digest, stage candidates under corpus-maintainer-owned `data/speech/<run>`, promote reviewed new names only. Test refusal on wrong source, failed conversion, incomplete set and byte drift. Different ffmpeg/flite versions can yield different bytes, so committed bytes remain authoritative.

### Corpus membership and identity

D/speech/NPSC.md, npsc.sh and fasit.json cover five clips, D/bench.toml data.recordings covers short/window/long NPSC plus four English clips from make.sh. East and south are score-only, English timing-only. G/transcribe.sh fixes one filename and an expected phrase separately. D/speech/NPSC.md says update digest on replacement while D/bench.toml and both scripts require a new name for different bytes. Three NPSC clips have both FNV and xxhash because score accepts any folder without brokkr. B/corpus.rs checks only FNV on listed clips.

Generate both from one inventory with roles, assert all nine filenames, formats, sample counts, cut durations and shared identities, check the smoke phrase against the public key, require rename/version on changed bytes. D/bench.toml window is 430960 samples per Lua fixtures, about 26.94 s, short of the 28 s policy limit despite "all one window can hold".

### Tracked audio and device captures

.gitignore allows every WAV under D/speech, despite its comment about made-up speech. It ignores recordings/ and selected extensions, but a private fasit.json, transcript, AAC, FLAC, Ogg or other capture outside recordings can still be added. Existing A/playback/clip/tone.* and A/pulse/sources-{pipewire,pulseaudio}.bin are tracked independent fixtures even where ignore patterns match.

Use a tracked asset allowlist with provenance and a build check for additions, extract only needed properties from real server captures and review changes for device identifiers. A/pulse/tests.rs already shows local device names. No automatic rule proves a recording or free text is public.

### Real hardware tests and retries

A/audio/tests.rs a_real_server_is_heard and A/playback/player.rs a_real_server_plays can touch the user's default microphone and output when selected by an include-ignored pattern. The former comment mentions both ROST_TEST_INPUT and ROST_TEST_OUTPUT but only the playback test reads output. Both convert invalid UTF-8 to absence despite A/env.rs preserving it. ROST_TEST_SECONDS silently defaults to three on invalid encoding, accepts zero and is parsed after device enumeration. The capture test installs a process-global tracing subscriber with init, lists every device, prints each retry, and peak is only the last chunk's peak. Its inner 500 ms reopen loop ignores the outer deadline forever, unlike A/microphone.rs 2 s shutdown-aware retry and repeated-cause suppression.

Require explicit real-device selection, resolve and validate before I/O, use a scoped subscriber and one deadline-aware retry policy. Test invalid bytes, zero, unplug, blocked receive and persistent loss with a fake clock. Keep hardware tests separate from ordinary substring runs and redact device inventories unless requested.

### Session and cookie discovery

A/pulse/discover.rs Server::discover, socket_paths and cookie apply to both hardware tests. Machine ID comes from /etc/machine-id then /var/lib/dbus/machine-id, read failures disappear. Nonempty PULSE_SERVER wins, only local paths or matching tagged unix addresses survive. Otherwise PULSE_RUNTIME_PATH/native, XDG_RUNTIME_DIR/pulse/native, /run/user/<real uid>/pulse/native and /run/pulse/native are tried. PULSE_COOKIE is strict, implicit XDG_CONFIG_HOME/pulse/cookie, HOME/.config/pulse/cookie and HOME/.pulse-cookie skip all errors and bad lengths, then 256 zero bytes. Unlike A/config.rs relative roots can be used and HOME is tried even with XDG. An isolated server test can use unrelated real home credentials or connect to the normal session. A/pulse/connection.rs requires Unix sockets, SO_PASSCRED and at least wire::VERSION 14.

Give hardware tests an explicit server, cookie policy and environment snapshot, classify unavailable paths separately from malformed files without printing bytes, test each precedence case and refusal. Keep the two applications' different XDG rules explicit.

### Kernel, process and filesystem assumptions

A/audio.rs uses Linux CLOCK_BOOTTIME, A/audio/tests.rs stream normally uses the real clock even for a fake server. A/ydotool.rs uses memfd_create, a shared seek offset, PATH ydotool and process signals. Its tests use PATH sh, cat, wc, sleep, /dev/null, SIGKILL, exit 2, a 60 s test limit and 50 ms versus sleep 1. Missing syscalls, process restrictions or utilities cause refusal or test failure. A process reading all bytes need not type them. The tests never exercise ydotoold, /dev/uinput, the input group, US layout or the 1.0.4 timing assumption. The app README documents limitations.

Add explicit capability probes and separate opt-in integration tests, a controlled child fixture and fake clock for timeouts. The child inherits stdout as well as stderr despite the comment that output goes to the log. Route bounded diagnostics deliberately, test both streams. A/config.rs absolute path tests and A/audio/tests.rs exact mode 0600 also require Unix semantics, a permissive enough umask and same-filesystem replacement. Test a restrictive umask and assert privacy separately from owner access.

### Fake server deadlines

A/pulse/fake.rs connected sets a 5 s read timeout only. send/send_bytes write_all can block, finish joins without deadline and loses panic payload, and setup or client errors can drop the handle unjoined. A/pulse/tests.rs playing_sends_only_what_is_asked_for_and_waits_for_the_end accepts any command as the terminal drain. a_server_that_hangs_is_given_up accepts any error. A/audio/tests.rs audio_lost_under_load polls ended every 5 ms without deadline, rest accumulates until an error, a_microphone_that_stops_without_a_word_is_lost sleeps a quarter of 400 ms and compares against the production 2 s timeout. A/playback/player.rs uses 90 percent of nominal 22050 Hz playback with timing starting before connection setup. Slow setup can mask early completion.

Give the fake server bounded reads, writes, accumulation and teardown, preserve original errors, assert specific commands and timeout kinds, use barriers or the existing capture clock injection, time drain separately. Test a silent, oversending and nonreading peer.

### Protocol constants and reply fixtures

A/pulse/fake.rs repeats 16000 and 2048 while A/pulse/record.rs derives them from SAMPLE_RATE and Frames::ONE, A/lib.rs CHUNK_SAMPLES and A/pulse/wire.rs SAMPLE_BYTES. A/pulse/{tests,wire}.rs check literal 16000, 32 ms and computed fragment size. Fake Auth returns 35 and discards the requested version. A/pulse/tests.rs lists are recordings for protocol 14. A/pulse.rs Refusal::from_code and Display separately map numbers, with two fake errors spelling 5.

Keep independent wire vectors and test auth body, old server and every known plus unknown code. Derive ordinary fake defaults from one spec and make intentional mismatches named overrides. Distinguish fake LIMIT from production SERVER_LIMIT, both five seconds, so their timeouts cannot race.

### Timing-sensitive tests

W/pool.rs sleeping_workers_come_back spins until three sleepers and uses an unbounded four-way barrier. payloads_that_panic_when_dropped_do_no_harm and a_caller_waits_for_a_slow_worker_and_keeps_its_own_wakeups depend on barrier scheduling, the latter also on 20 ms sleep and a 4 s cutoff for a 5 s park. R/live/dictation/tests.rs drain and owner_panic_stops_input repeat 5 s per receive, allowing endless progress to prevent timeout. A/stt.rs only_failed_pieces_warn_with_their_cause writes to a pipe before reading, safe only while output fits.

Use bounded test process lifetimes, absolute deadlines, explicit phase notifications and an in-memory subscriber. Test a stalled worker and large log. RUST_TEST_THREADS=1 does not serialize the workers themselves.

### Locks and callback order

W/pool.rs dispatch holds turn across caller execution and worker completion. W/pool/region.rs region extends that through the body, with OWNER and IN_TASK guarding nesting. The lock serializes shared publication by design.

Preserve exclusive publication but forbid blocking external callbacks inside that interval, exercise nested cancellation and concurrent engines with a timeout. W/engine/tests.rs overlapping_calls_can_both_return_their_workspace relies on polling spare from a cancellation callback, and an_engine_and_a_clip_can_be_shared_between_threads only checks Send + Sync. Add a controlled two-caller test. A/playback/player.rs play holds PlaybackStop while formatting and logging errors, Drop needs it to stop playback and calls shutdown under it. Extract state first and release before I/O, test a blocked writer during shutdown. No ordinary await_holding_lock lint covers synchronous waits.

### Diagnostic levels and thresholds

A/vad.rs VadDiag uses info for routine three-second summaries, A/wakeword.rs WordDiag debug for the same cadence via A/lib.rs DiagWindow. A/commands/probe.rs discards wake diagnostic totals and prints VAD frames over a local 0.05, wake over named 0.01 or a rise. A/vad.rs synthetic_probe repeats each signal 30 times and reports only the last probability, substituting zero on empty. reference/tunables.md lists only the wake print threshold.

Use a common diagnostics policy with named probe cutoffs, summarize failures and partial windows, distinguish no data from zero, test level and count with a captured subscriber. Which events merit routine info still needs operator review.

## Build, checks and shipping

### Release versions and dependency edges

Cargo.toml workspace.package owns 0.1.0 and all four manifests inherit it. crates/roest/Cargo.toml repeats =0.1.0 for the optional engine. crates/roest-dictation/Cargo.toml repeats it twice despite R/lib.rs re-exporting the exact engine. crates/rost-bench/Cargo.toml uses unversioned paths and enables bench. Cargo.lock also records workspace versions. crates/roest/README.md shows both a loose and exact requirement. CHANGELOG.md and AGENTS.md specify coordinated release.

Use workspace.dependencies for the exact paths and shared anyhow, clap, serde, serde_json and toml requirements, preserve consumer-specific features. Check normalized packaged manifests and changelog against workspace version and tag. Keep exact registry requirements in distributed packages. The extra direct app edge can go if imports use the re-export, bench feature activation still needs an explicit owner.

### Native comparison dependencies

The virtual workspace uses crates/* and no default-members. A root build brings whisper-rs with openblas even for score or schema via crates/rost-bench/Cargo.toml, B/main.rs and B/engine/whisper_cpp.rs. Root README.md documents this. .cargo/config.toml supplies Debian x86_64 pthread BLAS_INCLUDE_DIRS workspace-wide unless the environment wins, including a preexisting empty value. README.md names generic libopenblas-dev, G/workflows/linux.yml installs libopenblas-pthread-dev and libclang-dev assuming C++ and cmake already present. Other distributions, BLAS variants, cross builds or missing native tools can fail before pure Rust measurements.

Move native comparison to an optional feature or separate runner and limit build environment to that job. Test pure Rust commands on a host without native dependencies and preflight the native variant. Record actual variant and versions. A dependency rule should confine whisper-rs and native build dependencies to that adapter.

### Dependency and lint coverage

brokkr.toml dependency_rule protects direct edges of three crates only. The manifests promise no C, C++ or native library tree, while direct allowlists alone cannot detect transitive build scripts or linkage changes. Root Cargo.toml lints require opt-in by members. A new crates/* member can miss both.

Check resolved per-target dependency and feature graphs, package links and actual build/link inputs for published targets, explicit exceptions for platform runtime interfaces, and require lints and publication policy for every member. Distinguish test/dev and production closures. clippy.toml forbids process exit and raw env reads but not alternate APIs, suppressed cleanup errors, expect on operator input or output outside adapters. Require narrow reviewed exemptions, compile-fail examples and failure tests. A lint alone cannot establish error quality.

### Limits of source text rules

brokkr.toml textlint module boundaries match selected crate:: paths in directories and segmentation.rs. Aliases, super paths, re-exports, includes and new module roots can escape them. no-crate-source-modules covers one attribute spelling in A, no-global-pipeline-atomics only A/lib.rs and A/output.rs, one-fnv1a-offset-basis only one hex prefix. The model rule misses joined directories and new tests.

Keep cheap rules and add resolved import/feature graph checks and positive and negative fixtures. R/lib.rs suppresses dead_code and unused_imports for the ONNX module for single consumers. Check combined and separate configurations, avoid broadening suppressions.

### Feature combinations and doctests

crates/roest/Cargo.toml feature graph, R/lib.rs gates, crates/roest/README.md table and G/workflows/linux.yml standalone list repeat the six feature names. transcribe is enabled indirectly by live. The standalone loop checks compilation only. R/lib.rs includes README doctests whenever live is on, yet two examples use roest::wav and live does not imply wav. A live-only doctest selection can fail while all-features and the loop pass.

Gate examples by their actual feature requirements or split them, derive matrix from the manifest and test docs and unit targets for each supported subset. W/lib.rs includes its README under doctest. brokkr.toml rustdoc and the separate doc commands in AGENTS.md cover different checks. Keep explicit doctest coverage.

### Profiles and instrumentation

brokkr.toml without-bench lint sweep, bin.debug and test.debug, Cargo.toml dev opt-level 3 for both libraries, D/bench.toml four release profiles and G/transcribe.sh release package selection create several binaries. G platform tests enable all features even without B, including bench hooks, Sandy tests --lib --release. A release transcription deliberately excludes bench, but does not run the entire suite under shipped features. crates/{roest,roest-whisper}/README.md and R/lib.rs, W/lib.rs repeat profile instructions because downstream roots own their profiles.

Check profile snippets in docs and run a no-bench library test lane plus explicit instrumented lane. Record assertions, target flags and feature set for timings.

### Package contents and discovery

The three publishable Cargo.toml files repeat source, README, LICENSE and THIRD-PARTY-NOTICES allowlists. Only the app disables automatic target discovery. A new src/bin file in a library can therefore become part of its published surface. LICENSE entries are symlinks to the root and require checkout/package behavior that follows them. roest adds both golden files. roest-dictation includes Rust test sources but excludes their root config, Pulse replies and tone inputs by design, so an unpacked test build cannot compile those include macros and would lack decoder fixtures. G/workflows/linux.yml packages and builds but does not assert archive inventory or test unpacked fixtures.

Make repository-only tests separate targets or ship the necessary fixtures, explicitly declare all intended targets and check actual archive paths, license bytes, notices and buildability outside the checkout. Test with symlinks disabled. No automatic check decides legal adequacy.

### Minimum Rust version

G/actions/rust/action.yml correctly derives minimum patch zero from workspace rust-version and verifies rustc release and host. Its sed pattern assumes a single line in one exact TOML spelling anywhere in the file. Harmless indentation or comments can fail, or an unrelated matching table can supply the value. The three crate READMEs still spell 1.97 independently. The action maps six OS/architecture pairs by hand and assumes Bash, sed, grep, rustup, runnable toolchain, writable rustup home and GITHUB_ENV. Unlisted hosts refuse. Parse the workspace table with a TOML reader, compare to Cargo metadata, check doc minimums, host matrix, CRLF, comments and patch releases.

Keep minimal toolchain installation in runner-owned rustup storage. Cargo registry and build artifacts belong to Cargo. No project file should be added to those caches.

### Workflow policy copies

All five platform workflows duplicate checkout SHA 3d3c42e5aac5ba805825da76410c181273ba90b1, persist-credentials false, contents read, toolchain and download steps, -Dwarnings and one test thread. Four repeat RUSTDOCFLAGS and ignored roest commands. Linux/ARM timeouts are 45 minutes, macOS 20, Windows 30, Sandy 90. Matrix kernel expectations are repeated as G/transcribe.sh arguments on Linux, ARM and Sandy. G/workflows/release.yml manually enumerates all five.

Consolidate common jobs and pass one kernel expectation to tests and smoke. Keep platform-specific limits and dependencies explicit. Check checkout pins, permissions, runner/host/kernel rows, release inclusion of every intended workflow and documented exclusions. A new ignored roest hardware test would currently be swept in by --ignored, so select a declared fixture suite.

### Emulator assumptions

G/workflows/sandy-bridge.yml deliberately uses Ubuntu 24.04 instead of the other Linux jobs' 26.04, for the older guest baseline. It repeats qemu-x86_64 -cpu SandyBridge in runner and control, x86_64-unknown-linux-gnu in target and runner key, expects Linux status 132 and assumes gcc and apt qemu-user. It checks AVX success and AVX2/FMA/F16C/BMI1/BMI2 failure, not every instruction or code path. No ignored roest sweep there, yet the shared action downloads both wake bases and Jarvis as well as required VAD and small. macOS/Windows use just ONNX.

Select assets by job, share emulator definition, verify negative controls and expected dispatch for both targets. Keep reference/whisper-cpu.md native and cross checks separate. A CI pass cannot establish speed on real Sandy Bridge or coverage of unexecuted code.

### Transcription smoke contract

G/transcribe.sh assumes repository cwd, Bash, config.toml, public npsc-short.wav, a release binary and log formatting under NO_COLOR=1 and RUST_LOG=info. A/lib.rs init_tracing and A/stt.rs decoders own that human line. A quote, color or field-name change can fail a correct build, and any matching substring anywhere in the combined cargo stderr passes. grep -i depends on locale and the two-word substring can pass with unrelated additions or omissions. It duplicates the phrase in the success condition and error. It cats all logs and speech before deciding status and collapses failures to exit 1.

Resolve checkout explicitly, require a known level, consume a structured compute record and checked complete result, keep a named public smoke expectation and deterministic locale. Test wrong level, noise in stderr, gaps, nonzero exit and empty output. Keep the narrow phrase smoke separate from accuracy scoring.

### Release evidence

G/workflows/release.yml is manual and publishes nothing. It does not execute brokkr.toml dependency/text rules, clippy.toml, D/bench_tests Lua contracts, local CPU checks in reference/whisper-cpu.md, publication dry run or verify a later publish/tag against the checked SHA. AGENTS.md assigns these separate steps to the operator. G/workflows/linux.yml tests locked packages while crates/roest-dictation/README.md installation allows fresh dependency resolution.

Test both locked and fresh install in isolated runner-owned roots, record all local and hosted outcomes keyed to clean commit, and gate a release checklist on matching SHA, versions, notices, dry run and changelog. Preserve manual dispatch and publication. A passing job on a moving branch alone cannot prove the released artifact was checked.

## Evidence limits

The tests cited are source-level evidence of expectations, including accepted contradictory mock responses. No historical timing was remeasured. The model hashes were traced to their consumers, not recomputed from installed or remote assets. No sibling checkout, timezone-dependent scoring rule or need for a system-wide model installation appeared in the scoped paths. Host-specific behavior above follows the branches, file locations and tool assumptions in this tree.
