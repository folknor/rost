# Hygiene hunt: wake

Scope: `src/wakeword.rs`, `src/embedding.rs`, `src/enroll.rs`, `src/dtw.rs`, `crates/rost-wake`.
`src/detect.rs` is read too, since it is the only consumer of enrollment data and DTW.
Findings are not ranked. Each one ends with how the fix could be enforced.

## The big one: enrollment and DTW do not reach the product

- `EnrollmentData`, `dtw` and `detect::run` are used only by the `enroll` and `detect`
  subcommands. `WakeWords` (the live path, via `listener.rs`) loads only openWakeWord ONNX
  classifiers through `WakeWordConfig.model`. Nothing in `Config` can name an enrollment, and
  `listener.rs` never sees a DTW distance. AGENTS.md lists "Custom word enrollment: record
  samples, extract embeddings, DTW matching" as a key concept and the `Enroll` help text says
  "enroll a custom wake/submit/cancel word", but an enrolled word can never wake, submit or
  cancel anything. The format versioning (`ENROLLMENT_FORMAT_VERSION`, four versions of history),
  the threshold calibration and the atomic save all serve a side tool.
  Decide: either wire enrollments in as a second detector kind behind `WakeWords` (a `Detector`
  trait or enum with the same rising-edge semantics, configured from `Config`), or treat
  `enroll`/`detect`/`dtw` as an experiment and move or delete them. As it stands it is
  code that is not load-bearing, plus a doc claim that is not true.
  Enforcement: once wired, a test that loads a config naming an enrollment and drives
  `Listener`; until then nothing can enforce it.
- `detect.rs` and `enroll.rs` measure different things. Enrollment calibrates the threshold
  as the worst whole-take vs whole-take DTW distance (+0.05). Detection takes the minimum over
  every suffix length from `min_len - 3` to `max_len + 3` of a sliding window. A minimum over
  many candidate windows is systematically lower than the single comparison the threshold was
  measured on, so the saved threshold is looser in use than it was calibrated to be (more
  false accepts). The calibration policy and the matching policy should be one function used
  by both. Enforcement: a test that calibrates from takes and then detects each held-out take
  with the same code.

## 1. One value, one owner

- Models directory default `"./models/wake_word"` is spelled three times: `config.rs`
  `default_models_dir`, and the `--models-dir` defaults of `Enroll` and `Detect` in `main.rs`.
  These have already diverged in effect: `enroll` and `detect` ignore
  `config.wake_word.models_dir` (they load the config anyway, for audio and VAD), so a user
  who moves the models in `config.toml` gets the live path reading one mel/embedding pair and
  enrollment reading another, or failing. Since enrollment embeddings are only comparable when
  produced by the same extractor files, this is a correctness hazard, not just tidiness. Fix:
  CLI flag is `Option<PathBuf>` that overrides the config value; the default lives only in
  config. Enforcement: text rule (grep for the literal outside `config.rs`) or a test that
  `Cli` with no flag resolves to the config value.
- Test copies of the same path: `src/embedding.rs` test joins `CARGO_MANIFEST_DIR` +
  `models/wake_word`; `crates/rost-wake/src/tests.rs` uses `CARGO_MANIFEST_DIR/../../models/wake_word`.
  Must be duplicated across crates (no shared test helper crate), but nothing keeps them in step.
  Could be one env var or one `const` in a dev-only helper. Enforcement: text rule.
- The enrollment directory `"enrollments"` plus `format!("{name}.json")` is spelled in both
  `enroll::run` and `detect::run`. One function `enrollment_path(name)` (or a configured
  `enrollments_dir`) owned by `enroll.rs`. Enforcement: make `EnrollmentData::load`/`save` take
  a name, not a path, so the path cannot be spelled elsewhere.
- Sample rate 16000 is spelled as a literal in `enroll.rs` (`total_samples as f32 / 16000.0`)
  while `audio.rs` owns a private `SAMPLE_RATE`. rost-wake assumes 16 kHz (HOP = 80 ms,
  stride 160 = 10 ms) but has no constant saying so. Main and pipeline repeat `16_000.0` many
  times. Fix: a public `SAMPLE_RATE` (arguably in rost-wake or a shared audio-format module)
  and a duration helper. Enforcement: text rule against `16000`/`16_000` literals outside
  the owner.
- FNV-1a with its offset basis and prime is implemented three times: `rost-wake/src/file.rs`,
  `rost-vad/src/file.rs`, `rost-bench/src/digest.rs` (the last spells the prime
  `0x0100_0000_01b3`, the others `0x0000_0100_0000_01b3`: same value, different spelling).
  The "blank float tensors then hash" routine in rost-wake's `file::fixed` says "As in
  rost-vad", i.e. it is a known copy. Both library crates already depend on rost-onnx, which
  is the natural owner of `Model::fingerprint_without_weights()`. Enforcement: a dependency or
  text rule (the FNV constant appears only in rost-onnx).
- The 3-second diag interval is hard-coded in `wakeword.rs` (twice: the `Duration` and the
  `"(3s window)"` message string) and restated in AGENTS.md. Make it one const and have the
  message take it as a field. Enforcement: none beyond review; the doc copy is unenforceable.
- `HISTORY = SAMPLES - HOP` (480) is described in `rost-wake/src/lib.rs` ("480 samples
  retained"), `src/embedding.rs` and AGENTS.md ("1760 samples, 480 of them history"). The
  numbers are derived, fine, but the docs restate them. Relations between `SAMPLES`, `HOP`,
  `FRAMES`, mel `WINDOW` and the literal stride `160` in `mel.rs` are not asserted:
  `FRAMES == (SAMPLES - WINDOW) / 160 + 1` and `HOP == FRAMES * 160` hold today by arithmetic
  only. Enforcement: `const _: () = assert!(...)` in rost-wake, and name the stride.
- Threshold range rules: `classifier_threshold` checks manifest cutoff in `0..=1`;
  `Classifier::read` checks verifier threshold in `0..=1`; the config `threshold` is never
  checked at all (NaN, 5.0 or -1 accepted, giving a word that never or always fires). The
  enrollment DTW threshold range `0..=2` is spelled in `from_arrays` (`.min(2.0)`), in `parse`,
  and implicitly in `dtw.rs` docs ("2.0 for opposite"); the CLI `--threshold` override in
  `detect` is unchecked. Fix: a `Probability` newtype (rost-vad already has `Threshold` doing
  exactly this for VAD; reuse or mirror it) and a `CosineDistance` newtype. Enforcement: type.
- `ENROLLMENT_FORMAT_VERSION` must be bumped whenever `EmbeddingExtractor` output changes.
  The only keeper is a comment in `enroll.rs` and AGENTS.md. A golden test exists in rost-wake
  (`wake_word_matches_onnx_runtime`) but is `#[ignore]` and compares to ONNX Runtime with
  1e-3 tolerance, so it would not catch a change that silently invalidates saved enrollments.
  Fix: a fingerprint of extractor output on a fixed synthetic input stored next to the
  version constant, with a test that fails if output changes without the version moving.
  Better still, store the mel/embedding file fingerprints (already computed by `file::fixed`)
  in the enrollment file and refuse on mismatch; that also catches the models-dir divergence
  above. Enforcement: test.

## 2. Values nobody can find, change, or trust

- The tunables of this scope are scattered and nothing lists them:
  `MAX_SAMPLE_SECONDS = 5` (enroll.rs), headroom `0.05` and cap `2.0` (enroll.rs, inline),
  `LENGTH_SLACK = 3`, refractory `1500 ms`, verbose cadence `6` (detect.rs, the last two
  inline), enrollment VAD `silence 600 ms`, `min speech 200 ms` (`VadConfig::for_enrollment`
  in config.rs, away from enroll.rs), default classifier threshold `0.5` (config.rs), diag
  interval 3 s (wakeword.rs), `> 0.01` print cutoff in `run_probe_wakeword` (main.rs, also
  restated in AGENTS.md), probe chunk size `160` (main.rs). Embedding normalisation
  `x / 10.0 + 2.0` and the skip of 4 frames are openWakeWord constants (not tunables) but are
  unnamed inline literals. Suggest: model constants named in rost-wake next to the
  third-party notice; detection and enrollment tunables in one struct with defaults, owned by
  config. Enforcement: none mechanical beyond a "no bare float literals in these modules"
  review rule.
- Manifest cutoff silently overrides the user's configured threshold. `WakeWordConfig.threshold`
  is documented as a fallback, but a user who sets `threshold = 0.7` in config for a word that
  ships a `.json` with `probability_cutoff` gets the manifest value with no warning. Only the
  `info!` "Wake word detector loaded" line reveals it. Either config wins when set
  (`Option<f32>`), or a warn when both exist and differ. Enforcement: type (`Option`) plus a test.
- No injection point for the clock in `WakeWordDetector` (`Instant::now()` for diag). See 6.
- Configuration read at use: the manifest `.json` path is derived from the `.onnx` path by
  `with_extension("json")`, an undocumented sidecar convention in the config docs. Fine
  that it is read at startup; but the convention is not mentioned where an operator looks
  (config docs / README).
- `WakeWordConfig.models_dir` on `submit_word`/`cancel_word` is honored for the classifier
  but not for mel/embedding (documented in the field comment). A per-word field that half
  applies is a trap; the shared models dir should be a top-level config value, and per-word
  configs should name a classifier path. Enforcement: structural (config shape).

## 3. One channel, one implementation

- `enroll.rs` and `detect.rs` talk to the operator with `println!`/`print!` while the
  rest uses `tracing`. For an interactive prompt that is defensible, but `detect` prints
  results (`>>> DETECTED`, distances) on stdout and errors through anyhow, and there is no
  `tracing` at all for loaded enrollment, chosen threshold or detections, so `RUST_LOG`
  controls nothing in these commands. `run_probe_wakeword` mixes `info!` (Loaded WAV) and
  `println!` (scores). Pick: stdout is the result channel of probe/detect commands, tracing
  for diagnostics, and say so once. Enforcement: clippy `print_stdout` denied in library-ish
  modules (`wakeword`, `embedding`, `dtw`), allowed by attribute in CLI modules.
- Inconsistent structured fields: `warn!("Wake word front end error: {e}")` and
  `warn!("Classifier error in {}: {e}", self.model)` interpolate into the message while the
  neighbouring info lines use `model = ...` fields. `EmbeddingExtractor::new` logs
  `"Loading embedding models from {:?}"` with Debug formatting. Enforcement: review only.
- Log flooding: if the front end or a classifier fails persistently (e.g. non-finite input
  from a broken source), `WakeWords::process` warns and resets on every call, i.e. on every
  512-sample VAD frame, about 31 lines per second, forever, with no rate limit and no
  escalation. There is no count of consecutive failures and nothing upstream learns of it
  (`Heard::default()`). rost-vad's endpointer has a `Fault` end for "VAD keeps failing";
  wake has no equivalent. Fix: count failures, log first and then periodically, and surface
  a persistent fault to `Listener`. Enforcement: test with a failing input stream.
- Diag lines: three `info!` lines every 3 s (wake, submit, cancel) in normal operation. That is
  arguably debug level; at info it drowns the events someone needs ("Score rose", dictation
  start/end). Also the diag line omits the detector role (wake/submit/cancel): it names the
  model, and the same model file could be configured for two roles. Same for "Score rose
  across threshold". Enforcement: review only.
- `Score rose across threshold` is logged at info inside `WakeWordDetector::process` for every
  rise, including submit/cancel rises that the listener ignores in its current state; the
  log does not say whether the rise was acted on. Listener should log the action, detector
  at debug.

## 4. Errors

- `enroll::run`: a take with zero embeddings (speech shorter than ~0.83 s of audio after reset,
  very possible for a short word because the extractor is reset before each take) prints a
  warning and `continue`s, so fewer takes than requested are kept, silently. If fewer than
  two survive, `from_arrays` fails only after all recording is done and every take is lost.
  The warning text also lies about the cause. Fix: retry the take like the no-speech case,
  and/or keep audio history across takes so a short word gets embeddings.
  Enforcement: test over `record` with a fake audio source (needs an injection point; today
  `record` takes a concrete `AudioStream`).
- `enroll::run` does not call `audio_stream.stop()` on any error path (stdin read, record
  error, save error); `stop` only runs on success. Same in `detect::run`, which has no exit
  path at all except an error. Cleanup should be `Drop`. Enforcement: type (RAII guard).
- `EmbeddingExtractor::new` loses which model failed to parse: `Mel::read(...)?` and
  `Encoder::read(...)?` propagate without `.with_context(path)`; the read is contexted but
  the parse is not. The `file::fixed` message names "mel"/"embedding" but not the path.
  Contrast `WakeWordDetector::new`, which contexts both. Enforcement: review only.
- `Classifier::score` error message `"incorrect classifier window length"` omits expected and
  actual lengths. `file::fixed` reports the found hash but not the expected one.
- `to_arrays` uses `copy_from_slice(&emb[..EMBEDDING_DIM])`, which would panic on short
  vectors; it is safe only because `parse` checked lengths. `EnrollmentData` has public
  fields (`samples`, `threshold`), so a caller can build or mutate one that panics. Fix: parse
  into `Vec<Vec<Embedding>>` directly (serde supports `[f32; 96]` via `serde_with` or a
  manual visitor; the comment "arrays > 32 aren't auto-supported" is the reason given, and it
  is the reason the invariant is not structural). Enforcement: type.
- `from_arrays` doc says "Convert from the typed array format" but it also calibrates the
  threshold; it can fail for reasons a "convert" does not suggest.
- `enroll` name is unvalidated user input used as a path component: `--name ../../x` writes
  outside `enrollments/`, `--name a/b` creates subdirectories. A refusal is owed.
  Enforcement: newtype `WordName` that parses `[a-z0-9_-]+`.

## 5. Policy invented per call site

- "Reset on error so no window spans the gap" is implemented separately in
  `EmbeddingExtractor::process` (resets itself), `WakeWords::process` (resets everything again,
  redundantly resetting the extractor a second time), and `WakeWordDetector::process`
  (resets only that detector). `run_probe_wakeword` and `detect::run` instead propagate with
  `?` and abort, so the same error ends the probe but is shrugged off live. One policy, in
  one place: probably `WakeWords` as the only public entry, with the probe going through it.
- Rising-edge / refractory: live detection uses `RisingEdge` (score crosses threshold);
  `detect` uses a 1500 ms wall-clock refractory and `window.clear()`. Two debounce policies
  for "a word was heard". Should be the same abstraction if enrollments are ever wired in.
- Atomic write (`.tmp` + rename) is implemented in `EnrollmentData::save`; it is not fsynced
  (neither the file nor the directory), so "a crash mid-write can't corrupt" is true for
  process crashes but not power loss. Check whether other writers in the project (dump WAV,
  anything else) have their own copy; one helper would own the policy.
- Validation off storage: manifest cutoff and enrollment threshold are validated; config
  threshold is not (see 1). Unknown fields: `ClassifierManifest` and `EnrollmentData` both
  ignore unknown keys silently (no `deny_unknown_fields`), so a typo like `probabilty_cutoff`
  falls back to the config threshold without a word. Enforcement: `deny_unknown_fields` is
  wrong for the openWakeWord manifest (it has other keys) but right for `EnrollmentData`.

## 6. Ambient dependencies

- `WakeWordDetector` reads `Instant::now()` for diag timing. In `probe-dictation`, which runs
  a WAV faster than real time through `Listener`, the "3s window" is wall time, not audio
  time, so diag lines bear no relation to positions in the recording. Fix: count samples
  (audio time) instead of the clock; then no clock is needed at all.
- `detect` uses `Instant` for refractory: same fix, count embeddings (80 ms each).
- `enroll`/`detect` resolve `enrollments/` and the `./models/...` defaults against the current
  working directory. `vad.model_path` and `stt.model_path` likely likewise (neighbour). Run
  `rost` from any other directory and it fails to find models, or writes enrollments into
  whatever directory you happen to be in. See 11.
- `enroll::run` reads `std::io::stdin()` and writes `stdout` directly; untestable. Hand it
  a prompt trait or reader/writer.

## 7. Shared state

- Nothing here is shared across threads; the components are owned by the listener. The one
  order-dependent invariant is "callers must drop the embeddings they hold" after an
  extractor error (doc comment on `EmbeddingExtractor::process`). `WakeWords` honors it by
  resetting detectors; `detect::run` does not (it `?`-aborts, so moot), `run_probe_wakeword`
  likewise. The invariant is documented, not structural: a generation counter on embeddings,
  or making `WakeWords` the only consumer, would make it structural.
- `WakeWordDetector::score` is `pub` only so `run_probe_wakeword` can bypass `WakeWords`.
  Consequently the probe exercises a different path from production: wake word only, no
  submit/cancel, no shared extractor among three detectors, no reset-on-error, different
  chunking (160 samples vs 512-sample VAD frames). AGENTS.md says the chunk size does not
  matter, and the `consume_hops` test supports that; still, the probe should go through
  `WakeWords` and report all three words. Enforcement: make `score` private.

## 8. Unbounded growth

- `EmbeddingExtractor.audio` drains to below one hop after each call, bounded. `embedding_buffer`
  bounded by window. `Convolution.history` bounded by `height` rows. Fine.
- `enroll::record` is bounded by `MAX_SAMPLE_SECONDS` via the endpointer. But the outer
  `loop` in `enroll::run` retries "No speech detected" forever with no cap; with a dead
  microphone that produces silence, enrollment spins forever printing. Minor.
- `enroll::record` does `partial = rest.to_vec()` per 512-sample frame: a fresh allocation
  and copy per frame of everything remaining (quadratic in chunk size). Listener does the
  same chunking with `as_chunks` once per call; enrollment should reuse that pattern or the
  same helper. Two implementations of "split audio into VAD frames".
- Persistent-error log flooding (see 3) is unbounded log growth.

## 9. Secrets / personal data

- Enrollment files contain voice embeddings of the user: biometric-ish data, written in
  plaintext to `./enrollments/` relative to cwd (gitignored in the repo, but nothing stops
  it landing elsewhere). No logging of raw audio or embeddings in this scope. Worth stating
  where enrollments live and that they are personal data, and choosing an owned location
  (XDG data dir) with 0600 permissions. `ROST_DUMP_WAV` (neighbour) is the same class.

## 10. Not load-bearing

- `enroll`, `detect`, `dtw` and `EnrollmentData` (see top).
- `default_format_version` / `Header` exist only to produce a friendlier refusal for
  version-1 files, which predate rost-wake and need re-recording anyway. Defensible, but it
  is a compatibility path for files nobody can still use.
- `EnrollmentData.name` is written and read but nothing uses it after load (detect prints the
  CLI name instead); a file renamed on disk keeps a stale inner name. Either drop it or check
  it against the file name.
- `WakeWordDetector.model: String` duplicates config only for logging; fine, but see the
  missing role in logs.
- `dtw.rs` comment says normalisation matters because "detect.rs relies [on it] when
  sweeping query window sizes": accurate, but it is the only reason, and detect is the
  side tool.
- `rost-wake` has no `[[dependency_rule]]` in `brokkr.toml`, while every sibling library crate
  does. It depends on `anyhow` and `rost-onnx`. If it is meant to be shared like the others
  (AGENTS.md does not say it is), the rule is missing; if not, nothing says so.
  Enforcement: add the rule.

## 11. Host assumptions

- Working directory: `./models/wake_word`, `./models/vad/...`, `enrollments/` are all
  cwd-relative. On a host where `rost` is installed (`brokkr.toml` has `install = ["rost"]`)
  and started from a desktop launcher or systemd unit, cwd is `$HOME` or `/`, and the program
  refuses to start (models not found) or `enroll` writes into `$HOME/enrollments`. Should be:
  models resolved relative to the config file or an XDG data dir; enrollments in
  `$XDG_DATA_HOME/rost/enrollments`, owned by røst. Enforcement: a test that runs with a
  different cwd; a text rule against `"./` path literals.
- Sample rate: everything assumes the capture is 16 kHz mono; `audio.rs` requests it from the
  sound server, so this holds, but rost-wake has no notion of rate and `WakeWords::process`
  accepts any slice. A type `Audio16k(&[f32])` would make the assumption explicit across
  crate boundaries.
- Model identity: `file::fixed` accepts only the openWakeWord v0.5.1 mel and embedding
  exports by structural hash; other exports are refused with a clear message (good, a
  refusal). Classifier files are accepted by structure, which is also a refusal path.
- Tests: `crates/rost-wake/src/tests.rs` reaches `../../models/wake_word` from the crate
  dir, i.e. assumes the crate lives inside this workspace with models at the root. When the
  crate is vendored into the second program, the ignored tests point at nothing. The
  hard-coded `hey_jarvis_v0.1.onnx` name and `golden.txt` tie the golden test to one file.
  Better: an env var naming the models dir, defaulting to the workspace path.
- `all_installed_words_give_a_score` iterates the user's installed models dir, so its
  meaning changes with what the host has installed.
- Writes outside owned locations: `enroll` writes `enrollments/<name>.json` and a `.tmp`
  sibling wherever cwd is; inside the repo that is a gitignored folder at the root
  (`.gitignore` has `enrollments`), i.e. user data mixed into the source checkout. Should go
  to the XDG data dir as above.
- No core-count, SIMD or locale assumptions found in rost-wake; the `accumulate` loop
  relies on autovectorisation only, and `opt-level = 3` for rost-wake in dev is set in the
  workspace manifest so debug builds keep up with live audio (stated in the manifest).

## Other things noticed

- `WakeWords::process` computes `peak` over every frame for diagnostics only, three
  detectors then each fold it into their own `diag_max_abs_audio`: the same value tracked
  three times. Diagnostics belong in `WakeWords`, once, with per-word max confidence.
- `Listener::frame` feeds the wake words before checking state, which is the documented
  design. But `WakeWords::process` runs three classifiers on every embedding even when only
  one word can matter in the current state; cheap, documented, fine.
- `EmbeddingExtractor::extract` scales f32 to the i16 range and rounds, matching
  openWakeWord's PCM16 input. Audio arriving as f32 from the sound server is therefore
  quantised twice if the server already converted from s16. Harmless, worth a comment.
- AGENTS.md says "Anything >0.01 is printed" for probe-wakeword: a doc copy of the inline
  literal in `main.rs`.
