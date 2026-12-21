# Hygiene: rost-vad, rost-onnx and rost-live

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

Filed from the hygiene hunt. This file covers `crates/rost-vad`, `crates/rost-onnx` and `crates/rost-live`, and the values the library crates share with the binary. The other areas are in `notes/hygiene-app.md`, `notes/hygiene-whisper.md`, `notes/hygiene-vad-live.md` and `notes/hygiene-bench.md`, and the defects in `notes/bugs.md`. Each entry names the scope reports it came from, in parentheses. Unverified: hunters read the code and did not run it.

## VL-001 - The sample rate, the VAD frame, and seconds from samples are spelled everywhere

- Named constants: `audio::SAMPLE_RATE` (`u32`, private) in `src/audio.rs`,
  `rost_vad::SAMPLE_RATE` and `rost_whisper::SAMPLE_RATE` (both `usize`).
  `rost-live` imports the rost-vad one and `rost-bench`'s `wav.rs` the
  rost-whisper one, so one 16 kHz WAV path reads two owners.
- Bare `16_000`/`16000`/`16000.0` in `src/main.rs` (eight times across the
  probes and the WAV reader's `sample_rate != 16_000` check), `src/pipeline.rs`,
  `src/stt.rs` (`is_impossibly_long` writes `letters * 16_000` although the file
  imports `rost_whisper::SAMPLE_RATE`, plus four times in tests),
  `src/vad.rs` (`synthetic_probe`), `src/enroll.rs`, `src/pulse/tests.rs`, and
  `rost-bench/src/live.rs` (`const RATE: f64 = 16_000.0`).
- Seconds from samples, `x as f32 / 16_000.0`, is written by hand about ten
  times (six in `main.rs`, plus `pipeline.rs` and `enroll.rs`).
- The VAD frame: `run_probe_vad` writes `i as f32 * 512.0 / 16_000.0` twice,
  although `rost_vad::FRAME_SAMPLES` exists. `rost-bench/src/live.rs` advances
  the unclocked replay by a literal `0.032`, while the clocked replay in the same
  file uses `FRAME_SAMPLES`. `rost_vad`'s `lib.rs` defines `SAMPLE_RATE`,
  `FRAME_SAMPLES = 512` and `FRAME_MS = 32` as three independent literals. Prose
  restates the frame in other units: `attempt.rs` `MAX_GAP` ("0.32 s"),
  `cut.rs` `MIN_PAUSE` ("96 ms"), `clip.rs`, the `rost-vad` crate doc ("32 ms"),
  `boundary.rs` `MIN_WORD_GAP` ("320ms"), the `rost-live` doc (256 ms against
  `8 * FRAME_SAMPLES` in `preview.rs`).
- `rost-wake` assumes 16 kHz (HOP 80 ms, stride 160) without a constant saying
  so, and `WakeWords::process` accepts any slice.

None of these has diverged yet. If capture changed rate, the WAV reader would
still demand 16 kHz and the probes would print wrong times. If `rost-vad` ever
reported 256-sample frames, the probe's times would silently be off by 2x. The
duplication between the two library crates is forced, because they may not
depend on each other. What keeps those copies in step is meant to be a
`const _: () = assert!(rost_vad::SAMPLE_RATE == rost_whisper::SAMPLE_RATE)` in
each consumer that sees both (the app and `rost-live`), with the app's
`audio.rs` copy deleted. Suggested fixes: one app-level constant plus a
`seconds(samples)` helper; `FRAME_MS` derived from the other two or asserted;
`Silero::probabilities` returning times so callers have nothing to multiply;
prose reworded into frames. A `Samples`/`Seconds` newtype or an `Audio16k(&[f32])`
type was suggested by several hunters to make the rate explicit across crate
boundaries. Enforcement: the const asserts, plus a brokkr text rule that rejects
`16000`/`16_000`/`0.032` outside the defining files. (app-host 1.1, 1.2, 1.3;
app-pipeline 1.1, 1.6; wake 1, 11; vad-onnx 1.1, 1.2; live 1.6, 1.7, 11;
bench-tooling 1.6)

## VL-002 - The 28 s clip and the 100-position context margin have many owners, and the production owner is private

The margin is spelled at least nine times:
- `src/stt.rs` `CONTEXT_MARGIN: usize = 100`, a private const in the binary,
  with the reasoning for the value
- `rost-live/src/job.rs` `preview_options`: the literal `margin: 100`, in encoder
  positions, which nothing says (see BUG-022)
- `rost-bench`: `transcribe.rs` `default_value_t = 100` with the doc "røst gives
  100", `encode.rs` `default_value_t = 100`, and `score.rs`
  `DEFAULT_MARGIN: u16 = 100`, which `live.rs` reads too
- `brokkr.d/bench.toml` `params.margin` default `"100"` on transcribe and encode
- `brokkr.d/bench_tests/transcribe.lua` and `encode.lua`, which expect
  `--margin 100`

The 28 s piece and the 1500-position window:
- `rost-live/src/boundary.rs` writes
  `PIECE_FRAMES = (28 * SAMPLE_RATE) / FRAME_SAMPLES` as a literal.
- `src/stt.rs` derives `LONGEST_CLIP` from `FULL_CONTEXT - CONTEXT_MARGIN`, and
  a test asserts it equals `28 * SAMPLE_RATE`.
- `src/dictation.rs` ties the two with a const assert, and a test asserts
  `PIECE_FRAMES == 875`.
- `rost-vad`'s `ClipOptions::default().max_ms = 28_000` is documented as "30 s,
  less what Whisper needs after the audio".
- `src/stt.rs` hard-codes `FULL_CONTEXT: usize = 1500`.
- `rost-whisper` holds the window in `loader/file.rs` (`WINDOW_SECONDS = 30`,
  and `check_contexts` refuses anything but 1500), in `mel.rs`
  (`BATCH_FRAMES = 3000`, a literal rather than derived) and in the `options.rs`
  doc.
- Prose says "28 s" and "at least 10 s" (`MIN_PIECE_FRAMES`) in the `rost-live`
  crate doc.

Only the app's copy derives from the margin. The commit "Keep two seconds of
Whisper margin after testing shorter contexts" shows the margin is a tuned
value. Changing `CONTEXT_MARGIN` would fail the røst build, which is good, but
the cause sits in another crate's file, and it would leave rost-vad's default,
rost-live's pieces and every bench at the old value. Meanwhile `bench.toml`
says "røst's silence after the audio". If the loader ever accepts another audio
context (distil or truncated-context models exist), `stt` computes the wrong
`LONGEST_CLIP` and nothing fails.

Suggested: `rost-whisper` exports the window positions (derived from the rate,
frame and position constants) and the longest clip that keeps its margin. stt
reads `engine.model().dims.audio_context` at load. rost-live derives
`PIECE_FRAMES` from it, which removes the binary's assert. `ClipOptions` stops
encoding a Whisper fact, and the caller hands `max_ms`. The docs describe the
rule, not the number. røst's transcription policy (margin, beam,
`suppress_non_speech`, language, the full-context retry) moves into a library
item that `src/stt.rs`, `rost-bench` and `rost-live` all read (see APP-024).
Enforcement: structural, a const derived from the export. A `rost-bench` unit
test can parse `bench.toml` and assert `params.margin.default` equals the
policy. A grep rule can ban `1500` and `3000` outside `rost-whisper`'s
`lib.rs`. (app-pipeline 1.2; vad-onnx 1.3; live 1.2, 1.3; whisper-engine 1.2;
bench-tooling 1.1)

## VL-003 - `boundary.rs` is compiled into two crates, and its frame buffer is kept in step by every writer

`src/dictation.rs` does
`#[path = "../crates/rost-live/src/boundary.rs"] mod boundary;`. So the file is
a private module of two crates at once, built against two dependency graphs
with two sets of `dead_code` and visibility rules. It can only use paths that
resolve in both (`rost_vad::...`), and an edit that compiles in one crate can
break the other in a way that is hard to read. Nothing in `rost-live` says that
the second crate exists. Its module doc and the `PIECE_FRAMES` doc ("the silence
that `stt` gives it") cite `src/stt.rs`, which belongs to a crate `rost-live`
does not depend on and that the second program does not have. The comment in
`dictation.rs` says the listener already owns the detector and only wants the
piece rules. That is a reason not to use `Live`, not a reason not to depend on
the crate.

`Boundary`'s `pub` fields `probabilities` and `threshold` are written directly
by `Dictation` and `Live`. Each keeps its own audio buffer in step with
`probabilities`: `Dictation::push`, `cut` and `remove_last_word`, and in `Live`,
`push`, `cut`, `end_before_submit` and the test helper `push_frames`. `Live`
also derives "a frame is done" from `probabilities.len()` against
`audio.len() - open`. Nothing structural ties the two lengths together.

Suggested: export `Boundary` from `rost-live` as public API and have `rost`
depend on it, or move the piece rules (`PIECE_FRAMES`, `MIN_PIECE_FRAMES`, word
gap, cut policy) into `rost-vad` next to `cut_point`, which both consumers
already depend on. Let `Boundary` own both the frames and the samples (methods
`push_frame`, `cut`, `truncate_to`, or a `Boundary<T>` generic over the
per-frame payload). Meanwhile a `debug_assert_eq!` on the lengths would catch
drift. Enforcement: a brokkr text rule that bans `#[path = "../crates` in
`src/`, and the structural ownership. (app-pipeline 1.3, 7.2; live 1.1, 7.3)

## VL-004 - Tests reach the downloaded models through fixed paths relative to the crate

- `src/embedding.rs` tests join `CARGO_MANIFEST_DIR` with `models/wake_word`.
- `crates/rost-wake/src/tests.rs` uses `CARGO_MANIFEST_DIR/../../models/wake_word`
  and hard-codes the file name `hey_jarvis_v0.1.onnx`.
  `all_installed_words_give_a_score` iterates whatever the host has installed,
  so what it means changes from host to host.
- `rost-vad/src/silero.rs` uses `MODEL = CARGO_MANIFEST_DIR/../../models/vad/silero_vad.onnx`.
  `golden.txt` was made from version 6.2.1 specifically. If another accepted
  file (6.3) sits at that path, `silero_gives_what_onnx_runtime_gave` fails at
  1e-4, even though the file is accepted (the doc says 6.3 differs by up to
  7e-4 at -60 dB). Nothing but prose records which file the golden data needs.

Each path assumes the crate lives two levels under this workspace with `models/`
beside it. When a crate is vendored into the second program, the ignored tests
point at nothing and fail with a panic about "the model". The copies across
crates cannot be shared (there is no test helper crate), and nothing keeps them
in step. Suggested: an environment variable per model directory, defaulting to
the workspace path, with a skip message when it is absent. The golden test
should check the fingerprint first and say which file it needs. Enforcement:
the tests themselves, and a text rule on the path literals. (wake 1, 11;
vad-onnx 1.4, 2.3, 11.2; app-host 11.7)

## VL-005 - rost-vad's frame-level knobs are private, and options are validated at different times by different rules

These are the tunables: `Threshold::default` 0.5 and the `is_quiet` rule (0.15
below, or half) in `threshold.rs`; `MAX_GAP = 10` frames in `attempt.rs`;
`MIN_PAUSE = 3` frames in `cut.rs`; `MAX_SAMPLE = 100.0` in `silero.rs`; the
`ClipOptions` defaults; and the app's defaults (silence 3000, minimum speech
250, no speech 5000) and enrollment overrides (600, 200). `MAX_GAP`, `MIN_PAUSE`
and the quiet offset cannot be injected. `Attempt` is shared by `Endpointer`
and `speech_ranges`, so tuning click rejection means editing the library, and a
test that wants another gap has to accept 10. The options are in milliseconds,
these are in frames.

`Threshold` validates when built. `ClipOptions` is validated on every
`speech_ranges` call, and only for `max_ms / 32 / 3 > 0`. `EndpointOptions` is
never validated: `Endpointer::new` is infallible, accepts `max_ms` below
`no_speech_timeout_ms`, and turns a `silence_ms` of 0 into one frame through
`frames()`'s `max(1)`, while the app's `max_seconds * 1000` can overflow `u32`.
`frames()` rounds down with a floor of 1, but `speech_ranges` computes `padding`
as `padding_ms / FRAME_MS` with no floor. 0 is allowed there by design, but by a
second rule. Suggested: `ClipOptions::new` and `EndpointOptions::new` returning
`Result` and holding frame counts; the frame-level knobs as fields with one
default; a `frames_from_ms` const fn. Enforcement: the types. (vad-onnx 2.1, 2.2)

## VL-006 - rost-live's piece and preview policy are private consts, partly unnamed, and the bench cannot sweep them

- `boundary.rs`: `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP` (a raw 10
  with "320ms" in prose, unlike its neighbours, which are written as
  `seconds * SAMPLE_RATE / FRAME_SAMPLES`), `MAX_WORD_FRAMES`.
- `preview.rs`: `PREFER` (6 s), `ROLL` (8 s) and `LIMIT` (10 s) are named. The
  3-frame pause test, the 10-frame lead-in (`first - 10`), the 4-frame minimum
  job (`4 * FRAME_SAMPLES`) and the 8-frame hold for agreement are not.
- `lib.rs` `prepare`: `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES` is a 2 s
  head start before a forced cut. It equals `MAX_WORD_FRAMES` by coincidence and
  means something else (call it `CUT_HEAD_START`).
- `job.rs` `preview_options` overrides the caller's search, timestamps, fallback
  and audio context with greedy search, no timestamps, no fallback and
  `Fit { margin: 100, minimum: 0 }`.

Only `Threshold` is injected, through `Live::new`. A second program that wants
beam previews or a smaller margin has to fork the crate. `brokkr bench live`
measures exactly the latency and revisions these knobs trade, but cannot sweep
them. The lead-in subtraction cannot underflow only because
`ROLL / FRAME_SAMPLES` (250) is above 10. Lowering `ROLL` or making the lead-in a
tunable would underflow it (a panic in debug, a wrap in release). Suggested: a
`LiveOptions` (piece policy plus preview policy) with documented units, passed
to `Live::new`, and bench flags or a TOML for it. `PIECE_FRAMES` and
`MIN_PIECE_FRAMES` may stay fixed, since they define the rule røst types by. Use
`first.saturating_sub(LEAD_IN)`, or a const assert `LEAD_IN < ROLL / FRAME_SAMPLES`.
Enforcement: the struct, the const assert. (live 1.4, 1.7, 2.1, 2.2, 2.3)

## VL-007 - `MAX_WORD_FRAMES` restates a fact owned by rost-wake

How much audio an openWakeWord classifier looks at (2 s) belongs to `rost-wake`.
`rost-live` cannot depend on `rost-wake`, because the second program does not
use it, so the value has to be duplicated, and nothing keeps the copies in step.
The binary depends on both and could carry a const assert that `rost-wake`'s
window `<= MAX_WORD_FRAMES * FRAME_SAMPLES`, if both export the constant. (live 1.5)

## VL-008 - Three FNV-1a fingerprints and two copies of "a known network's weights"

FNV-1a with the same offset basis and prime is implemented in
`rost-wake/src/file.rs`, `rost-vad/src/file.rs` and `rost-bench/src/digest.rs`.
The bench spells the prime `0x0100_0000_01b3`, the others
`0x0000_0100_0000_01b3`. The blanking policies differ:
- rost-vad blanks raw FLOAT tensors whose name ends with one of `WEIGHTS`,
  across all graphs (`graph.all()`), and `ends_with` also catches names such as
  `foo_stft.forward_basis_buffer`.
- rost-wake's `file::fixed` blanks raw FLOAT tensors with any dimension above 1,
  in the top graph only (`graph.tensors()`).

So rost-wake's doc "As in rost-vad" is already false in two ways. Both blanking
loops compute offsets with `values.as_ptr().addr() - file.as_ptr().addr()`,
which is correct only if the graphs were parsed from that very slice. Called
with a copy, it underflows or indexes out of bounds. Both skip weights stored
as `Data::Floats` (packed `float_data`), so a retrained export that stores them
that way would get a fingerprint that includes the weights and be refused,
contrary to the doc "With another training of the same network it stays the
same".

The check that follows is also written twice. rost-vad's `read` + `weight`
matches by name suffix and refuses two matches, while rost-wake's `fixed` +
`weights` uses exact `graph.tensor(name)`. The error texts differ ("{name} is
missing" against "missing tensor {name}", "not finite" against "non-finite
weight"). `file::fixed` reports the found hash but not the expected one.
Suggested: `rost-onnx` records each tensor's byte range at parse time, and
offers `Tensor::raw_range()`, a `fingerprint(file, |name, tensor| blank?)`
helper (or `Model::fingerprint`) and a `Weights::get(name, shape)` that checks
finiteness. rost-onnx's crate doc already says programs use it "to check that a
file holds the network they know". Enforcement: one function, and a text rule
banning `cbf2_9ce4` outside rost-onnx. (wake 1, 4; vad-onnx 1.5, 5.1, 7.1,
lateral)

## VL-009 - rost-vad restates its version knowledge, rules and doc claims, and offers no load from bytes

- Silero versions are named in the `KNOWN` comments (5.0, 5.1 to 6.2.1, 6.3,
  6.3 op15), the refusal message ("Version 6.2.1 is one, and version 4 cannot
  be"), the `Silero::load` doc ("version 5 or 6"), the `network.rs` module doc
  ("versions 5 and 6") and the golden test doc. The test
  `other_weights_load_but_another_network_does_not` pins "6.2.1" in the message,
  which keeps one pair in step. A `KNOWN: [(u64, &str)]` table with version
  labels would let the message list what is accepted from data.
- `TOLERANCE = 1e-4` and the `Silero` doc's "within 0.0001". Reword the doc to
  point at the test.
- `threshold.is_quiet` is wrapped as `Option<f32> -> bool` (`None` is not quiet)
  identically in `rost-live/src/boundary.rs` and in `cut.rs` `longest_pause`. It
  belongs on `Threshold`.
- The 0.15 hysteresis in `is_quiet` ("Silero's own code also ends speech 0.15
  below") is used for cutting, while `Endpointer` treats everything below the
  threshold as silence. Two definitions of silence in one crate are documented
  as deliberate, and are listed as a known pair.
- `Endpointer::push` says that after an end, "what it returns for later frames
  means nothing". A type consumed by the end would make the misuse
  unrepresentable.
- `Stream::push` resets on error by design, and the app's `SileroVad::process`
  repeats the doc ("On error it forgets").
- `Silero::load(&Path)` reads the file itself. A consumer that has the bytes
  (embedded, or packaged by the second program) must write a file first, while
  `file::read` takes bytes but is private. Add a public `from_bytes`.
- `file::read`'s `known` parameter is a legitimate injection point for tests,
  but `KNOWN` is `pub const` inside a private module, so the `pub` is noise.
- `speech_ranges`, `ClipOptions` and `Silero::speech` have no caller in the
  workspace (src, rost-live, rost-wake, rost-bench). They are presumably for the
  second program. If so, its crate doc should say so. If not, they are dead
  here, and their default encodes a Whisper limit (VL-002). `speech_ranges`
  copies all probabilities into `Vec<Option<f32>>` just to call `cut_point`.
  Which is the case cannot be told from this tree, and is worth asking.
- In `rost-onnx`, `Model::opsets` and `Node::domain` are read by nobody outside
  the crate's tests. The fingerprint covers them in bytes, but checking opset
  domains is nobody's job, and the doc's warning about functions that change
  what a node means is the only guard. `wire::varint` at shift 63 is correct,
  but its test covers only `0x02`.

(vad-onnx 1.6, 1.8, 4.5, 5.3, 6, 10.1 to 10.4, lateral)

## VL-010 - rost-live leaves the job-completion protocol to every caller, and its second final-text path is untested against the first

The contract: run the job; on `Ok` call `apply`; on `Cancelled` with
`job.cancelled()` call `abandon`; on other errors, decide. It is written out in
the bench's `Replay::complete`, partly in `rost_live::transcribe` (which returns
the first `Err`, including `Cancelled`, and never calls `abandon`), and
presumably again in the second program. `apply` and `abandon` silently ignore a
job that matches nothing. `Pending` and `Job` use `Ordering::Relaxed` on the
cancel flag, which is fine for a hint, since correctness rests on the
`Arc::ptr_eq` check in `apply`. `rost_live::transcribe` runs jobs in order with
no previews, while `Live` driven live can take its final text from a candidate
job prepared earlier. The crate claims both give identical text, and nothing
tests that a candidate-sourced final equals `transcribe` for the same audio and
detector. The bench's `--json` checks only that passes agree. Cut placement is
chosen at three sites that share `cut_point` but pick "earliest" and the window
ad hoc: `Boundary::proposed_cut` (earliest `MIN_PIECE_FRAMES`), `preview.rs`
(`ROLL / FRAME_SAMPLES`) and `rost-vad/src/clip.rs`. `push` accepts any
`&[f32]` with no rate parameter, so audio at the wrong rate gives a wrong answer
silently.

Items with no caller in the repo: `with_submit_word` and `end_before_submit`
(tests only; `end_before_submit` works without `with_submit_word`, whose flag
changes only the head start in `prepare`, so the builder is an optimisation
switch, not the mode its name suggests); the `pub use` of `MIN_PIECE_FRAMES`
(the binary gets it through the path include); `Snapshot::received` and
`Job::samples`. They may serve the second program, which this repo cannot
confirm. The bench's human output compares the live text with one
`engine.transcribe` of the whole recording and prints "differs from", which for
recordings over 28 s must differ by contract, and the output does not say so.

Suggested: `Live::finish(job, Result<Transcript>) -> Result<()>` owning the
decision, with `Job` consumed by value so it cannot be applied twice, or both
applied and abandoned; a test that a candidate-sourced final equals
`transcribe`; a rate checked at `Live::new`, or a 16 kHz mono buffer type.
Enforcement: the single entry point. (live 4.4, 5.1, 5.2, 7.2, 10.1 to 10.4, 11,
lateral)
