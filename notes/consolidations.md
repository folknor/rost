# Consolidations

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

Filed from the design hunt (scopes whisper-kernels, whisper-model, vad,
wake-listen, live, cli-io, cli-app, bench). One entry per question answered in
more than one place: every site answering it, whether they disagree, and where
the single owner should live. Shape and placement findings are in
`notes/structural.md`, defects in `notes/bugs.md`. Where an existing hygiene
entry already covered the mechanism, this hunt's account was added to it
instead: WSP-005, WSP-008, WSP-009, WSP-010, WSP-011, WSP-012 and WSP-013 in
`notes/hygiene-whisper.md`, VL-006 and VL-010 in `notes/hygiene-vad-live.md`,
APP-001, APP-007, APP-015 and APP-020 in `notes/hygiene-app.md`, BEN-006 in
`notes/hygiene-bench.md`. Each entry names the scope reports it came from, in
parentheses. Unverified: hunters read the code and did not run it.

## CON-001 - The sample rate is four constants held together by pairwise asserts

`roest_whisper::SAMPLE_RATE: usize`, `roest::vad::SAMPLE_RATE: usize`,
`roest::wake::SAMPLE_RATE: usize` and `roest::wav::SAMPLE_RATE: u32` all say
16 000. They are cross-asserted pairwise in `roest-cli/src/lib.rs` (vad = whisper,
vad = wav, with an `as usize`), `live/mod.rs` (vad = whisper) and
`rost-bench/src/live.rs` (vad = whisper). Nothing asserts `wake` against the
rest, yet `listen::Listener` feeds the same frames to `WakeWords` and the VAD
`Stream`. Capture reads its rate from `roest::wav::SAMPLE_RATE` (a WAV module
deciding the microphone's rate), while `lib.rs` has `crate::SAMPLE_RATE =
roest::vad::SAMPLE_RATE`; `pulse/tests.rs` and `wire.rs` hard-code `16_000`
again. `wav_header(num_samples, sample_rate)` accepts any rate while `wav::read`
accepts only 16 kHz.

Owner: one constant at the bottom of the graph (`roest_whisper::SAMPLE_RATE`,
since `roest` already depends on it for `live`) or a single `roest::SAMPLE_RATE`
that `vad`, `wake` and `wav` re-export, checked once against `roest_whisper`. The
WAV header's `u32` converts at the header. At minimum, `listen` asserts
`wake::SAMPLE_RATE == vad::SAMPLE_RATE` where they meet. One hunter suggests a
`Mono16k(Vec<f32>)` audio type instead. (all eight scopes: whisper-model 2.10;
vad 2.7; wake-listen 2.1; live T11; cli-io 2.4; cli-app 2.12; bench 2.3)

## CON-002 - How a duration becomes frames, and with what rounding

- `vad::frames(ms)`: floor, at least 1 (endpoint and clip options);
  `vad::whole_frames(ms)`: floor, 0 allowed (clip padding)
- `segmentation.rs`: `28 * SAMPLE_RATE / FRAME_SAMPLES`, `10 * ...`, `2 * ...`
- `live/text.rs`: `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES`
- `live/preview.rs`: `ROLL / FRAME_SAMPLES`, `LIMIT / FRAME_SAMPLES` (312.5
  truncated to 312), `8 * FRAME_SAMPLES`, `4 * FRAME_SAMPLES`, `first - 10`,
  `through >= 3`
- `roest-cli/pipeline.rs`: `MAX_SECONDS * SAMPLE_RATE / FRAME_SAMPLES`
- integer frame counts with the duration only in a comment: `attempt::MAX_GAP =
  10`, `MIN_WORD_GAP = 10`, `cut::MIN_PAUSE = 3`. `attempt.rs` says "use the same
  gap for clip grouping and live speech qualification", which covers two of the
  three 10s; `MIN_WORD_GAP` is independent.
- seconds to milliseconds: `config.endpoint(max_seconds)` uses `saturating_mul`,
  while `roest::segmentation`'s endpoint options builder does `max_seconds * 1000`
  unsaturated.
- embeddings from durations: `detect::REFRACTORY_EMBEDDINGS` converts 1500 ms
  through `SAMPLE_RATE` and `wake::HOP`; `dtw::LENGTH_SLACK` says "three
  embeddings (240 ms)", the 80 ms hop in a comment only.
- whisper: `recovery::GAP = 300` is "three seconds in mel frames" as a literal,
  while its neighbours derive from `FRAMES_PER_SECOND`.

They agree today because 512 divides 16 000 times 1000 cleanly in milliseconds;
durations in seconds are not whole frames (2 s is 62.5), so each site's floor is
its own decision. Owner: one `Duration -> Frames` conversion in `vad` (a
`Frames::from_secs` const fn or a duration type that converts once), every
constant written as a duration, `EndpointOptions` taking a `Duration` or
`Millis(NonZeroU32)` deserialized straight from config, and one
`embeddings_in(Duration)` next to `wake::HOP` (or a `wake::EMBEDDINGS_PER_SECOND`).
See STR-011 for the types. (vad 2.1; live T4; cli-app 1.4, lateral; wake-listen
other; whisper-model 4)

## CON-003 - How many mel frames a clip has

`samples / SAMPLES_PER_FRAME` is written out in `roest_whisper::mel`
(`audio_frames`), `engine/recovery.rs` (`samples.len() / SAMPLES_PER_FRAME`),
the `policy.rs` test and `rost-bench` `settings::positions`;
`Engine::transcribe_in` builds a sample range from frames by hand. Because
`AudioContext::positions` takes frames, every caller repeats the conversion.
Owner: `AudioContext::positions_for_samples(samples, full)`, or the typed
`Samples`/`Frames` pair of STR-011, so the bench cannot count frames differently
from the engine. (bench 2.2; whisper-model 1.1)

## CON-004 - What a frame's speech score means

`Threshold::is_speech`, `is_quiet` (with hysteresis) and `is_known_quiet`;
`Endpointer::push` counts anything below the threshold as silence on purpose,
unknown separately; `cut::longest_pause` uses `is_known_quiet`;
`clip::attempts` uses `is_speech` only; `Boundary::is_quiet` and `is_speech`
wrap the threshold and add `Option` handling a second time; `live/text.rs` and
`live/preview.rs` call `!boundary.is_quiet(p)` and `boundary.is_speech(p)`.
"Silence" means "below the threshold" in `End::Silence` and "clearly quiet" in
cuts and `Sealed::quiet`; both are deliberate, but share one word and nothing in
the types separates them. A frame of 0.4 counts toward ending the recording, is
not quiet enough to cut in, and keeps a piece audible. Owner:
`Threshold::verdict(Score) -> Verdict { Speech, Unsure, Quiet, Unknown }`, each
consumer matching the case it means (see STR-028). (vad 2.2)

## CON-005 - Whether a span of frames is worth transcribing

`Boundary::cut` (`quiet_before == cut.at`), `Boundary::finish`
(`probabilities.iter().all(is_quiet)`), `live/text.rs::prepare` (`any(|p|
!is_quiet(p))` before and after `cut.at`), and `live/preview.rs` (`all(is_quiet)`
and `any(is_speech)`, the second a stricter criterion; `Preview::missing` also
uses `is_speech`). Four sites, two criteria. The listener discards a piece only
when every frame is known quiet, preview shows text only for a span with speech,
so a span of 0.4s is kept for the final and never previewed. The preview's
stricter rule is deliberate ("never open a preview on silence alone") but
written inline twice. Owner: `Boundary::{audible(range), has_speech(range)}`
taking a frame range, with `live` calling those. (vad 2.3; live D7)

## CON-006 - "A failed VAD frame is an unknown frame" is restated at every caller

The same five lines appear in `listen::listener::frame` (`Err` gives `None` plus
`Observation::VadFailed`), `live::Live::frame` (`Err` gives `None` plus
`Event::DetectorFailed`) and `roest-cli/vad.rs::SileroVad::process` (passes the
`Result` on; its diag records only `Ok`). Enrollment is a fourth that differs
(BUG-102). `Threshold::is_known_quiet(Option<f32>)` and
`Boundary::is_speech(Option<f32>)` each re-encode it. Owner: `Stream::score(frame)
-> Score`, the error reported by callback or alongside. (vad 2.5, 1.2)

## CON-007 - When a full piece is sealed

`segmentation.rs` says the listener cuts on the frame that filled the piece
"once nothing ends the dictation" (and `Driver::continued` follows it), while
standalone `Live::judged` cuts when the next frame arrives, calling
`boundary.cut()` before `push_frame`. `Boundary::push_frame` asserts the caller
cut first: two policies chosen by call order and enforced by a panic, which is
why `Live::push`'s doc says "ending at exactly `PIECE_FRAMES` still gives one
piece". `Recording` already exists as "Boundary plus optional endpointer", but
`Live` holds a bare `Boundary` and reimplements the timing. Owner: `Recording`,
with one `push` reporting `Continued(Option<Sealed>) | Ended`, and one policy
(`finish` handling the recording that ends on a piece boundary). `Live` becomes
`Recording::new(threshold, None)` plus `TextState`. This is also why BUG-111's
bench pieces differ from røst's. (vad 2.6; live D4)

## CON-008 - The piece limit, the preview margin and the default final margin are one number with several readers

`segmentation::PIECE_FRAMES` hard-codes 28 s; `policy::LONGEST_CLIP` derives the
same 28 s from `WINDOW_POSITIONS - CONTEXT_MARGIN`; a const assert in
`live/mod.rs` keeps `PIECE_FRAMES * FRAME_SAMPLES == LONGEST_CLIP`, so raising
`CONTEXT_MARGIN` to 150 breaks the build rather than following. `pipeline.rs`'s
`QUEUE_LEN` assert divides by `MIN_PIECE_FRAMES` and multiplies
`listener::MAX_SECONDS`, `SAMPLE_RATE` and `FRAME_SAMPLES`, so the program
encodes the library's piece-count bound. On the options side, `policy::options`
hard-codes `fit(CONTEXT_MARGIN)`, `job.rs::preview_options` forces the same
margin for previews whatever the final options are, the bench's
`settings::options` overwrites `audio_context`, `score::run_options` passes
`policy::fit(args.margin)`, `settings::Window::context` wraps `policy::fit`
again, and fallback "off" is decided by mutating the ladder afterwards.

Owner: derive `PIECE_FRAMES = LONGEST_CLIP / FRAME_SAMPLES` with an assert that
it divides exactly, which needs the window arithmetic below `segmentation` (see
STR-041); `roest::listen` exposes `max_pieces(endpoint)` and the queue is sized
from it at run time, with `MAX_SECONDS` a listener default rather than a CLI
const; and `policy::options` takes a `Policy { language, beam: BeamWidth,
prompt, margin, fallback: Fallback }` whose `Default` is røst's tuning, built by
the bench, score, the CLI config and the defaults test alike, so
`benchmark_defaults_follow_the_transcription_policy` shrinks to "bench.toml
defaults deserialize to `Policy::default()`" or vanishes. (live D6, D10, lateral;
vad 2.7; cli-app 2.11; bench 2.4)

## CON-009 - "Qualified speech" is applied separately in each user of `Attempt`

`Attempt` (with `MAX_GAP`) is used by `Endpointer` (live) and `clip::attempts`
(whole clip), but `speech >= min_speech` is applied in each:
`self.qualified |= self.attempt.speech() >= self.min_speech` in one, and twice
in `clip::stretches`. Owner: `Attempt::new(min_speech)` with `qualifies()`.
(vad 3.3)

## CON-010 - Whether the last partial frame is judged

`Silero::probabilities` pads the last partial frame with zeros, so the clip path
can turn a ragged ending into an extra quiet frame that gives padding. `live`
and `listen` hand the partial tail to `finish` unscored. Both deliberate, two
answers. (vad lateral)

## CON-011 - The Silero weight names are listed twice and kept equal by a test

`vad/file.rs` lists the 15 weight-name suffixes so the fingerprint can blank
them; `Network::load` asks for the same names, partly built with
`format!("encoder.{i}...")`; `other_weights_load_but_another_network_does_not`
asserts the lists are equal. Owner: `network.rs` declares `const WEIGHTS: [(&str,
Shape); 15]`, `load` iterates it, `file.rs` reads it. (vad 2.8)

## CON-012 - Recognising and refusing a model file is done two ways over one ONNX reader

vad and wake both answer "is this the network I implement?" with an ONNX
fingerprint, under different blanking rules (vad blanks raw FLOAT payloads by
name suffix in nested graphs; wake blanks raw FLOAT payloads with a dimension
above 1 at the top level), look weights up differently (suffix match with a
uniqueness check, against `graph.tensor(exact)`), and fail differently: vad has
a typed `vad::Error`, while `crate::error::Error` (wake, wav) is a message plus a
source whose `From<onnx::Error>` turns the error into a string and sets `source:
None`, losing `kind`, `offset` and `field_path`, so wake cannot tell `NonFinite`
from `Invalid` and vad can. `wake::file::fixed` reports an unsupported export as
a string with both fingerprints, so nothing above can tell "wrong file version"
from "corrupt" from "not ONNX". `onnx::Tensor::finite_floats` checks shape and
finiteness although the module says it interprets nothing. `roest_whisper` has
its own `Error::Model(String)` of the same shape.

Owner: one `onnx::Recognize { nested, blank, known }` returning a typed
`Unknown { found, supported }`, and a shared typed `ModelError` (io, damaged,
unknown network, non-finite weight, shape, missing or duplicate weight) used by
both loaders, with `finite_floats` moving out of the reader into it and
`crate::error` shrinking to wav plus wake run time; an `UnsupportedExport {
found, expected }` would let the CLI name the fix ("use the v0.5.1 file"). See
STR-017 for whisper's and STR-030 for vad's own error split. (vad 2.9, 1.5,
3.4, 3.5; wake-listen 1.10; whisper-model 1.8)

## CON-013 - "A probability in 0..=1" is checked in three places and typed only in the program

`listen::Word::new` checks `threshold` in `0.0..=1.0` (prose error);
`classifier/read.rs` checks the verifier cutoff the same way;
`roest-cli/src/config.rs` has a `Probability` newtype, and `wakeword.rs` says
"The threshold is a Probability, so always in range" before calling
`Word::new(..)?`, which cannot fire by that argument. `vad::Threshold` is a
separate validated type, `Score { confidence: f32, rose }` and
`Classifier::score -> f32` are bare, and `RisingEdge::update(score, threshold)`
takes two swappable `f32`s. `sound_volume` is a `Probability` stripped to `f32`
by a `volume` deserializer: a volume is not a probability, it shares the range.
DTW distance is a bare `f32` range-checked by `dtw::valid_threshold` from
`detect::parse_threshold` and `EnrollmentData::parse`, and computed unchecked in
`from_arrays` (`min(MAX_DISTANCE)`, no lower bound).

Owner: `roest` owns one `Probability` (or `vad::Threshold` becomes the general
one), `Word::new` takes it and becomes infallible, `Classifier` stores its
verifier cutoff as one, and the CLI config deserializes straight into it; a
`DtwDistance` with the matcher whose `FromStr` and `Deserialize` do the range
check; a `Volume` in the CLI. (wake-listen 1.3; cli-app 1.3, lateral; vad 1.2)

## CON-014 - Which threshold a word uses is decided in the program

`wakeword.rs::ClassifierManifest::threshold` decides that the sidecar `.json`'s
`probability_cutoff` beats the config, and the config beats 0.5. That is
openWakeWord file semantics, like the verifier cutoff `read.rs` already takes
from inside the ONNX, so a second program, or the bench, must re-implement both
the precedence and the 0.5. Owner: `roest::wake` (or `listen::Word`) reads the
sidecar and resolves `ThresholdSource { Manifest, Configured, Default }`; the
CLI only logs the override warning from the typed result. (wake-listen 1.4;
cli-app 2.4)

## CON-015 - The endpoint threshold is passed twice to one recording

`Listener::frame` calls `Recording::new(self.endpoint.threshold,
Some(&self.endpoint))`: `Recording::new` gives the first to `Boundary` and the
second (which holds its own `threshold`) to `Endpointer`, so two copies reach two
consumers that could disagree, and the `live` and segmentation callers pass
`Threshold::default()` with an endpoint of their own. One threshold for cutting
and another for endpointing is not a meaningful configuration. Owner:
`Recording::endpointed(EndpointOptions)` and `Recording::open_ended(Threshold)`.
(vad 1.7; wake-listen 2.10)

## CON-016 - "A VAD frame is too short for a word to score twice" lives in prose

`Heard` has one bool per role and words are heard in order because a VAD frame
(`vad::FRAME_SAMPLES = 512`) yields at most one embedding (`wake::HOP = 1280`).
If `FRAME_SAMPLES` ever exceeded `HOP`, `Heard` would merge two rises and
"cancel wins over submit" would reorder words spoken in order. Owner: `const _:
() = assert!(FRAME_SAMPLES <= HOP);` in `listen/listener.rs`. Separately,
`audio::CHUNK_SAMPLES = 512` equals `FRAME_SAMPLES`, and whether that is on
purpose is not said in the code (see APP-007). (wake-listen 2.2; vad 2.7)

## CON-017 - How many hops before the first embedding is never named

The `Encoder` docs ("76 rows", "frames 4 through 79"), the `EmbeddingExtractor`
docs ("after 0.83 s"), `wake/tests.rs` (`hop >= 9`) and `listen/embedding.rs`
tests (`.saturating_sub(9)`) all depend on it. Owner: `Encoder::warm_up_hops()`
computed at `read` time, with the tests asserting against it. (wake-listen 2.4)

## CON-018 - The front-end file names and the test model lookup are spelled in several places

`"melspectrogram.onnx"` and `"embedding_model.onnx"` appear in
`roest-cli/src/embedding.rs`, `wake/tests.rs` (loaded, and excluded by stem from
the classifier sweep, which decides what a classifier file is by excluding two
stems) and `listen/embedding.rs` tests. The `ROST_TEST_WAKE_MODEL_DIR` fallback
is copied between `wake/tests.rs` and `listen/embedding.rs` ("mirrors the wake
module tests"). The classifier path is assembled by `format!("{}.onnx", model)`
in `wakeword.rs`. Owner: `wake::MEL_FILE` and `wake::ENCODER_FILE`, and one
test-support `model_dir()`. (wake-listen 2.5, 3.6; cli-app 1.5)

## CON-019 - Two loaders build the same wake front end

`EmbeddingExtractor::from_bytes` (library) and `roest_cli::embedding::load`
(CLI) each read `Mel` and `Encoder`, attach error context and compute
`ModelIdentity`. The CLI does not use `from_bytes` only because it wants the
path in the message, and only the library one is exercised by library tests.
`wakeword::word` is the same kind of file loader for `Classifier`. Owner: a
`load(path)` in `roest` (where `ModelIdentity::of` already lives), or a typed
error naming which file failed, serving the CLI, the bench and the second
program. (wake-listen 2.6; cli-app 3.7)

## CON-020 - Where the shared front-end models come from is answered twice

`wakeword::load` reads mel and embedding from `wake.models_dir` and each word's
classifier from its own `models_dir`, so a submit or cancel word with a
different `models_dir` silently gets the wake word's front end. Enrollment
decides the same separately: `wake_models_dir()` in `lib.rs` falls back to
`config::DEFAULT_MODELS_DIR`. Owner: a config field of its own for the front
end. (wake-listen 2.7)

## CON-021 - The order of observations is a protocol written in prose on both sides

`WakeDiag` relies on `Fed` coming after every other observation for the same
audio (`front_end_failed_now`); `Observation::Fed`'s doc states the order and
`WakeWords::hear` produces it, while the listener interleaves its own
observations (`Vad`, `RecordingStarted`) after `hear` returns. `WakeWords`'
`was_reset` / `reset_reported` is a two-flag handshake that lets the listener
report the reset itself. Owner: a per-chunk summary (scores, failures, peak,
samples) handed over once. (wake-listen 2.9, 3.3)

## CON-022 - The one-job-out live scheduling loop is written three times

`rost-bench/src/live.rs::replay`, `live.rs::clocked` and
`roest-cli/src/live_test.rs::Text` each push the audio that has arrived, call
`job()` if nothing is in flight, run it on a worker, hand back the result and
watch for `done`. `roest::live` documents the protocol in prose ("Hand each job
back once: ..."). They already disagree on errors (VL-010) and on cleaning
(BUG-111). Owner: `roest::live` ships the loop as a `Driver`/`Worker` that owns
the engine, the prepared options, the preview options and the cleaner, and
returns typed outcomes; callers supply a clock and an observer. The bench's two
modes become two clocks over one driver, live-test a third. `Replay`'s `jobs`,
`cancelled` and `pieces` counts would then be `Live::stats()`, since `Live`
already emits `Event::JobCancelled` and the bench should not need to know which
outcomes count as a cancellation. (bench 2.5, 3, 4.3)

## CON-023 - Whether a recording's text is finished

`Snapshot::done` (ended and nothing pending), `Live::text` and
`Sessions::pop_finished` each build a full `Snapshot`, cloning every string, to
read one bool; live-test's `drain` uses `finished().next().is_none()`.
`pop_finished` runs on every audio chunk in live-test. Owner:
`TextState::is_done(&Boundary)`. (live D8)

## CON-024 - Whether a cut piece is reported

`listen` emits `Event::Piece` only for a non-quiet cut (`take_piece` returns
`None` for a quiet one); `Driver::continued` independently checks `!cut.quiet`
before stashing `self.cut`, and `Driver::event(Piece)` then calls `.expect("a
piece was cut")`; likewise `ended` with `expect("a dictation ended")`. The
`continued`/`finished` callback followed by a separate `event` callback is a
split transaction kept honest by panics. Owner: `RecordingHook` hands the
`Sealed` and the event together, or the event carries the range. (live D5)

## CON-025 - Which tokens may follow and which are the candidates: two implementations kept equal by a test

`Rules::restrict` on a full row (`mask_suffix`, log-sum-exp of words and times,
`if all_times > likeliest { words.fill(-inf) }`); `search.rs` `Attempt::pick`
(`likeliest(scores, 1)` for width 1, `merge_endings` then `likeliest(scores,
width + 1)` otherwise); `head.rs` `Tiles::score` plus `Selection::finish`
re-deriving the same rule over 1024-token tiles (`stamps_only = row.times >
row.max`, the normaliser rebuilt from per-tile lanes, `count()` as `width == 1 ?
1 : width + 1`, `merge_endings` gated on `width > 1`); `Tiles::score` skipping
every word tile when all requests are `Last::Closing`, a third statement of
`mask_words`' "after a closing timestamp no word may follow"; and
`Decoder::forward` deciding per call whether the fused path applies (`level !=
Scalar && all requests share the isa && any is not sampling`). They agree, held
by `tiles_match_raw_probabilities_and_ties_including_mixed_draws`, which
exercises one vocabulary size, one `Window`, `time: 10`, `finished: None` and a
few widths, so drift under `finished: Some(..)` (which changes `merge_endings`)
or `suppress_non_speech: true` (which changes `mask_words`) is not caught.

Owner: one ranking function over a row presented as tiles, the slow path being
the one-tile case; `Rules` owns the mask, group rule, normaliser and a `Ranking {
count, merge_endings }` derived once from `Choice`, and the fused path only
supplies tiles. If bit-exactness between the two summation orders is why there
are two paths, make the slow path use the tiled summation too. See STR-019 for
where this module should live. (whisper-model 2.1)

## CON-026 - Whether a draft may be used: the sites already disagree

`Engine::check_preview` requires width 1, timestamps off, no fallback;
`decode_one` requires `!draft.is_empty() && width == 1 &&
fallback_temperatures.is_empty()` and does not check timestamps, unreachable
today only because the public entry is `preview_mel`; `transcribe_in` applies
`draft.filter(|_| first == 0)`; `decode_window_with_draft`'s doc restates it.
Owner: the preview options type of STR-013, which cannot express width,
timestamps or fallback, leaving `decode_one` nothing to re-check.
(whisper-model 2.2)

## CON-027 - Whether a window is eligible for missed-speech recovery

`transcribe_in` checks `recover_missed_speech && timestamps &&
max_tokens.is_none() && advance == longest_advance() && last token ==
end_of_text`; the `TranscribeOptions::recover_missed_speech` and
`Engine::transcribe` docs restate the option half in prose; `recovery::retry`
has a second gate (`frames < 3 * GAP`, gap after the last segment `< GAP`,
`pause`). The option half is a property of the prepared options recomputed per
window, and `validate` accepts the combination it excludes and silently ignores
it. Owner: `PreparedOptions` (or the `Timing` type of STR-013) resolves the
option half once; `recovery` owns the per-window half, including the "ended at
the end token with the longest advance" test now in the engine. (whisper-model
2.3, 1.4)

## CON-028 - Moving segments from a window's clock to the clip's

`transcribe_windows` (`segment.start += frame_time(first)`), `recovery::retry`
(`segment.start += frame_time(cut)` for the right half), `transcribe_in`
(`decoded.report.start = frame_time(first)`), and `segments::cut` clamping
window-relative times to `longest_advance`. Both offset sites mutate the same
`Segment` type, window-relative in `DecodedWindow` and clip-relative in
`Transcript`. Owner: a `WindowSegments` with one `fn at(self, offset: Frames) ->
Vec<Segment>`, or segments kept in frames until `Transcript` is built.
(whisper-model 2.4)

## CON-029 - What kind of token an id is

`Rules::time` (`checked_sub(timestamp_begin)`), `Vocab::piece` (`id >=
end_of_text` gives no bytes), `Vocab::find` and `Vocab::new`
(`0..end_of_text`), `decode_one`'s draft filter (`take_while(id <
end_of_text)`), `Rules::mask_suffix` and `merge_endings` (index arithmetic
around `end_of_text` and `timestamps()`), `Text::counted` (`last ==
end_of_text`), `transcribe_in` (`tokens.last() == Some(&end_of_text)`), and
`Tiles::score` (`end_of_text / WORDS` picks the suffix tile assuming the end
token and all timestamps share the last tile, which holds for 51864..51866
vocabularies and 1024-wide tiles and nothing asserts). Owner:
`SpecialTokens::classify(u32) -> Token { Text(TextId), EndOfText,
Timestamp(Positions), Other(Special) }` (STR-012), plus a const or load-time
assert for the tile assumption. (whisper-model 2.5)

## CON-030 - "What is left is too short to hold speech": three formulas in two units

`transcribe_windows` (`frames - first > TOO_SHORT` starts a window),
`Rules::is_clip_end` (`time + TOO_SHORT >= remaining`), and
`Rules::merge_endings` (`remaining.saturating_sub(TOO_SHORT).div_ceil(FRAMES_PER_POSITION)`
as the first clip-ending step); `Search::stop` and `segments::cut` call
`is_clip_end`. They agree (checked by hand: all reduce to `remaining - t <= 10`
frames). Owner: `Window::is_clip_end(Frames)` and `Window::first_clip_end_step()
-> Positions`, derived from each other. (whisper-model 2.6)

## CON-031 - The full audio context is a constant and a model field, and its validity is checked three times

`WINDOW_POSITIONS` (lib.rs) and `Dims::audio_context` (from the file);
`check_contexts` in `loader/file.rs` refuses any file where they differ, yet
every call site threads `full = model.dims.audio_context` through
`AudioContext::positions(frames, full)`, `Window::for_remaining(.., full)`,
`Pass::pair` and rost-bench, while `roest::live::policy` and `mel::BATCH_FRAMES`
use the constant. `OptionError::ZeroFullAudioContext` exists for a value the
loader makes impossible. Validity: `TranscribeOptions::validate`
(`Positions(0)`), `AudioContext::positions` (outside `1..=full`, `full == 0`),
and `Engine::prepare_options` calling `positions(0, full)` purely to trigger the
second check. Implied but unchecked: `SpecialTokens::for_vocab_size` produces
exactly `WINDOW_POSITIONS + 1` timestamps (only the vocab unit test asserts
`+ 1501`), which `Rules` relies on via `latest_step = window.positions()`.

Owner: keep the constant, delete the `full` parameter and
`ZeroFullAudioContext`, make `check_contexts` also assert the timestamp count,
and with `NonZero` positions (STR-013) validity collapses to a range check at
construction. The alternative, the model as owner, would make `roest::live` size
pieces from a loaded engine, which the loader comment says is deliberately
avoided. (whisper-model 2.7, 2.8)

## CON-032 - Whether text is too long to have been said: two crates, two units

`roest_whisper::engine::recovery::credible` (`letters * FRAMES_PER_SECOND <=
frames * MAX_LETTERS_PER_SECOND`, letters by `char::is_alphanumeric`) and
`roest::live::filter::is_impossibly_long` (`letters(text) * SAMPLE_RATE >
MAX_LETTERS_PER_SECOND * n_samples`, with its own `letters`). They share the
constant and re-implement the count and comparison, in frames against samples,
and agree on the boundary today. Owner: one public `is_plausible_speech(text,
duration)` in roest-whisper. (whisper-model 2.9)

## CON-033 - The prompt's length is counted in the loader and built in decoding

`loader::file::check_contexts` hard-codes the prompt length (4 multilingual, 2
English) to refuse models with no room for text; `decoding::prompt` builds the
actual prompt and checks it against the context again
(`OptionError::TextContext`). If the prompt gains a token (a translate task),
the loader's count drifts silently. Owner:
`SpecialTokens::minimal_prompt_len(timestamps)` used by both. (whisper-model
2.11)

## CON-034 - Three rules for turning segments into text

`Transcript::text` concatenates the segments and trims the result;
`filter::join_and_filter` trims each segment and joins with `" "`;
`transcribe.rs::whisper_cpp` reimplements concatenate-and-trim on whisper.cpp
segments so its digest matches rost's. The cross-engine verdict holds only
because the third copy matches the first, and the raw benches use the first
while the product uses the second, so whitespace alone can split raw from clean
text. `stt.rs`'s warm-up also runs `join_and_filter` only to log, while
dictations go through `Cleaner`: a small third copy of "how a report becomes
text". Owner: `roest_whisper::transcript::join(segments)` serving the engine and
the whisper.cpp adapter, with the filter stating where it differs. (bench 1.8;
live lateral)

## CON-035 - Which beam widths are allowed is decided at five sites

`roest_whisper::options::MAX_BEAM_WIDTH` and `TranscribeOptions::validate`;
`settings::beam`, a clap parser re-checking `1..=MAX_BEAM_WIDTH`; `bench.toml`
`bench_params.window.beam` `min = 1, max = 8`, kept in step by the pairwise test
`benchmark_defaults_follow_the_transcription_policy`; the CLI config's
`beam_size: NonZeroU8` then `validate()`; and `policy::options` mapping 1 to
`Search::Greedy` and anything else to `Search::Beam { width }`.
`Search::Beam { width: 1 }` is constructible and a second spelling of `Greedy`
(and BUG-112 maps it differently for whisper.cpp). `validate` also refuses
`Beam { width: 0 }` at run time, and `Session::new` re-checks against
`model.max_beams()`, which is a deliberate guard for `TokenModel` implementors.
Owner: a `BeamWidth` newtype in roest-whisper (1..=MAX via `TryFrom<u8>` and
`FromStr`, `Search::from(BeamWidth)` the only way to make a `Search`, `Beam`
holding a width of at least 2), used by clap, serde and the policy; brokkr's
`max = 8` checked by asking the binary (`rost-bench limits`). (bench 2.1;
whisper-model 1.3, 2.12)

## CON-036 - Whether a device is a usable microphone is decided six times

`pulse::parse_devices` (`monitor = Capture && related.is_some()`);
`pulse::matching` filters `!d.monitor` (exact and substring);
`audio::choose_device` filters again for the "There are: .." list of
`NotFound`; `audio::list_devices` filters for the "Microphone:" lines;
`Connection::record` rejects `device.monitor` after the server picked; and
`Connection::recorded` treats `RECORD_STREAM_MOVED` as fatal so a move to a
monitor is never heard. They agree; allowing monitors in `matching` (say for a
record-what-plays test mode) would make the error list and the listing
disagree. Owner: the distinction as a type at parse time (`Source::Microphone |
Monitor { of }`, or `Device { kind }`), with the second to fourth sites consuming
microphones only; `record`'s check stays as a deliberate chokepoint. (cli-io 2.1)

## CON-037 - Which device is used when none is named, or several match

`config::DeviceChoice::from` decides `"default"` means the server default;
`audio::choose_device` decides `ServerDefault -> None`, no match is `NotFound`,
several give the first with a warning unless it is `previous`; `pulse::matching`
decides exact name beats substring and `previous` sorts first;
`Connection::record` insists a named source is honoured (`ensure!(device.name ==
source)`) and sends "don't move" on its own `source.is_some()`;
`Connection::play` makes the same "don't move if named" choice on its own.
`choose_device` lives in `audio.rs` but serves `playback.rs` too, so the capture
module owns a playback decision, and the two halves resolve at different times
(BUG-106). "Server default" is spelled `sink.unwrap_or("server default")` twice
in `playback.rs`, while `lib.rs` logs `microphone = ?audio_stream.device_name()`
(so `None`). Owner: a `devices` module above `pulse` owning `DevicePattern ->
Target` resolution including the ambiguity warning, used by capture and
playback, and `Display for Target` (see STR-046). (cli-io 2.2, 2.7)

## CON-038 - "Has the microphone been silent too long" is answered by two clocks reset together by hand

`audio::read_audio` checks `socket_deadline` (an `Instant`, which stops during
suspend) and `capture_deadline` (CLOCK_BOOTTIME, which does not), reset together
in one `if`; an edit that resets one and not the other gives a hang across
suspend or a spurious timeout. Owner: a `Watchdog` holding both, with
`arm(timeout)`, `socket_deadline()` and `expired(now)`. Separately,
`Connection`'s one `deadline` field means the request budget from `open` during
setup and is overwritten by `set_deadline` for playback (the clip's duration
plus 5 s); `record()` and its follow-up `device()` run on the deadline set at
`open`, so the handshake eats into stream setup, and `play()` uses it for both
sending and draining. The per-operation budget should be an argument or a
property of the stream handle. (cli-io 2.5)

## CON-039 - Interrupting a sound server connection from another thread is done two ways

`Capture` clones the socket after open (`Connection::socket`) and shuts it down
on drop; `AudioPlayer` uses `Connection::open_with(on_connect)` and a
`Mutex<PlaybackStop { stopping, socket }>` so it can also interrupt the
handshake. Capture has the same exposure without the cure: the main thread
blocks in `Capture::start` up to `SERVER_LIMIT` on a hung server, and the first
Ctrl+C only sets a flag, so only the second exits. Owner: an `Interrupt` handle
minted by `pulse` before connect (the socket clone plus a stopped flag), used by
both. (cli-io 2.6)

## CON-040 - Where key and value of a position live in a cache is derived by hand at about ten sites

`Shape::write_head` (float layout, both lane counts); `Part::write`'s `Halves`
branch (keys at `part[..width]` by lane, values at `width + lane * padded /
LINE`); `AudioHead::write` (`(col + i) * LINE + lane` and `(LINE + lane) * width
+ col`, using `width` where the layout says `padded`, correct only because
`Gemm::audio` routes `width % 32 != 0` to `audio_rows`, with a comment and no
assert); `KeyValues::copy_from` (both branches split keys and values by hand);
`KeyValues::row` (scalar); `KeyValues::line`; `vector::sum_values`
(`source.line(head, at) + source.width() + strip`, the vector kernels knowing
keys take `width` lines before the values); `decoder::causal_values`;
`decoder::sum_panels`; and the test helper `read`. Half-word counts are spelled
`chunk() / LINE` in `grow`, `store_window` and `copy_from` and
`chunk().div_ceil(LINE)` in `parts`, equal for the vector layout only. None
disagree today; changing the layout means editing all of them. Owner: a `Layout`
value (today's `Shape`, made crate-public) with `key_line(h, p_chunk, dim)`,
`value_line(h, p, strip)` and `value_float(h, p, col)` that every writer and
vector reader calls; `AudioHead` holds a `Shape`, and until then
`assert_eq!(shape.width, shape.padded)` in `audio_heads`. See STR-001 for the
split of `KeyValues` by role. (whisper-kernels 2.2, 1.4, 4.3)

## CON-041 - The attention scale is computed in three kernels from whatever width the queries have

`scalar::attention`, `vector::decoder::attention_in` and
`vector::flash::flash_body` each compute `1/sqrt(head_width)`; the two vector
ones use `queries.width()` after `columns(head * width, width)`, so a caller
passing full-state queries would get a wrong scale silently. Owner:
`KeyValues::attention_scale()` or a field of `Shape`. (whisper-kernels 2.4, 4.5)

## CON-042 - Stacked matrix layouts are offset-computed by every caller

QKV `[q; k; v]`, each `state` wide: documented in `model.rs`, sliced by
`Compute::project` (`from[..state]`, `columns(state, 2 * state)`) and
`Window::self_attention` (`columns(state, 2*state)`, `columns(0, state)`), with
`KeyValues::store` and `Part::write` taking "key then value" in one row. Audio
stacks `[layers][K, V][state]`: documented in `model.rs`, computed in
`Gemm::audio` (`first = i / heads * 2 * state + i % heads * width`, `offset in
{0, state}`), `Gemm::audio_rows` (`layer * pair`) and `Inputs::audio` (`layers =
rows / (2 * state)`). Owner: a `StackedLinear` / `Qkv` at the model-kernel
boundary handing out `Rows` views (`.queries()`, `.keys_values()`,
`.layer(i)`). (whisper-kernels 2.5)

## CON-043 - Two GEMM drivers and two integer tiles are held bit-equal by pairwise tests

`products.rs` (decoder: few rows, threads split weight rows) and `gemm.rs`
(encoder: a task owns a strip for all positions) drive the same micro-kernels,
and `gemm.rs`'s header promises "Each sum follows the decoder kernel's K order,
including across slices", a cross-file bitwise contract held by
`window_products_match_row_blocks_bit_for_bit`,
`single_tile_window_layers_match_the_decoder_operations_bit_for_bit` and
`stacked_audio_matches_independent_products_bit_for_bit`, which catch drift only
on the shapes they try. Inside `products.rs`, `integers` picks
`packed_products` (5 rows or fewer) or unpack plus `integer_products` by
`sums.len()`, a row count that comes from `Compute::for_blocks` and so from the
thread count; the two are bitwise-equal by construction and held by
`packed_and_scratch_tiles_agree_at_the_integer_limits`, and if they drifted
results would depend on thread count, which the module docs forbid, while no
test runs one input through both thread counts at the 5/6 boundary unless
`products_of_any_shape` happens to. Owner: one K-loop abstraction both drivers
call, with the summation order in one place, and one generic integer tile over a
`WeightSource` (`Group` or `Packed`) so the packed and scratch paths are the same
code, chosen for speed only; and the thread-independence property harness of
STR-010. The duplicated `FLOAT_DEPTH = 256` is in WSP-012. (whisper-kernels 2.6)

## CON-044 - Quantized activations and q5_0 scales each have two representations

`Matrix` documents the activation rule (`max|x| / 127`, `SMALLEST_ACTIVATION`),
and `scalar::quantize` and `vector::quantize_body` implement it, held by
`every_kernel_quantizes_activations_alike`. That is the module's stated
reference-against-fast design, but the scalar side produces `Block` (i8 plus f32
scale) and the vector side `InputBlock` (with the pair `correction`), with no
conversion, so the test compares through products; a test-only `From<InputBlock>
for Block` would compare them directly. q5_0 decoding is in `q5_0::unpack`,
`Packed::set_file_block`, `Packed::get` and `vector::quads`, pinned by
`packed_file_blocks_match_unpack_then_pack_bit_for_bit` and
`packed_scales_widen_exactly`; deliberate, but `q5_0::f16_to_f32` and
`Simd::scales` are two binary16 decoders, and the non-finite guard in
`from_q5_0` (`b[1] & 0x7c == 0x7c`) exists because `Simd::scales` is wrong for
infinities and NaNs, a precondition that lives far from the code that needs it.
Owner: a `FiniteF16` newtype held by `Packed::scales`, next to `scales`.
(whisper-kernels 2.8, 2.9)

## CON-045 - The ISA level names are four hand-kept lists

`roest_whisper::kernels::Level` is mirrored by `kernel.rs::IsaLevel` (clap),
`main.rs::build` (frozen strings), `bench.toml` `choices =
["scalar","avx","avx2"]`, and `kernel.rs`'s own `match` back to `Level`. Owner:
`Level::ALL` plus `name()` (or `Display` and `FromStr`) in roest-whisper, with the
bench deriving `ValueEnum` through one adapter and the frozen display spelling
in one table. (bench 2.9; whisper-kernels 1.1)

## CON-046 - Which dictation an event belongs to has three identities

Only `listen::Event::Started` carries `dictation_id: u64`; `Piece`, `Finished`
and `Abandoned` do not, so `pipeline::Pipeline` stores `dictation_id` and
`recording: Option<Arc<AtomicBool>>` to remember which dictation the next event
belongs to, and the worker's `Pending` identifies a dictation by `Arc::ptr_eq` on
the abandonment flag. `live::ListenerEvent::Finished` does carry an id and
`ListenerEvent::Abandoned` carries none, so the two event enums disagree in
shape, and live-test's `ended: VecDeque<(u64, Instant)>` cannot match an
abandon. `Pipeline` re-derives "is a recording open" from the event sequence and
has an error path, "Received dictation audio without a wake word", for a
sequence the listener cannot produce; `LiveListener` tracks its own
per-dictation state too. The bare `u64` is swappable with sample positions in
the observer signature `FnMut(u64, Observation)`. Owner: a
`DictationId(NonZeroU64)` minted only by the listener and carried on every
event; the pipeline keys `Pending` on it and the flag becomes only a flag. Job
identity in `roest::live` has the same problem (BUG-113). (cli-app 1.2, 2.2;
live T6; wake-listen 1.5)

## CON-047 - Setting up whisper from `[stt]` is assembled twice

`stt::Transcriber::new` does `options(config)`, `Engine::load`, `Cleaner::new`,
`prepare_options`, a warm-up decode and a compute log; `live_test::run` does
`stt::options`, `Engine::load`, `Job::prepare_preview`, `Cleaner::new`,
`prepare_options`, with no warm-up and no compute log, so live-test's first
final is slower than røst's and its "final in Xs" is not representative. Any new
option or prepared pass must be added in both. Owner: one `Decoders` builder (in
`stt.rs`, or in `roest::live` if the preview belongs there), with live-test
asking for the preview pass in addition. (cli-app 2.5, lateral)

## CON-048 - Ctrl+C is handled twice

`lib::set_ctrlc_handler` sets the flag and unparks on the first press, and exits
with `EXIT_INTERRUPTED = 130` and a message on the second; `live_test::run` has
its own inline handler with no unpark, a literal 130 and no message. Owner: one
helper with the exit code once. (cli-app 2.6)

## CON-049 - What happens when audio is lost differs per command

The main loop loses the dictation via `audio_lost`, then reopens until shutdown;
live-test loses the dictation, drains finals and returns, so "listens like røst"
stops on the first interruption; enroll and detect `?` out of the command.
Within the library, `Listener::audio_lost_with` resets the wake words but not
the VAD, harmless because the VAD resets at each wake, but unstated and a third
place deciding what a gap clears. Owner: the receive and reopen loop
(`receive_until_shutdown`, `reopen_until_shutdown`) as a reusable driver that
live-test also uses, and one statement of what a gap resets. (cli-app 2.7;
wake-listen other)

## CON-050 - The listener and its config sections are assembled from several shapes

`listener::new(vad, wake, submit, cancel)` is called with the same four fields
from main, probe-dictation and live-test, and `wakeword::load` from
probe-wakeword; `Config`, `WakeConfig` and `DictationProbeConfig` each repeat
the three word fields. `[wake_word]` deserializes as `WakeWordConfig` and as
`EmbeddingConfig`, `[vad]` as `VadConfig` and as `EnrollmentVadConfig`, sharing
`default_vad_model` and `default_models_dir` so they agree today, and
`VadConfig::for_enrollment` overwrites the user's endpoint values keeping only
`model_path`, a third shape. Nothing tests that the subcommand structs and
`Config` agree on a section, and they already differ in `deny_unknown_fields`
(BUG-110). Owner: a `ListenConfig { vad, words: WakeConfig }` sub-struct with
`listener::new(&ListenConfig)`, and one serde shape per section. (cli-app 2.8,
2.9, 3.8)

## CON-051 - Vocabulary validity is checked twice

`config::vocabulary` rejects entries empty after trim or with edge commas;
`stt::prompt` trims and filters empties again, dead given the first. Owner: the
deserializer, with a `VocabularyWord` type saying it. The empty-string prompt
convention behind it is in STR-063. (cli-app 2.10)

## CON-052 - The PCM-16 mapping is split between the reader, the dump writer and other scales

`wav::parse` divides by `PCM_FULL_SCALE = 32767`, and the dump writer `WavDump`
in `roest-cli/src/audio.rs` multiplies by it, with the comment "Keep this
conversion paired with the dump writer"; a change to its rounding or clamping
would be caught only by the CLI dump test. The wake embedding
(`listen/embedding.rs`) scales by `i16::MAX` independently, and roest-whisper,
the bench kernels (BUG-115) and the Silero tests use 32768. `-32768 / 32767`
reads back as -1.00003, slightly outside [-1, 1]. Owner: `roest::wav` holds both
directions, with `WavDump` moving there as a `Writer` (or `Dump`) beside
`parse`, `PCM_FULL_SCALE`, `wav_header` and `MAX_MONO_SAMPLES`, so the bench gets
a writer too. (live D9; cli-io 3.1; bench 1.5)

## CON-053 - The whisper.cpp restrictions are checked in Rust and in Lua, in different forms

`transcribe.rs::run` (`ensure!` no prompt, `as-stored` weights, no
`fit-then-full`) and `transcribe.lua::validate` decide the same thing and
already disagree in form: Lua checks the prompt key is `"none"`, Rust checks the
prompt text is empty, so a `data.prompts` entry with empty text under another
name passes Rust and fails Lua. Owner: the Rust side alone, exposed as
`rost-bench validate ...` so Lua can fail before building, or the restriction
moved into the bench's `Engine` type (CON-055). (bench 2.6)

## CON-054 - The bench report contract has hand-kept copies, partly checked

`REPORT_SCHEMA` is in `main.rs` and `report.lua`, synced by a comment; the work
counters are in `main.rs::work` and Lua `work_fields`, synced by a test that
string-parses Lua; the per-bench `FIELDS` lists in each Lua script and the
`json!` keys in each harness are not synced at all, so a rename fails at bench
time. `transcribe.rs` and `live.rs` each write `if text.is_empty() { "no text" }
else { digest(..) }` into `"text"`, one decision in two places and a field that
mixes a sentinel with a hex digest. For whisper.cpp the report's `threads` is the
requested count, for rost the actual count. Owner: typed `#[derive(Serialize)]`
report structs per bench in one `report.rs`, a `Verdict::Empty |
Verdict::Digest(Digest)` serialized in one place, `threads_requested` and
`threads_used`, and the binary printing its own field manifest (`rost-bench
schema`) that Lua copies. (bench 2.7, 1.7, 3)

## CON-055 - The audio-cache format axis is spelled three ways in the bench

`transcribe` spells it in the engine name (`Engine::RostBf16`), `encode` as
`--audio-cache f32|bf16`, `score` as `--audio-cache` with a default, and the
record cannot tell `rost` from `rost-bf16` except by the engine string. Owner:
one flag everywhere with `Engine::{WhisperCpp, Rost}`, and "whisper.cpp takes no
audio cache, prompt or encoder weights" as a `RostOnly { prompt, encoder_weights,
audio_cache }` that only `Rost` carries, so the `ensure!`s become
unrepresentable. `ContextMode::FitThenFull` is rost-only too. (bench 2.8, 3)

## CON-056 - Kernel case names must equal the TOML keys, and nothing checks it

The `Kernel` clap value names must equal the keys of `bench.toml
[data.kernels]`; a kernel without a count, or a count with no kernel, fails only
when run. Owner: `kernel.rs` carries each case's count (it already freezes its
shape there) and brokkr reads it from the binary; meanwhile, a test walking
`Kernel::value_variants()` against the TOML keys. (bench 2.10)

## CON-057 - The speech files are pinned by two hashes

`bench.toml` pins each WAV with an xxhash and `fasit.json` pins the same files
with an FNV-1a `digest`, checked in `score::load_clip`. Owner: one;
`fasit.json` could name a recording key from `bench.toml`, or drop its digest and
trust brokkr's. (bench 2.11)

## CON-058 - How a VAD load failure reads is decided in the bench, twice

`score.rs` and `live.rs` both special-case `roest::vad::Error::Io` so its
context is not doubled, and decide from it whether a missing VAD is fatal, which
works only because the caller knows which variants are possible. Owner:
`roest::vad::Error`'s `Display`, or a `Silero::load` whose error already carries
the path, as roest-whisper's loader does in `Error::Io`; see STR-030. (bench 1.6;
vad 1.4)
