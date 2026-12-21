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
instead: WSP-005, WSP-009, WSP-010, WSP-011, WSP-012 and WSP-013 in
`notes/hygiene-whisper.md`, VL-006 in `notes/hygiene-vad-live.md`,
APP-001, APP-015 and APP-020 in `notes/hygiene-app.md`, BEN-006 in
`notes/hygiene-bench.md`. Each entry names the scope reports it came from, in
parentheses. Unverified: hunters read the code and did not run it.

## CON-001 - The sample rate is four constants held together by pairwise asserts

`roest_whisper::SAMPLE_RATE: usize`, `roest::vad::SAMPLE_RATE: usize`,
`roest::wake::SAMPLE_RATE: usize` and `roest::wav::SAMPLE_RATE: u32` all say
16 000. They are cross-asserted pairwise in `roest-cli/src/lib.rs` (vad = whisper,
vad = wav, with an `as usize`), `live/mod.rs` (vad = whisper) and
`rost-bench/src/live.rs` (vad = whisper). Nothing asserts `wake` against the
rest, yet `listen::Listener` feeds the same frames to `WakeWords` and the VAD
`Stream`. The protocol tests use 16_000 as a fixture rate.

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
- `segmentation.rs`: `LONGEST_CLIP / FRAME_SAMPLES`, `10 * SAMPLE_RATE / FRAME_SAMPLES`, `2 * ...`
  and the preview windows. The 6 s minimum rounds up to 188 frames while the
  10 s maximum rounds down to 312. `live/preview.rs` uses `8 * FRAME_SAMPLES`.
- integer frame counts with the duration only in a comment: `attempt::MAX_GAP =
  10`, `MIN_WORD_GAP = 10`, `cut::MIN_PAUSE = 3`. `attempt.rs` says "use the same
  gap for clip grouping and live speech qualification", which covers two of the
  three 10s; `MIN_WORD_GAP` is independent.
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
`clip::attempts` uses `is_speech` only. `Boundary::audible` keeps anything other
than known quiet, while `Boundary::first_speech` requires a known speech score.
"Silence" means "below the threshold" in `End::Silence` and "clearly quiet" in
cuts and `Sealed::quiet`; both are deliberate, but share one word and nothing in
the types separates them. A frame of 0.4 counts toward ending the recording, is
not quiet enough to cut in, and keeps a piece audible. Owner:
`Threshold::verdict(Score) -> Verdict { Speech, Unsure, Quiet, Unknown }`, each
consumer matching the case it means (see STR-028). (vad 2.2)

## CON-006 - Represent failed VAD frames in the score type

`listen::listener::frame` converts a detector error to `None` and reports
`Observation::VadFailed`. How unknown scores count is still expressed with
`Option<f32>` at `Threshold::is_known_quiet`, `Boundary::first_speech` and
`Endpointer::push`. Consider a shared score type alongside CON-004. (vad 2.5, 1.2)

## CON-008 - The bench and the CLI build transcription options in stages

`roest::transcribe::policy::options` sets the default margin, then the bench's
`settings::options` overwrites the audio context and clears the fallback ladder
for "off". Both `score::run_options` and `settings::Window::context` build the
fitted context. Previews always use the default margin regardless of the
requested final options.

The CLI still sets `MAX_SECONDS` in `listener.rs`. Consider a listener default
for this limit. The driver budgets audio in samples and updates in bytes,
so there is no queue sized by a maximum piece count.

Consider building final options from a `Policy { language, beam: BeamWidth,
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

Owner: `roest` owns one `Probability` (or `vad::Threshold` becomes the general
one), `Word::new` takes it and becomes infallible, `Classifier` stores its
verifier cutoff as one, and the CLI config deserializes straight into it; a
`Volume` in the CLI. (wake-listen 1.3; cli-app 1.3, lateral; vad 1.2)

## CON-014 - Which threshold a word uses is decided in the program

`wakeword.rs::ClassifierManifest::threshold` decides that the sidecar `.json`'s
`probability_cutoff` beats the config, and the config beats 0.5. That is
openWakeWord file semantics, like the verifier cutoff `read.rs` already takes
from inside the ONNX, so a second program, or the bench, must re-implement both
the precedence and the 0.5. Owner: `roest::wake` (or `listen::Word`) reads the
sidecar and resolves `ThresholdSource { Manifest, Configured, Default }`; the
CLI only logs the override warning from the typed result. (wake-listen 1.4;
cli-app 2.4)

## CON-016 - "A VAD frame is too short for a word to score twice" lives in prose

`Heard` has one bool per role and words are heard in order because a VAD frame
(`vad::FRAME_SAMPLES = 512`) yields at most one embedding (`wake::HOP = 1280`).
If `FRAME_SAMPLES` ever exceeded `HOP`, `Heard` would merge two rises and
"cancel wins over submit" would reorder words spoken in order. Owner: `const _:
() = assert!(FRAME_SAMPLES <= HOP);` in `listen/listener.rs`. (wake-listen 2.2; vad 2.7)

## CON-018 - The CLI probe test repeats the wake fixture directory lookup

`wake_probe_scores_and_times_survive_rechunking` in `roest-cli/src/lib.rs`
and `roest/src/wake/fixtures.rs` both resolve `ROST_TEST_WAKE_MODEL_DIR`
and its fallback. The probe test feeds `WakeWords::process` directly.
Consider moving its score and timestamp comparison into the library tests
where the fixture helper is available under `cfg(test)`.

## CON-020 - The shared wake front end is configured on one classifier

`wakeword::load` reads mel and embedding from `wake.models_dir` and each word's
classifier from its own `models_dir`, so a submit or cancel word with a
different `models_dir` silently gets the wake word's front end. Owner: a
config field of its own for the front end. (wake-listen 2.7)

## CON-021 - The order of observations is a protocol written in prose on both sides

`WakeDiag` relies on `Fed` coming after every other observation for the same
audio (`front_end_failed_now`); `Observation::Fed`'s doc states the order and
`Detectors::hear` produces it, while the listener interleaves its own
observations (`Vad`, `RecordingStarted`) after `hear` returns. Consider
a per-chunk summary (scores, failures, peak,
samples) handed over once. (wake-listen 2.9, 3.3)

## CON-024 - Whether a cut piece is reported

`listen` emits `Event::Piece` only for a non-quiet cut; `Driver::continued` also calls `Sealed::cut_forced`
before stashing `self.cut`, and `Driver::event(Piece)` then calls `.expect("a
piece was cut")`; likewise `ended` with `expect("a dictation ended")`. The
`continued`/`finished` callback followed by a separate `event` callback is a
split transaction kept honest by panics. Owner: `RecordingHook` hands the
`Sealed` and the event together, or the event carries the range. (live D5)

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

## CON-029 - Recovery checks the last token id again

In `crates/roest-whisper/src/engine.rs`, `transcribe_in` compares
`decoded.tokens.last()` with the vocabulary's end token before trying
recovery. Use `decoded.report.stop == StopReason::EndToken` here. The
search has already classified the chosen token and recorded why it stopped.

## CON-030 - Use the window's clip boundary when starting the next window

`transcribe_windows` in `crates/roest-whisper/src/engine.rs` still compares
`frames - first > TOO_SHORT` directly. Have the loop ask the same question as
`Window::is_clip_end` at offset zero, before choosing an audio context. Keep
the frame threshold private to `token_model/window.rs` and drop its re-exports.

## CON-031 - The full audio context is a constant and a model field, and its validity is checked three times

`WINDOW_POSITIONS` (lib.rs) and `Dims::audio_context` (from the file);
`check_contexts` in `loader/file.rs` refuses any file where they differ, yet
every call site threads `full = model.dims.audio_context` through
`AudioContext::positions(frames, full)`, `Window::for_remaining(.., full)`,
`Pass::pair` and rost-bench, while `roest::transcribe::policy` and `mel::BATCH_FRAMES`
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
`roest::transcribe::filter::is_impossibly_long` (`letters(text) * SAMPLE_RATE >
MAX_LETTERS_PER_SECOND * n_samples`, with its own `letters`). They share the
constant and re-implement the count and comparison, in frames against samples,
and agree on the boundary today. Owner: one public `is_plausible_speech(text,
duration)` in roest-whisper. (whisper-model 2.9)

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
`cli::beam`, a clap parser re-checking `1..=MAX_BEAM_WIDTH`; `bench.toml`
`bench_params.window.beam` `min = 1, max = 8`, kept in step by the pairwise test
`benchmark_defaults_follow_the_transcription_policy`; the CLI config's
`beam_size: NonZeroU8` then `validate()`; and `policy::options` mapping 1 to
`Search::Greedy` and anything else to `Search::Beam { width }`.
`Search::Beam { width: 1 }` is constructible and a second spelling of `Greedy`
in the library API. `validate` also refuses
`Beam { width: 0 }` at run time, and `Session::new` re-checks against
`model.max_beams()`, which is a deliberate guard for `TokenModel` implementors.
Owner: a `BeamWidth` newtype in roest-whisper (1..=MAX via `TryFrom<u8>` and
`FromStr`, `Search::from(BeamWidth)` the only way to make a `Search`, `Beam`
holding a width of at least 2), used by clap, serde and the policy; brokkr's
`max = 8` checked by asking the binary (`rost-bench limits`). (bench 2.1;
whisper-model 1.3, 2.12)

## CON-039 - Interrupting a sound server connection from another thread is done two ways

`Capture` clones the socket after open (`Connection::socket`) and shuts it down
on drop; `AudioPlayer` uses `Connection::open_with(on_connect)` and a
`Mutex<PlaybackStop { stopping, socket }>` so it can also interrupt the
handshake. Capture has the same exposure without the cure: the main thread
blocks in `Capture::start` up to `SERVER_LIMIT` on a hung server, and the first
Ctrl+C only sets a flag, so only the second exits. Owner: an `Interrupt` handle
minted by `pulse` before connect (the socket clone plus a stopped flag), used by
both. (cli-io 2.6)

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

Every public `live::Update` carries the dictation's id, but inside the library
only `listen::Event::Started` and `ListenerEvent::Finished` do:
`ListenerEvent::Abandoned` carries none, so the dictation driver's owner keeps
`current` to know which dictation an abandon or a cut belongs to, and
`LiveListener` tracks the same per-dictation state again in `Sessions::active`.
The bare `u64` is swappable with sample positions in the observer signature
`FnMut(u64, Observation)`. Owner: a `DictationId(NonZeroU64)` minted only by the
listener and carried on every event. (cli-app 1.2, 2.2; live T6; wake-listen 1.5)

## CON-048 - Ctrl+C is handled twice

`lib::set_ctrlc_handler` sets the flag and unparks on the first press, and exits
with `EXIT_INTERRUPTED = 130` and a message on the second; `live_test::run` has
its own inline handler with no unpark, a literal 130 and no message. Owner: one
helper with the exit code once. (cli-app 2.6)

## CON-049 - What happens when audio is lost differs per command

The main loop loses the dictation via `audio_lost`, then reopens until shutdown;
live-test loses the dictation, drains finals and returns, so "listens like røst"
stops on the first interruption.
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
the three word fields, though `DictationProbeConfig` already flattens
`WakeConfig`. The main config and subcommand wrappers differ in how they
handle unknown top-level fields (BUG-110). Owner: a `ListenConfig { vad, words: WakeConfig }` sub-struct with
`listener::new(&ListenConfig)`, and one serde shape per section. (cli-app 2.8,
2.9, 3.8)

## CON-051 - Vocabulary validity is checked twice

`config::vocabulary` rejects entries empty after trim or with edge commas;
`stt::prompt` trims and filters empties again, dead given the first. Owner: the
deserializer, with a `VocabularyWord` type saying it. The empty-string prompt
convention behind it is in STR-063. (cli-app 2.10)

## CON-052 - PCM scale differs across the wake front end, WAV and test inputs

`roest::wav` uses `PCM_FULL_SCALE = 32767` in both directions. The wake
front end in `wake/front_end.rs` scales by `i16::MAX` independently, while
Silero tests use 32768. A PCM value of -32768 reads back as -1.00003,
slightly outside [-1, 1]. Decide which scales need to agree and document
any deliberate differences. (live D9; cli-io 3.1; bench 1.5)

## CON-053 - Run transcribe validation from the selected harness before measurement

Brokkr validate is pure and preflight runs before the selected harness is
built. Once Brokkr supports invoking that harness for untimed validation,
share the engine restrictions with the Rust CLI while retaining early
refusal for incompatible benchmark parameters. Tracked in brokkr#283.

## CON-054 - Move the kernel report onto the typed report contract

The kernel still emits a hand-written JSON object in `crates/rost-bench/src/kernel.rs`
and duplicates its schema version and field names in Lua. Give the kernel a
typed report, include it in the generated manifest, and distinguish threads
requested from threads used. The speech reports already use this approach.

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
