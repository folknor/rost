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
APP-015 and APP-020 in `notes/hygiene-app.md`, BEN-006 in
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
the `policy.rs` test and `rost-bench` `cli::Window::fixed`.
`recovery::retry` builds a sample range from frames by hand. Because
`AudioContext::positions` takes frames, every caller repeats the conversion.
Owner: `AudioContext::positions_for_samples(samples)`, or the typed
`Samples`/`Frames` pair of STR-011, so the bench cannot count frames differently
from the engine. (bench 2.2; whisper-model 1.1)

## CON-008 - Decide who owns the listener's recording limit

`crates/roest-cli/src/listener.rs` supplies a 300 second limit to
`VadConfig::endpoint`. Consider a listener default if other callers
should share that limit. The driver budgets audio in samples and
updates in bytes independently of the recording limit.

## CON-010 - Whether the last partial frame is judged

`Silero::probabilities` pads the last partial frame with zeros, so the clip path
can turn a ragged ending into an extra quiet frame that gives padding. `live`
and `listen` hand the partial tail to `finish` unscored. Both deliberate, two
answers. (vad lateral)

## CON-013 - Give the CLI sound volume its own validation

In `crates/roest-cli/src/config.rs`, only `volume` still uses the local
`Probability`. Validate `sound_volume` as a volume in 0..=1 and remove
the local probability type. Keep the existing checks for non-finite and
out-of-range values. (cli-app 1.3)

## CON-018 - Move the wake score rechunking test beside the model fixtures

Move `wake_probe_scores_and_times_survive_rechunking` from
`roest-cli/src/commands/probe.rs` to the library's listener tests, where it can
use the wake test fixtures. It feeds `WakeWords::process` directly and checks
classifier score bits, rise flags and positions. The existing embedding
rechunking test does not cover that classifier output.

## CON-020 - The shared wake front end is configured on one classifier

`wakeword::load` reads mel and embedding from `wake.models_dir` and each word's
classifier from its own `models_dir`, so a submit or cancel word with a
different `models_dir` silently gets the wake word's front end. Owner: a
config field of its own for the front end. (wake-listen 2.7)

## CON-028 - Moving segments from a window's clock to the clip's

`transcribe_windows` (`segment.start += frame_time(first)`), `recovery::retry`
(`segment.start += frame_time(cut)` for the right half), `transcribe_in`
(`decoded.report.start = frame_time(first)`), and `segments::cut` clamping
window-relative times to `longest_advance`. Both offset sites mutate the same
`Segment` type, window-relative in `DecodedWindow` and clip-relative in
`Transcript`. Owner: a `WindowSegments` with one `fn at(self, offset: Frames) ->
Vec<Segment>`, or segments kept in frames until `Transcript` is built.
(whisper-model 2.4)

## CON-030 - Use the window's clip boundary when starting the next window

`transcribe_windows` in `crates/roest-whisper/src/engine.rs` still compares
`frames - first > TOO_SHORT` directly. Have the loop ask the same question as
`Window::is_clip_end` at offset zero, before choosing an audio context. Keep
the frame threshold private to `token_model/window.rs` and drop its re-exports.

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

## CON-035 - Use BeamWidth at the CLI configuration boundary and in benchmark validation

`SttConfig::beam_size` in `crates/roest-cli/src/config.rs` is a
`NonZeroU8`. Deserialize the number through `roest_whisper::BeamWidth::try_from`,
use `policy::DEFAULT_BEAM` and drop both the numeric `policy::BEAM` and
the conversion in `stt::options`. Test both bounds through TOML.

`brokkr.d/bench.toml` has static beam bounds checked by
`rost-bench/src/cli.rs`. Once brokkr#283 allows validation with the
selected harness, use its beam parser for that check. Keep early
validation for dry runs.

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

## CON-049 - Document which listener state survives an audio gap

State the boundary in `Listener::audio_lost_with`: a gap resets wake words and
clears partial audio. VAD state is reset when the next model-backed dictation
starts. Both microphone commands already share one receive and reopen loop.

## CON-051 - Store the trimmed vocabulary at deserialization

`config::vocabulary` validates trimmed entries but returns the original
strings. Store the trimmed words in `SttConfig::vocabulary` so
`stt::prompt` can join them directly. Preserve the indexed errors for
blank and comma-edged entries and the empty list's empty prompt.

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
the path, as roest-whisper's loader does in `Error::Io`. (bench 1.6;
vad 1.4)
