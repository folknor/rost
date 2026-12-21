# Structural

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
wake-listen, live, cli-io, cli-app, bench). Shape and placement: the axes that
should be types, and the moves, splits and rewrites, each with the payoff it
buys. Decisions answered in more than one place are in
`notes/consolidations.md`, defects in `notes/bugs.md`, and accounts added to
existing hygiene entries are listed at the top of `notes/consolidations.md`.
Each entry names the scope reports it came from, in parentheses. Unverified:
hunters read the code and did not run it.

## Whisper kernels

### STR-008 - Keep the tiled word log-sum inside the kernels

In `crates/roest-whisper/src/token_model/scoring/tiles.rs`, `finish` and
`word_sum` coordinate `VectorIsa::relative`, eight accumulation lanes and
`with_floats` scratch for the suffix. Give the scoring code a kernel operation
for that reduction. Preserve token order across tiles, the raw rows of mixed
requests and the suffix scores still needed for ranking. Compare against
whole-row log probabilities bit for bit. (whisper-kernels 3.3)

## Whisper model

### STR-011 - Samples, frames, positions and time are bare integers across every crate

The same `usize` carries samples, clip frames, window frames, positions and
timestamp steps, converted by hand at each border.

- roest-whisper: `Window { start, encoded, remaining }` mixes clip-relative
  frames (`start`) and window-relative frames; `encoded` is always
  `FRAMES_PER_POSITION * positions` and tests build `Window { encoded: 2600, ..
  }` directly, so an odd `encoded` is constructible and silently truncated by
  `positions()`. `Progress::time` and `finished` are window frames, `Rules::time`
  turns a timestamp into frames, `Rules::latest_step` is in steps,
  `merge_endings` and `mask_suffix` convert back. `AudioContext::positions(frames)`
  takes `usize` and returns `Positions` (its test is named
  `audio_context_counts_positions_not_frames`). `Engine::transcribe_mel` takes a
  sample range, `Mel::section(first, frames)` frames, and `encode(..,
  first_frame, positions, ..)` one of each, adjacent and swappable.
  `Error::Scores { window_start }` and `Work::*_frames` are frames,
  `WindowReport::start` is `Duration`.
- roest::vad and live: frames in `Cut::at`, `Spoken::frames`,
  `Boundary::frames()`, `last_word_start()` and the piece constants; samples in
  `Sealed::range`, `speech_ranges`, `live::Event::*::range`, `Snapshot::*_range`,
  `received` and `Boundary::open()`; `u64`
  samples in `Listener::position` and the observer's `at`; `u32` ms in
  `EndpointOptions` and `ClipOptions`; `f32` seconds in `roest_cli::seconds`.
  `Boundary::frame_of` and `sample_of` convert between absolute samples and
  frames in the open piece, still both `usize`. `cut_point` takes `earliest` in frames while
  `speech_ranges` takes ms: one public module, two unit conventions.
- roest::wake and listen: `Listener.position: u64`, `WakeWords.fed: u64`,
  `Observation::Fed { samples: usize }`, and `process_timed -> Vec<(usize,
  Embedding)>` where the `usize` counts samples backwards from the end of the
  chunk, turned into `at - after as u64` by `hear`.
- bench: in `live.rs`, `at`, `shown_to`, `length` and `done` are clock seconds and
  `busy` machine seconds, all `f64`, converted by `* slowdown` by hand, with
  `Replay.slowdown` copied into every replay only to be multiplied back; sample
  offsets become seconds via `RATE` at four sites; there are two `micros`.

Proposal: `Samples`, `Frames` and `Positions` (a timestamp token decodes to
`Positions`) with the conversions as the only methods, a `SamplePos(u64)` point
against a sample count, `Frame` relative to the open piece owned by `Boundary`
with `boundary.sample_of(Frame)` and `frame_of(Sample)` the only conversions,
`Range<Samples>` from `speech_ranges` and `Sealed`, seconds only at the edge
(`SampleRange::seconds()`), `Window` storing `positions` and `remaining` with
`encoded` derived, distinct window-relative and clip-relative clocks (CON-028),
and in the bench `ClockTime` against `MachineTime` or `Duration`s with a `Clock {
slowdown }`. The vad hunter calls it the biggest single gain in its scope; it
touches every `live` test, which index by hand too. The rounding rules are
CON-002. (whisper-model 1.1; vad 1.1; live T3; wake-listen 1.5; bench 3)

### STR-012 - Tokens are bare `u32`, and drafts cross the public API as ids

`draft: &[u32]` and `Transcript::preview_tokens: Vec<u32>` cross the public
API as bare ids, so a
caller can pass ids from another model, a timestamp or the end token, and
`decode_one` stops at the first non-text id. `Step::tokens`, `Text::tokens`
and `DecodedWindow::tokens` also hold bare ids. Consider a `Draft`
minted only by `Engine::preview_mel`, provably text tokens of this engine's
vocabulary. (whisper-model 1.2)

### STR-015 - Bare tuples at internal seams carry counts that end up in `Work`

`Spectrogram::section -> Result<(Mel, usize, &[f32], bool)>` (reused frames and
"cache bypassed", patched into the report by `Engine::section`); `decode_one ->
Result<(DecodedWindow, usize)>` and `decode_batch -> Vec<(DecodedWindow, usize)>`
(fallback attempts started); `recovery::retry`'s closure returning
`(DecodedWindow, DecodedWindow, usize)`; `Pass::pair -> [(DecodedWindow, usize);
2]`. Put the counts in `DecodedWindow` or a per-window `Work`. (whisper-model
1.6)

### STR-016 - Prepared options are bound to their engine by a pointer check

`PreparedOptions { identity: Arc<()> }` and `Engine::checked_options` compare
`Arc::ptr_eq`, failing with `OptionError::WrongEngine`. A lifetime-branded
`PreparedOptions<'engine>` makes cross-engine use a compile error; the callers
(`roest::live::Cleaner`, `job.rs`) already hold engine and options together, and
the `Arc` can stay as an owned variant if a `'static` form is needed.
(whisper-model 1.7)

### STR-022 - Assemble the transcription report once

`TranscriptionReport` is built in `transcribe_in`, then
`transcribe_mel_in_workspace` overwrites `work.computed_frames`, then
`Engine::section` overwrites `mel_cache_bypassed` and `reused_frames` and does
`computed_frames -= reused` (correct because `reused <= stable <= stored`, but
only by another module's arithmetic). `preview_tokens` is a `Transcript` field
empty for everything but previews. Proposal: the mel stage returns `MelWork {
computed, reused, bypassed }`, the window loop returns `Work`, the report is
assembled once, and previews return their own type carrying the draft
(STR-012). (whisper-model 3.4, 4)

### STR-024 - `engine.rs` mixes the window loop, recovery wiring, batching and the workspace pool

`Engine` (public API, workspace pool), `Pass` (encode and build the decoder, the
pair batch), `transcribe_windows` (the clip loop) and the recovery wiring share one
file with about 470 lines of tests. `transcribe_windows` is a pure function with
its own tests and the natural window-loop module; `Pass` belongs beside
`decode_batch`; `recovery` receives its inputs through a closure built in the
engine. `Compute::new` runs in
`Engine::load` before the model is read, so a bad model path spawns and tears
down a thread pool first. (whisper-model 3.6, 4)

### STR-025 - Every roest-whisper module is public

`lib.rs` makes all modules `pub` "so that benchmarks and comparisons can run one
stage at a time", publishing `Window`'s fields, `EncoderState::positions`,
`Decoder::new`, `BeamCache`, `Dims`, `Model`'s weights, `SpecialTokens`'s fields
and `Mel::copy_window`. The crate is being prepared for crates.io and shared
with a second program, and STR-011 and STR-012 both affect these types.
Put the stage-by-stage API behind a `stages` (or `unstable`) feature used by
rost-bench, and keep the default surface to what `lib.rs` re-exports. `Pool` and
`Tile` are `pub` too and could be `pub(crate)` unless the bench needs them.
(whisper-model 3.7; whisper-kernels 3.6)

### STR-026 - roest-whisper's tests follow file length

`decoding/tests.rs` and `engine/recovery/tests.rs` are separate files
while `engine.rs`, `decoder.rs` and `mel.rs` keep large inline modules.
`encoder/reference.rs` is a test-only reference model used by decoder tests too
(`crate::encoder::reference::Tiny`); a crate-level `#[cfg(test)] mod reference`
(the tiny model of both halves) follows the real dependency. (whisper-model 3.8,
3.9)

### STR-027 - Smaller roest-whisper notes

- `Random::for_attempt(i, context)` seeds by `INCREMENT * i * context`, so
  fallback draws depend on `context_limit`; a different text context gives
  different samples for the same ladder index. Probably intended, not documented
  on the option (WSP-010 has the attempt-0 seed).
- `BeamWidth` documents the use of the likeliest continuations. Beam results differ from
  whisper.cpp's beam mode, and rost-bench comparisons should say so.

(whisper-model 4)

### STR-068 - Loader tests detect quantization by formatting entire matrices

`crates/roest-whisper/src/loader/tests.rs` checks whether the debug output of
a `Matrix` contains `Q5_0`. The helper `is_quantized` depends on variant names
and formats all the weights, including the full token embedding in the three
ignored Norwegian model tests. A test-only query on `Matrix` could match the
weight format directly in both row and panel layouts.

## VAD, wake and listen

### STR-034 - Smaller VAD notes

- `speech_ranges` refuses `max_ms` below 3 frames with `RangeTooShort`, but the
  check is `longest / 3 == 0`, so 96 ms passes and parts come out one frame
  long: correct, wasteful for any recognizer, and the error could demand more.
- `Network::run` allocates three `Vec`s per frame (`magnitudes`, each
  convolution, `gates`); with const shapes they could be fixed arrays or scratch
  in `State`, for zero allocation in the audio path.

(vad lateral)

## Live

### STR-045 - WAV reading takes any header and fails in prose

`wav::parse` ignores `block_align` and `byte_rate`, fine for its 16 kHz mono
contract, but a wrong header is accepted silently. Errors (`"not a WAV file"`,
`"not 16 kHz mono 16-bit PCM"`) go through `crate::error` strings, so a probe
caller cannot tell "wrong format, resample it" from "truncated"; a `WavError`
costs little. `MAX_MONO_SAMPLES` also caps `pcm16_header`'s multi-channel total,
so the name is wrong for `playback/clip.rs`'s stereo use. The rate is CON-001, the
writer CON-052. (live T11, T12, lateral)

## The program's OS edges

### STR-056 - The oversized wake sound test matches error text

`playback::clip::tests::oversized_wake_sound_is_refused` checks the rejection
through a string. Assert the size-limit failure without depending on its wording.


## The bench

### STR-062 - The bench should drive the product's types, not rebuild them

The bench still assembles text separately from the product (CON-034). The live replay and `score --live` now run the product's `Dictation`.
Rule worth adopting: the bench may choose inputs, clocks and outputs, but every
transformation of audio to text goes through a library entry point røst itself
calls. Its tests mirror the
accident: `report.rs` string-parses Lua and `cli.rs` parses `bench.toml`,
pairwise tests between copies (CON-035, CON-054) that miss the Lua `FIELDS`
lists and the kernel names. Once the binary is the source of the schema and
limits, they become "the binary's manifest is well formed" and the copies go.
(bench 4.3, 4.5)

### STR-063 - The bench's primitives

- `digest()` returns `String`, and fasit's `digest: String` is compared by
  string equality, so uppercase hex or a stray space gives a confusing mismatch:
  `Digest(u64)` with hex `Display` and a strict `Deserialize`.
- A prompt is a `String` where empty means none, a convention shared by
  `TranscribeOptions`, the CLI's vocabulary join, the `whisper_cpp` guard and
  Lua's `"none"` key: `Option<Prompt>`, non-blank by construction, lets
  `whisper_cpp` refuse `Some`.
- `Reference = Vec<Vec<Vec<String>>>` with its meaning in a comment:
  `Reference(Vec<Group>)`, `Group(Vec<Form>)`, `Form(Vec<Word>)`;
  `Counts::rank() -> (usize, usize)` is a lexicographic cost, an `Ord` `Cost`.
- `fasit.json`'s language is a `String` parsed later, and `SttConfig::language`
  in the CLI likewise is parsed only in `stt::options`, so a bad language is found
  after config parse: deserialize straight into `Language`.
- The clip file name is a `PathBuf` checked at load to have one `Normal`
  component: a `FileName` that deserializes only a bare name.
- `transcribe::ContextMode::{Fit, Full, FitThenFull}` is a `Window` plus a bool
  that `.window()` loses.
- Thread counts are `NonZeroU16` in transcribe, encode and kernel and
  `NonZeroUsize` in live: pick one.
- `median` returns the upper median for even counts, undocumented in a field
  called `*_median_us`; `transcribe.rs --show-text` returns before the JSON yet
  still runs every pass.

(bench 3, 1.6; cli-app 1.5)
