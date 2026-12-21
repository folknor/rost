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

## Whisper model

### STR-016 - Prepared options are bound to their engine by a pointer check

`PreparedOptions { identity: Arc<()> }` and `Engine::checked_options` compare
`Arc::ptr_eq`, failing with `OptionError::WrongEngine`. A lifetime-branded
`PreparedOptions<'engine>` makes cross-engine use a compile error; the callers
(`roest::live::Cleaner`, `job.rs`) already hold engine and options together, and
the `Arc` can stay as an owned variant if a `'static` form is needed.
(whisper-model 1.7)

### STR-025 - Every roest-whisper module is public

`lib.rs` makes all modules `pub` "so that benchmarks and comparisons can run one
stage at a time", publishing `Window`'s fields, `EncoderState::length`,
`Decoder::new`, `BeamCache`, `Dims`, `Model`'s weights, `SpecialTokens`'s fields
and `MelSection::copy_to`. The crate is being prepared for crates.io and shared
with a second program.
Put the stage-by-stage API behind a `stages` (or `unstable`) feature used by
rost-bench, and keep the default surface to what `lib.rs` re-exports. `Pool` and
`Tile` are `pub` too and could be `pub(crate)` unless the bench needs them.
(whisper-model 3.7; whisper-kernels 3.6)

### STR-026 - roest-whisper's tests follow file length

`decoder.rs` keeps a large inline test module, where the engine, `decoding.rs`
and `mel.rs` have a file for theirs.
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

### STR-045 - WAV reading ignores two header fields, and a limit is named for mono

`wav::parse` ignores `block_align` and `byte_rate`, fine for its 16 kHz mono
contract, but a header where they are wrong is accepted silently.
`MAX_MONO_SAMPLES` also caps `pcm16_header`'s multi-channel total, so the name is
wrong for `playback/clip.rs`'s stereo use. (live T11, T12, lateral)

## The bench

### STR-062 - The bench should drive the product's types, not rebuild them

The bench still assembles text separately from the product (CON-034). The live replay and `score --live` now run the product's `Dictation`.
Rule worth adopting: the bench may choose inputs, clocks and outputs, but every
transformation of audio to text goes through a library entry point røst itself
calls. The report manifest is generated from the binary, but the limits, choices
and kernel names in `bench.toml` are copies that tests in `cli.rs` and
`kernel.rs` compare with the binary's (CON-035). Once brokkr can ask the binary
for them, those copies go. (bench 4.3, 4.5)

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
- `fasit.json`'s language is a `String` parsed later: deserialize straight into
  `Language`, as the CLI's config does.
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
