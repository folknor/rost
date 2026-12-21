# Hunt: live (`crates/roest/src/live/`, `crates/roest/src/wav/`)

Read: every file under `live/` and `wav/`, `segmentation.rs`, `vad/threshold.rs`, and the
consumers `roest-cli/src/{live_test,stt,pipeline}.rs` and `rost-bench/src/live.rs`. No
markdown, no history apart from the two named commits' shape.

## Headline

There are two dictation-to-typed-text pipelines, and the one that types is not the one that is
measured. `roest-cli/src/pipeline.rs` takes the listener's `AudioPiece`s, transcribes each with
`Cleaner::transcribe(engine.transcribe(audio))`, and joins `Vec<Option<String>>` with its own
`GAP_MARK`. `roest::live` (`LiveListener`, `Live`, `transcribe_clean`) does the same job with
`TextState`, `Outcome`, `Snapshot::gaps`, `committed_with`, a retry budget, and
`transcribe_mel` over its incrementally built `Spectrogram`. The `live` module docs say "That is
the rule røst types by", and `rost-bench score` says it scores "as røst types it", but røst does
not run this code. They agree today only because people kept them in step, and a pairwise test
(`live/listener/tests.rs`, `final_ranges` vs `live_ranges`) checks only the piece ranges. It
does not check text, gaps, failure policy or the mel path.

The right move is a big one. Make the main program a `LiveListener` consumer that runs finals
only, with no previews scheduled. Then `pipeline.rs` loses `Pending`, `join`, `GAP_MARK` and
its `last`-job protocol, the listener loses the `RETAIN = false` / `FinalOnly` hook mode, and
the pairwise test goes away because there is only one copy left. What `score` and `live-test`
measure then really is what gets typed.

They already disagree (see D1).

## 1. Axes that should be types

T1. **Job kind is a `bool`, and every return path branches on it.** `Job { preview: bool }`.
These all branch on `is_preview()`: `TextState::apply`, `apply_preview`, `apply_final`,
`fail_final`, `Job::run`, `Job::run_final` (a `debug_assert`), `Cleaner::final_text` (which
returns `Error::Cancelled` for a preview, a type error reported as a runtime outcome),
`live_test::worker`, `live_test::collect` (`Err(_) if job.is_preview() => retry`) and the bench's
`report_decode`. The API then has to define what each wrong pairing means: "a preview given to
apply_final is released", "a final given to apply_preview is apply_final". The fix is for
`Live::job()` to return `enum Job { Final(FinalJob), Preview(PreviewJob) }`.
`Cleaner::final_text(&FinalJob, ..)` cannot then be handed a preview.
`PreviewJob::run(engine, &PreparedPreview)` and `FinalJob::run(engine, &PreparedOptions)`
replace the `(final_decode, preview)` pair of tuples, which today makes every final caller
build a preview engine too. Results go back through typed handles (T2).

T2. **There are six ways to return a job, and the caller has to pick the right one.**
`apply`, `apply_preview`, `apply_final`, `fail_final`, `retry` and `abandon`, and
`LiveListener` lacks `abandon`, so the two façades already differ. Each consumer works out the
policy for itself. live_test treats any final error, including `Cancelled`, as `fail_final`.
The bench treats `Cancelled if job.cancelled()` as `abandon` and any other error as fatal.
Whether an error is transient or permanent is a domain question, and `Live` should own it.
Use one `complete(job, Completion)` with
`enum Completion { Preview { transcript, shown: String }, Final(String), Interrupted, Failed }`,
or have it take `Result<_, roest_whisper::Error>` and map `Cancelled` itself.

T3. **Sample offsets, frame indices and absolute vs piece-relative positions are all `usize`.**
`Range<usize>` means "samples from recording start" in `Job::range`, `Event::*`,
`ListenerEvent::Piece`, `Snapshot::{committed_range, tentative_range, received}` and
`Pending.1`. Bare `usize` also means "frame index relative to `boundary.open()`" (`Cut::at`,
`last_word_start`, `prepare`'s `at`). Conversions happen by hand: `(start - open) /
FRAME_SAMPLES` in `preview.rs` (four times), `open + at * FRAME_SAMPLES` in `text.rs` and
`preview.rs`, and `/ RATE` in the bench. Mixing up a relative frame index with an absolute
sample offset compiles. The fix is `struct Sample(usize)`, `struct SampleRange`, and a
`Frame(usize)` relative to the open piece, owned by `Boundary`, with
`boundary.sample_of(Frame)` and `boundary.frame_of(Sample)` as the only conversions. Seconds
belong at the edge (`SampleRange::seconds()`).

T4. **Durations are written in three units.** `preview.rs` uses `PREFER`, `ROLL` and `LIMIT`
in samples, then `ROLL / FRAME_SAMPLES`, `LIMIT / FRAME_SAMPLES`, plus bare `8 *
FRAME_SAMPLES`, `4 * FRAME_SAMPLES`, `first - 10` (frames) and `through >= 3` (frames).
`text.rs` uses `PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES`. `segmentation.rs` uses
`PIECE_FRAMES`, `MIN_PIECE_FRAMES` and `MAX_WORD_FRAMES` from seconds, and `MIN_WORD_GAP = 10`
in frames. A `Frames::from_secs` const fn, or a `Duration`-like type that converts once, would
leave each constant in one unit. `LIMIT / FRAME_SAMPLES` truncates 312.5 to 312, which is
harmless but shows the cost of picking units at each use.

T5. **`reason: &'static str`** in `ListenerEvent::{Finished, Abandoned}` and
`listen::Event`, and `audio_lost(reason: &'static str)`. A caller cannot tell submit from
silence, limit, cancel or audio loss apart except by comparing prose. This needs an
`enum EndReason` / `AbandonReason` (with `Display`), owned by `listen`.

T6. **`dictation_id: u64`** is bare, and `ListenerEvent::Abandoned` carries no id at all.
live_test keeps `ended: VecDeque<(u64, Instant)>` keyed by id and cannot match an abandon.
`pipeline.rs` keeps its own `dictation_id` copy. This needs a `DictationId` newtype on every
event.

T7. **Job identity is `Arc<AtomicBool>` pointer equality.** `Pending(Arc<AtomicBool>,
Range)` is both the identity and the cancel flag, and its `Drop` sets "cancelled". So
`job.cancelled()` turns true when a job completes normally, not only when it is revoked.
"No longer wanted" and "done" are the same bit. `Sessions::with` routes a returned job by
scanning every finished session plus the active one. A job should carry
`(DictationId, generation)` and a separate cancel token. Routing then becomes a lookup, and
"is this late answer still wanted" becomes a comparison.

T8. **`Piece` request state is a bool soup.** `pending: Option<Pending>`, `speculative:
bool`, `hold: bool`, `retries: u8` and `outcome: Outcome`. `speculative` means something only
with `pending: Some`, and `hold` only on the candidate (it is cleared in `seal`). This should
be a single `enum Request { Idle { retries }, Running { pending, speculative }, HeldUntilCut }`
next to `Outcome`. Illegal combinations, such as a cut piece with `hold` set or `speculative`
with no request, become unrepresentable.

T9. **`Sealed { quiet, forced }`** has two bools. `finish` always gives `forced: false`, and a
quiet piece's `forced` means nothing. Use `enum Sealed { Quiet(range), Audible { range, cut:
CutKind::{Pause, Forced, End} } }`.

T10. **`Snapshot.gaps: Vec<usize>`** holds byte offsets into `committed`.
`committed_with` then has to defend against offsets "out of order, past the end or inside a
character", which this type allows and the producer never makes. Use
`Vec<PieceText> = enum { Text(String), Failed }`, rendered by one function (see D1).

T11. **wav sample rate.** `wav::SAMPLE_RATE: u32`, `vad::SAMPLE_RATE: usize`,
`roest_whisper::SAMPLE_RATE: usize` and `roest_cli::SAMPLE_RATE` are four constants held
together by const asserts in `live/mod.rs`, `roest-cli/src/lib.rs` and `rost-bench/src/live.rs`.
`wav_header(num_samples, sample_rate)` accepts any rate, but `read` accepts only 16 kHz. Audio
should be `struct Mono16k(Vec<f32>)`, or the asserts should collapse into one owned constant
(`roest_whisper::SAMPLE_RATE`, re-exported). `MAX_MONO_SAMPLES` also caps
`pcm16_header`'s multi-channel total, so the name is wrong for `playback.rs`'s stereo use.

T12. **wav errors are prose.** `"not a WAV file"`, `"not 16 kHz mono 16-bit PCM"` and the rest
go through `crate::error` strings. A probe caller cannot tell "wrong format, resample it" from
"truncated". This is low priority, but an `enum WavError` costs little.

## 2. Decisions made in more than one place

D1. **How piece texts and failures become the typed text.** Two owners:
`pipeline::join` (`roest-cli`) and `Snapshot::committed_with` plus `TextState::snapshot`
(`roest::live`). `GAP_MARK = "[...]"` is defined twice, in `pipeline.rs` and `live_test.rs`.
**They already disagree.** `pipeline::join` returns `""` (nothing typed) when no piece has
non-empty text, even when pieces failed. `committed_with` on `{committed: "", gaps: [0]}`
returns `"[...]"`. So for a one-piece dictation whose final fails, live-test prints `[...]`
and røst types nothing. Owner: one `render(&[PieceText], mark) -> String` in `roest::live`,
used by the program, or, better, the headline move, which removes the program's copy entirely.

D2. **What to do when a final fails.** `pipeline.rs` makes one attempt, and any error is a gap.
`TextState` allows `RETRIES = 2` interrupted retries and then a gap, and a speculative failure
waits for the cut. live_test maps every final error to `fail_final`, so it never uses the
retry budget. The bench aborts. Owner: `Live`, given the raw error (T2).

D3. **Which audio path the final decode takes.** The main program uses `engine.transcribe(&[f32])`.
`Live` uses `engine.transcribe_mel(&Spectrogram)`, built with `append` and shared with previews,
and `Cleaner::final_text` uses `run_final`. If the incremental mel ever differs from the
one-shot mel (reflected edge, frame grid at a piece start), `score` measures something other
than what is typed, and nothing would notice. One path removes the question. The headline move
does this.

D4. **When a full piece is cut.** Standalone `Live::judged` cuts "when the next frame arrives,
before it is added". The listener cuts "on the frame that filled it once nothing ends the
dictation", and `Driver::continued` follows it. `Recording` already exists as "Boundary plus
optional endpointer, the cut done by the caller", but `Live` holds a bare `Boundary` and
reimplements the timing. Both answers are stated as rules, and `push` documents "ending at
exactly PIECE_FRAMES still gives one piece". Owner: `Recording`, with one `push` that reports
`Continued(Option<Sealed>) | Ended`. `Live` becomes `Recording::new(threshold, None)` plus
`TextState`.

D5. **Whether a cut piece is reported.** `listen` emits `Event::Piece` only for a non-quiet
cut (`take_piece` returns `None` for a quiet one). `Driver::continued` independently checks
`!cut.quiet` before stashing `self.cut`, and `Driver::event(Piece)` then calls
`.expect("a piece was cut")`. Two places decide the same thing, and a panic keeps them
honest. The same goes for `ended` (`expect("a dictation ended")`). The hook protocol of a
`continued`/`finished` callback followed by a separate `event` callback is a split
transaction. `RecordingHook` should hand the `Sealed` and the event together, or the event
should carry the range.

D6. **The piece length limit.** `segmentation::PIECE_FRAMES` hard-codes 28 s.
`policy::LONGEST_CLIP` derives the same 28 s from `WINDOW_POSITIONS - CONTEXT_MARGIN`. A const
assert in `live/mod.rs` keeps them equal, and the comment in `segmentation.rs` points at
policy. Raise `CONTEXT_MARGIN` to 150 and the build breaks instead of following. Owner: derive
`PIECE_FRAMES = LONGEST_CLIP / FRAME_SAMPLES` (with an assert that it divides exactly). Then
`policy` (or the whisper-window facts) has to live below `segmentation`, which means moving
`policy` out of `live` (S2).

D7. **Whether a span has something worth transcribing.** `Boundary::cut` uses quiet when
`quiet_before == cut.at`. `Boundary::finish` uses all frames `is_known_quiet`.
`TextState::prepare` uses "any frame before `at` is not quiet". `Preview::job` uses "some
frame `is_speech`", which is stricter, and `Preview::missing` uses `is_speech`. The first
three agree. The preview's stricter predicate is deliberate ("never open a preview on silence
alone"), but it is written out inline twice rather than as a named `Boundary` query.
Owner: `Boundary::{has_audible(frames), has_speech(frames)}` taking a `Frame` range (T3).

D8. **Whether a recording's text is finished.** `Snapshot::done` (ended and nothing
pending), `Live::text` and `Sessions::pop_finished` all build a full `Snapshot`, cloning every
string, to read one bool. live_test's `drain` uses `finished().next().is_none()`. This should
be `TextState::is_done(&Boundary)` used by all of them. It is also a small cost:
`pop_finished` runs on every audio chunk in live_test.

D9. **PCM-16 full scale.** `wav::parse` divides by `PCM_FULL_SCALE = 32767`, and the dump
writer in `roest-cli/src/audio.rs` multiplies by it. The comment says "Keep this conversion
paired with the dump writer". The wake embedding (`listen/embedding.rs`) scales by
`i16::MAX` independently, and roest-whisper, the bench kernels and silero tests use 32768.
The reader and the writer should both live in `roest::wav`: move the `f32 -> i16` encode in
`audio.rs` into `wav::encode`, so the pairing is one module's invariant. Note that `-32768 /
32767` reads back as -1.00003, slightly outside [-1, 1].

D10. **The preview context margin.** `job::preview_options` forces
`policy::fit(policy::CONTEXT_MARGIN)` whatever the final options are. `policy::options`
sets the same margin for finals. If a caller passes a different final margin, the piece limit
still uses the default (as stated). That ties back to D6: the piece limit, the preview margin
and the default final margin are one number with three readers.

## 3. Structure

S1. **`roest::live` is two things.** One is the streaming-text engine (`Live`, `TextState`,
`Preview`, `Job`, `LiveListener`). The other is røst's transcription policy (`filter`,
`policy`, `transcribe`, `transcribe_clean`), which the main program imports from
`roest::live::filter` and `roest::live::policy` without using anything live. Commit 4ae6620
moved the filters into `live` because `live` had become the shared place. The real seam is
"how røst turns audio into text" (policy, filter, Cleaner, the final-decode path, piece
rendering) versus "how that text is shown while it grows". I suggest
`roest::transcribe` (policy, filter, Cleaner, render, whole-recording `transcribe`) and
`roest::live` (incremental scheduling and display), with `live` depending on `transcribe`.

S2. **`policy` sits above `segmentation` but defines its limit.** `segmentation.rs`
(shared by `listen` and `live`) refers to `live::policy::LONGEST_CLIP` in prose, because
depending on it in code would point the wrong way. Moving `policy`'s window arithmetic
(`CONTEXT_MARGIN`, `LONGEST_CLIP`, `fit`) into `roest-whisper` as `AudioContext` facts, or into
the new `transcribe` module below `segmentation`, fixes the edge and allows D6.

S3. **`segmentation.rs` belongs to no feature, but it is the heart of `live`.** `Boundary`
carries `pub(crate)` accessors (`audio`, `open`, `probabilities`, `threshold`, `is_quiet`,
`is_speech`, `proposed_cut`, `last_word_start`) that exist only so `live/text.rs` and
`live/preview.rs` can read its internals and recompute frame math (T3, D7). State is split
from the behaviour that acts on it. Either move the queries `Preview` and `TextState` need onto
`Boundary` (`has_speech(Frame..Frame)`, `pause_before(Sample)`, `candidate_end()`), or make
`segmentation` a module with `Boundary`, `Recording` and those queries. Then `live` stops
indexing `probabilities()` by hand.

S4. **The two façades mirror each other method for method.** `Live` and `LiveListener` both
forward `apply`, `apply_preview`, `apply_final`, `fail_final` and `retry` to `TextState`, with
duplicated doc comments ("See [`Live::apply`]"). They have already drifted: `abandon` is
missing from `LiveListener`. With T2's single `complete`, each façade has one forwarding method.
Better still, make `TextState` a public `Text` that both expose and that owns all job
returns. `Live` is then `Recording + Text + detector`, and `LiveListener` is
`Listener + Sessions<Text>`.

S5. **`Finished` is both a struct and an enum variant** (`live::Finished` and
`ListenerEvent::Finished`), and `Finished.live: Live` is a `Live` that can never take audio
(`Live::ended` with `detector: None`). The type should say so: a `FinishedText` with no
`push` or `end`.

S6. **`Live::with_observer(fn(Event))` versus `listen`'s observer.** Live takes a bare `fn`
pointer, which cannot capture, so the bench cannot count `JobCancelled` (it counts
cancellations itself in `complete`). `listen` uses `Observation` callbacks. Pick one observer
shape across the crate, a `&mut dyn FnMut` or a sink trait. `Event::JobCancelled` is also only
emitted on preview cancels and candidate discards, not when `Live` is dropped or when an
abandoned `LiveListener` session drops its pendings, so observers get an incomplete picture.

S7. **Test layout.** `live/tests.rs` (518 lines) tests standalone `Live` and
`live/listener/tests.rs` (677) tests `LiveListener`. Both exercise `TextState` policy (retry,
fail, gaps) through different façades. For example, `abandon_gives_a_final_back...` and
`a_final_retried_too_often_fails` in the listener tests use `Live::new` directly. The
listener tests also include the pairwise range test that exists only because of the two
pipelines. After S4, `TextState` policy tests should sit next to `text.rs`, with façade tests
limited to wiring.

S8. **`job.rs` mixes three jobs.** It holds the job handle, the `Inputs`/`Input` mel cache and
the preview search policy (`preview_options`). The mel cache is a scheduling optimisation
shared by pieces and previews, and `preview_options` is transcription policy (S1). Split them.

## Bugs, smells, surprises

- D1 is a live user-visible disagreement: `[...]` shown versus nothing typed.
- `Pending::drop` sets the job's cancel flag on normal completion (T7). Today it does no harm,
  but a worker that checks `job.cancelled()` after finishing, to decide whether to log or
  count, will misreport. The bench's `Err(Cancelled) if job.cancelled()` is only correct
  because the order happens to suit it.
- live_test calls `fail_final` on a final that ended `Cancelled` because Live revoked it. That
  is harmless only because the revoked pending no longer matches. If revocation and failure
  ever share a state, it would wrongly leave a gap.
- `Preview::job`: `from += first - 10` relies on `first >= ROLL / FRAME_SAMPLES`, which is
  true. But `start = open + from * FRAME_SAMPLES` can move `start` past `self.range.start`, and
  then `start == open` picks `inputs.piece` versus `inputs.tail` by coincidence. The choice of
  mel cache follows the arithmetic, not intent.
- `Cleaner::final_text` returns `Error::Cancelled` for a preview: a type misuse reported as a
  cancellation (T1).
- `stt.rs` warm-up runs `join_and_filter` only to log, while the `Cleaner` path is what
  dictations use. That is a small third copy of "how a report becomes text".
- `pipeline.rs`'s `QUEUE_LEN` assert divides by `MIN_PIECE_FRAMES`, a fourth reader of the
  piece-length facts (D6).
- `wav::parse` ignores `block_align` and `byte_rate`. That is fine for its 16 kHz mono
  contract, but a file with a wrong header is accepted silently.
- `rost-bench live` compares live text with an unfiltered `engine.transcribe` of the whole
  file, while the program types filtered piece texts. "equals the whole transcription" is
  measured on raw text in a different shape from what is typed.
