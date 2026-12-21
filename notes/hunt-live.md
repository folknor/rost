# Hygiene hunt: live (`crates/rost-live`)

Scope: `crates/rost-live` (lib, boundary, job, preview, tests), with its
neighbours `src/dictation.rs` (which compiles `boundary.rs` in by path),
`crates/rost-bench/src/live.rs` and the `rost_live::transcribe` call in
`crates/rost-bench/src/score.rs`.

The crate is small and has no I/O, no environment, no clock, no logging and no
filesystem access, so sections 6, 9 and most of 11 come up nearly empty. Most
findings are about where tunables live and who owns them.

## 1. One value, one owner

### 1.1 `boundary.rs` has two owners through a `#[path]` include
`src/dictation.rs` does `#[path = "../crates/rost-live/src/boundary.rs"] mod boundary;`.
So the same file is compiled as a private module of two different crates. It is
built against two different dependency graphs and two different sets of
`dead_code` and visibility rules, and it has two sets of callers that rely on its
`pub` fields (`probabilities`, `threshold`). An edit that compiles in `rost-live`
can break the binary, or the other way round, and nothing in `rost-live` says
that a second crate exists. Its module doc ("Policy shared by the dictation
listener and live text") and the `PIECE_FRAMES` doc ("the silence that `stt`
gives it") point at `src/stt.rs`, a module in a crate that `rost-live` does not
depend on.
- Why it is done this way: the comment in `dictation.rs` says the listener
  already owns the detector and only wants the piece rules. That is a reason not
  to use `Live`. It is not a reason not to depend on the crate.
- Fix: `rost-live` exports `Boundary` (or a `pieces` module) as public API, and
  `rost` depends on `rost-live`. Better still, the piece rules (`PIECE_FRAMES`,
  `MIN_PIECE_FRAMES`, word gap, cut policy) move into `rost-vad` next to
  `cut_point`, because they are a policy about detector frames, and both
  consumers already depend on `rost-vad`.
- Enforcement: a text rule in the gremlin or brokkr check that forbids
  `#[path = "../crates/` in `src/`. That is mechanical and cheap.

### 1.2 The 28 s piece length is spelled in at least four places
- `boundary.rs`: `PIECE_FRAMES = (28 * SAMPLE_RATE) / FRAME_SAMPLES`.
- `src/stt.rs`: `LONGEST_CLIP`, asserted `== 28 * SAMPLE_RATE` in a test.
- `src/dictation.rs`: `const _: () = assert!(PIECE_FRAMES * FRAME_SAMPLES == LONGEST_CLIP)`,
  plus a test `assert_eq!(PIECE_FRAMES, 875)`.
- Prose: the `lib.rs` crate doc ("reaches 28 s", "up to 28 s", "exactly 28 s" in
  `push`), and the doc of `PIECE_FRAMES`.
The const assert keeps the binary's copy in step, which is the right answer for
a value that has to be duplicated. But there is no such link to the engine. The
real constraint is Whisper's 30 s window minus the margin that
`rost-whisper`/`stt` adds ("Keep two seconds of Whisper margin" in a recent
commit). `rost-whisper` should own "the longest clip that keeps its margin", and
`PIECE_FRAMES` should be derived from it, not restated. The prose "28 s" would
then go stale silently. The doc should describe the rule (the longest clip
Whisper takes with its margin), not the number.
- Enforcement: a const derived from `rost_whisper::LONGEST_CLIP` (or a similar
  name), with a const assert that it is a whole number of frames. The type system
  then enforces it.

### 1.3 The 10 s minimum is in two places
There is `MIN_PIECE_FRAMES` and the "at least 10 s" in the crate doc. The doc
copy can drift. It is not enforceable except by rewording the doc to name the
constant.

### 1.4 `2 * SAMPLE_RATE / FRAME_SAMPLES` appears twice with two meanings
`boundary.rs` `MAX_WORD_FRAMES` (how far back the submit word can start, which
is openWakeWord's window) and `lib.rs` `prepare` (`PIECE_FRAMES - 2 * SAMPLE_RATE / FRAME_SAMPLES`,
the head start before a forced cut). Today they have the same value by
coincidence. The second one is an unnamed tunable. Name it (`CUT_HEAD_START`).
- Enforcement: none mechanical beyond review. A clippy-style "magic number"
  rule would be noisy.

### 1.5 `MAX_WORD_FRAMES` restates a fact owned by `rost-wake`
"how much audio an openWakeWord classifier looks at" (2 s) belongs to
`rost-wake`. `rost-live` cannot depend on `rost-wake` (the second program does
not use it). So the value has to be duplicated. Nothing keeps the two in step.
The binary, which depends on both, could carry a const assert that
`rost_wake::WINDOW_SAMPLES` (or its equivalent) `<= MAX_WORD_FRAMES * FRAME_SAMPLES`,
if `boundary` exported the constant.

### 1.6 Frame duration and sample rate restated in the bench
`rost-bench/src/live.rs` has `const RATE: f64 = 16_000.0` and a literal
`+ 0.032` (one frame in seconds) in the non-clocked replay loop. Both should
come from `rost_vad::SAMPLE_RATE` / `FRAME_SAMPLES`. They have not diverged.
- Enforcement: a text rule against the `16_000` / `16000` literals outside the
  `rost-vad` definition would catch this across the workspace.

### 1.7 `MIN_WORD_GAP` is the odd one out in its units
`MIN_WORD_GAP: usize = 10` is a raw frame count with "320ms" in prose. Its
neighbours are written as `seconds * SAMPLE_RATE / FRAME_SAMPLES`. The comment
copy (320 ms) is only true while a frame is 32 ms. The same goes for the 256 ms
in the `lib.rs` doc versus `8 * FRAME_SAMPLES` in `preview.rs`. A
`frames_from_ms` const fn in `rost-vad` would make one spelling.

## 2. Values nobody can find, change, or trust

### 2.1 No answer to "what are the live tunables"
The tunables are scattered over three files, and only some of them are named:
- `boundary.rs`: `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES`.
- `preview.rs`: `PREFER` (6 s), `ROLL` (8 s), `LIMIT` (10 s), and unnamed: the 3-frame pause test,
  the 10-frame lead-in (`first - 10`), the 4-frame minimum job (`4 * FRAME_SAMPLES`,
  "too little audio to give text"), and the 8-frame (256 ms) hold-for-agreement.
- `lib.rs`: the unnamed 2 s cut head start.
- `job.rs` `preview_options`: `Search::Greedy`, timestamps off, no fallback,
  `AudioContext::Fit { margin: 100, minimum: 0 }`. The `100` is in
  encoder positions, not milliseconds or frames, and nothing says so.
Only `Threshold` is injected (through `Live::new`). Everything else is a private
const, so neither the second program nor the bench can try other values.
`brokkr bench live` measures latency and revisions, exactly what these knobs
trade, but it cannot sweep them.
- Fix: a `LiveOptions` struct (piece policy plus preview policy) with
  `Default` holding today's values and documented units. Pass it to `Live::new`,
  and give the bench flags or a TOML for it. The final-text contract constants
  (`PIECE_FRAMES`, `MIN_PIECE_FRAMES`) could stay fixed, since they define "the
  rule røst types by".
- Enforcement: a struct is structural. It does not stop someone adding the next
  literal inline.

### 2.2 The preview's lead-in subtraction relies on another constant
In `preview.rs` `job`: `if first >= ROLL / FRAME_SAMPLES { from += first - 10; }`.
The `- 10` does not underflow only because `ROLL / FRAME_SAMPLES` (250) is
larger than 10. Change `ROLL` below 10 frames, or move the lead-in into a
tunable, and it underflows (a panic in debug, a wrap in release). Use
`first.saturating_sub(LEAD_IN)`, or a const assert `LEAD_IN < ROLL / FRAME_SAMPLES`.
- Enforcement: a const assert.

### 2.3 The preview search is fixed, and only the caller's options flow through
`preview_options` overrides the search, timestamps, fallback and audio context
for every caller. A second program that wants beam previews, or a smaller margin,
has to fork. It belongs in the `LiveOptions` from 2.1.

## 3. One channel, one implementation

### 3.1 There is no diagnostic channel at all
`rost-live` has no `tracing` dependency and logs nothing. Significant events that
are invisible to an operator:
- A detector error (`d.push(frame).ok()` in `frame_done`). It becomes `None`, so
  the frame is "not quiet", and this is silent. See 4.1.
- A cut, whether it was forced (`!cut.in_pause`) or at a pause. `cut()` discards
  `cut.in_pause` entirely. `dictation.rs` exposes it as `Piece::forced`, while
  `Live` throws it away. So the second program cannot tell whether a word may
  have been split.
- A quiet piece that was dropped.
- Jobs cancelled by a cut or by a candidate change.
For a library with no logging dependency, the answer is not `tracing` but
returning it: put `forced` / `dropped_quiet` / `detector_failed` in `Snapshot` or
in a `pieces()` item type. Today `pieces()` yields bare ranges.
- Enforcement: none beyond the API shape.

### 3.2 The bench prints text with `println!` and mixes formats
`rost-bench/src/live.rs` prints human lines and `--show-text` lines with
`println!`. That is acceptable for a CLI benchmark. The `report` line is one
very long line (about 15 fields). That is noted under "lines so long nobody
reads them", though the JSON path is what `brokkr bench` reads.

## 4. Errors

### 4.1 Detector failures are swallowed into "not quiet"
`frame_done`: `self.detector.as_mut().and_then(|d| d.push(frame).ok())`. The
crate doc makes this a policy ("A frame the detector failed on is not quiet"),
and it is the safe direction for the final text. But the error value is dropped.
A detector that fails on every frame (wrong model, broken state) turns into
"no frame is ever quiet". The results are: nothing is shown, since previews need
`is_speech`; every cut is forced at `cut_point`'s fallback; and no piece is left
out. All of this happens with no signal. Count the failures and expose the count
(or the first error) through `Snapshot`, so the caller can decide.
- Enforcement: the `.ok()` on a `Result` in production code can be flagged by
  a text rule. The workspace already denies `ok_expect` and
  `let_underscore_must_use`, but nothing flags `.ok()` discards.

### 4.2 `push` after `end` aborts the process
`assert!(samples.is_empty() || !self.ended, "audio after the end")`. The caller
controls this. In the second program a late audio callback after the user stops
would bring the process down. It should be a refusal: return a `Result`, or
ignore it and count it. `end()` already tolerates being called twice, so the
crate is inconsistent with itself.
- Enforcement: a text rule against `assert!` outside `#[cfg(test)]` in library
  crates, with an allowlist for internal invariants.

### 4.3 The `expect("a whole frame")` in `frame_done` is an internal invariant
This one is fine. It is noted so that it is not confused with 4.2.

### 4.4 `transcribe` loses the cancel distinction
`rost_live::transcribe` returns the first `Err` from `job.run`, including
`Cancelled` from `Live`'s own cancellation. In the batch path nothing cancels
(everything is pushed and ended first), so it cannot happen today. But the loop
does not handle `abandon` the way the bench's `complete` does. The policy for "a
job came back cancelled" is implemented only in the bench (`Err(Cancelled) if job.cancelled()`),
so every caller has to reinvent it. See 5.1.

## 5. Policy invented per call site

### 5.1 The job-completion protocol lives in each caller
The contract is: run the job, on `Ok` call `apply`, on `Cancelled` with
`job.cancelled()` call `abandon`, and on other errors decide. It is written out
in the bench's `Replay::complete`, partly in `rost_live::transcribe` (no
`abandon`), and presumably again in the second program. Also, `apply` and
`abandon` silently ignore a job that matches nothing. A `Live::finish(job, Result<Transcript>) -> Result<()>`
that owns the decision would make one implementation.
- Enforcement: structural (one entry point). If `Job` were consumed by value
  (`apply(job, ..)`), a job could not be applied twice or both applied and
  abandoned.

### 5.2 Cut placement policy is computed in three places
`Boundary::proposed_cut` (piece cut, earliest `MIN_PIECE_FRAMES`),
`preview.rs` (`cut_point(window, threshold, ROLL / FRAME_SAMPLES)` for the
preview window) and `rost-vad/src/clip.rs` (whole-clip segmentation). They share
`cut_point`, which is good. The "earliest" parameter and the window are chosen
ad hoc at each site.

## 6. Ambient dependencies

None in `rost-live`. There is no clock, randomness, environment or working
directory. The bench uses `Instant::now()` directly, which is appropriate for a
benchmark.

## 7. Shared state and locking

### 7.1 The spectrogram cache assumes the audio prefix never changes
`job::Input::through` reuses a cached `Spectrogram` keyed only by `range.start`
and only ever appends. That is correct only while `self.audio[start..]` never
changes once seen. `end_before_submit` breaks the assumption: it truncates
`self.audio`. It is safe today only because it immediately calls `end()`, so no
new audio can arrive at the same start. If anyone later allows audio after a
truncation (for example, a "remove last word and keep listening" feature), the
cache would serve stale samples. The invariant is held by ordering, not by
structure. Invalidate `inputs` on truncation, or key the cache by a
generation counter.
- Enforcement: a test that truncates and then requests the same start, or a
  debug assertion comparing the cached prefix length with `audio.len()`.

### 7.2 Cancellation flag ordering
`Pending` / `Job` use `Ordering::Relaxed` on the cancel flag. That is fine for a
hint flag. It is noted because correctness rests on the `Arc::ptr_eq` identity
check in `apply`, not on the flag. That is structural and good.

### 7.3 `Boundary` exposes `pub probabilities` and `pub threshold`
Both `Live` and `Dictation` push into, truncate and drain
`boundary.probabilities` directly. `Live::push` also derives "a frame is done"
from `probabilities.len()` versus `audio.len() - open`. Two pieces of state (the
audio and the frames) are kept in step by every writer (push, cut, end_before_submit,
the test helper `push_frames`) separately. `Dictation` repeats the same pairing
with its own `audio`. A `Boundary` that owns both frames and samples, with
methods `push_frame`, `cut`, `truncate_to`, would make the pairing structural.

## 8. Unbounded growth

### 8.1 `Live` keeps every sample of the recording forever
`Live::audio` is never drained. Offsets are from the start of the recording,
and pieces only store ranges into it. Committed pieces keep their audio for
their whole lifetime. There is also no maximum length: the binary's
`Dictation` has `MAX_SECONDS = 300` because "a noise that the VAD takes for
speech would keep røst from ever hearing the wake word again", and `Live` has
no equivalent. At 64 KB/s of f32 this is about 230 MB an hour, plus `pieces`
growing without bound. A detector that never reports quiet (see 4.1) makes this
likelier.
- Fix: drain audio before the start of the oldest piece that still lacks text,
  keep a base offset for the ranges, and add an optional maximum duration in
  `LiveOptions`.
- Enforcement: a test that pushes N minutes and asserts a bounded `audio.capacity()`.

### 8.2 `Preview::prefix` grows for the whole piece
It is bounded by a piece (28 s), so this is fine. It is noted only for
completeness.

## 10. Code that is no longer load-bearing

### 10.1 `with_submit_word` / `end_before_submit` have no in-repo caller
They are used only by tests. They may serve the second program, which is not in
this repo, so this cannot be confirmed dead from here. Also, `end_before_submit`
works without `with_submit_word`. The flag only changes the head start in
`prepare`. So the builder is an optimization switch, not a mode, and the name
suggests otherwise.

### 10.2 `MIN_PIECE_FRAMES` is re-exported, and nothing outside the crate reads it
`pub use boundary::{MIN_PIECE_FRAMES, PIECE_FRAMES}`. The binary gets the
constants through the path include, not the re-export. The bench reads neither.
It is a candidate to keep only if the second program reads it.

### 10.3 `Snapshot::received` and `Job::samples` are used only by tests
`Job::samples` is used by tests only. `received` is not read by the bench. They
are small and possibly used by the second program.

### 10.4 A stale comparison in the bench's human output
`run` compares the live text with `engine.transcribe(&samples, ..)` on the whole
recording, and prints "differs from". For recordings over 28 s the contract
says they must differ (pieces against one long call), so the comparison is
meaningful only for short clips. That is not stated in the output.

## 11. Host assumptions and writes

- `rost-live` itself makes no host assumptions and writes nothing.
- The bench defaults `--silero` to the relative path `models/vad/silero_vad.onnx`,
  which depends on the working directory. That is fine under `brokkr`, but it
  fails with "cannot load" from another directory. This is a refusal with
  context, which is acceptable.
- The bench's `--threads` default ("one per physical core") is the engine's
  default, not owned here.
- Hard-coded 16 kHz mono throughout. That is a contract of `rost-vad`, inherited
  and not checked: `push` accepts any `&[f32]`, and there is no sample-rate
  parameter, so audio at the wrong rate gives a wrong answer silently. A
  newtype for 16 kHz mono buffers, or a rate argument checked at `Live::new`,
  would turn this into a refusal.

## Lateral findings

- `Live::cut` throws away `Cut::in_pause` (see 3.1). This is an information loss
  that the binary's twin does not have.
- `rost_live::transcribe` is a second final-text path. It runs jobs in order with
  no previews, while `Live` driven live can have the final come from a
  `candidate` job prepared earlier. The crate claims both give identical text,
  since candidate ranges must equal the sealed range. Nothing tests that a
  candidate-sourced final equals the `transcribe` output for the same audio and
  detector. The bench's `--json` checks only pass-to-pass equality.
- `Preview::missing` indexes `boundary.probabilities[(start - open)/F..(through - open)/F]`.
  It relies on `through <= arrived`, which holds because `held` ranges come from
  shown previews. This is correct but unchecked. A `get(..)` with
  `is_some_and` would make it total.
- The `PIECE_FRAMES` doc comment cites the binary's `stt` module from inside a
  library crate shared with another program. For that program the sentence is
  meaningless.
