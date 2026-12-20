# Hunt: whole passes over a clip, and live text

Scope: `crates/rost-whisper/src/engine.rs`, `engine/recovery.rs`, `crates/rost-live/src/`.
Read alongside: `decoding.rs`, `decoder.rs`, `encoder.rs`, `mel.rs`, `options.rs`,
`src/stt.rs`, `src/dictation.rs`, `crates/rost-bench/src/live.rs`.

## The shape of the cost today

For one dictation of up to 28 s, `stt.rs` options (Fit, margin 100, beam 5, five fallback
temperatures) give exactly one window: `positions = frames/2 + 100`, capped at 1500. So the
engine-level pass structure for a normal dictation is already minimal: one mel, one encode,
one cross-KV projection, one beam search, plus rare fallbacks and a rare recovery split.

Live text is where the passes multiply. Every `Live::job` for the growing piece is a full
`Engine::transcribe` of `open..now`: mel from scratch, encoder over `L/20ms + 100` positions,
cross-KV for all 24 medium layers, beam 5 from the first token, fallbacks and recovery
enabled. Job cost grows with the piece (encoder linear part in `p`, attention in `p^2`, and
the beam search in the number of tokens), so updates get slower exactly as the piece gets
longer, and the sum over a piece is roughly quadratic. That is the "every 2 s, up to 7 s
behind" on the Xeon with medium. The final text then waits for (a) whatever stale job is
still running, which Live will discard, plus (b) a full transcription of the last piece.
That is the "up to 15 s after the end": about one stale job plus one full 28 s job.

Exact reuse across live updates is impossible by construction, and it is worth stating why
so nobody chases it: the encoder attends bidirectionally, so every output position changes
when audio is appended; and `log_mel` scales by the loudest point of the clip, so even the
input can shift. Nothing downstream of the encoder survives an append. The contract only
binds the *final* text, though. Tentative text has no exactness requirement at all. That
asymmetry is the whole opportunity.

## 1. High conviction, architectural: split live work into cheap tentatives and a speculative exact final

This is a rewrite of `rost-live`'s scheduling and of the engine boundary it sees. It is the
single biggest win in this scope, and I would do it as one coherent change.

### 1a. The final: decide the final range early and transcribe it speculatively

Bottleneck: the final range is only known when the caller calls `end()`, and only reused if
the last tentative happened to cover exactly that range. In practice it almost never does:

- røst ends a dictation after `silence_duration_ms: 2000` of quiet, so the recording carries
  about 2 s of trailing silence that arrived after any tentative started.
- With a submit word, `Dictation::remove_last_word` truncates the audio retroactively to the
  start of speech after the last clear pause (>= 320 ms gap). No tentative ever ended there.
  `Live` has no truncate at all today, so wiring it into røst will need one anyway.

Redesign: make the final range a function of the VAD, not of when audio stops arriving.

- Define the recording's end as "last speech frame + a fixed tail" (or, for a submit word,
  the start of the word, exactly as `last_word_start` computes it). The 2 s endpointer wait
  only *decides* that the dictation is over; it does not have to be in the transcribed
  audio. Whether the 2 s of silence belongs in the clip is a product decision, but the
  `CONTEXT_MARGIN` of 100 positions already gives whisper 2 s of silence after the audio, so
  dropping real trailing room noise should not hurt and may help.
- Live then schedules a *final-candidate* job, with the exact final options, the moment a
  pause qualifies as a possible end (quiet for the tail length after speech). Its range ends
  at the pause start + tail. If speech resumes, the candidate is cancelled or discarded; if
  the dictation ends there, it is the final text and is reused under the existing rule
  "covers exactly the last piece", so the contract is untouched.
- For the submit word, every qualifying pause (>= `MIN_WORD_GAP` quiet frames) is such a
  candidate boundary, and `remove_last_word` will cut exactly at the start of the speech
  after one of them.

Payoff: the final job starts up to 2 s (silence end) earlier, or as early as the start of the
submit word, and never queues behind a stale job. Latency after the end drops from
"stale job + full job" to roughly "full job - endpointer wait". On the Xeon with medium that
is the difference between ~15 s and something like 5 to 8 s for a 28 s piece. For short
dictations (the common case, a few seconds), the final could be ready at or before the end.

Risk: product semantics of what audio is typed (trailing silence, submit word boundary) move
into Live; that must match `Dictation` exactly or the reuse never fires. Worker contention:
a candidate job delays tentatives. That is the right priority.

### 1b. Cancellation of superseded work

Bottleneck: `Job::run` takes a `Cancel`, but `Live` never tells the worker a job is dead.
Three cases waste whole transcriptions today:

- After `cut()`, any running job for the growing piece covers `open..x` with `x` past the cut;
  `apply` only keeps it if a piece covers exactly that range, which a cut piece never does.
- After `end()`, a running growing-piece job that does not cover exactly the final range.
- A tentative running when a newer final candidate (1a) is scheduled.

Redesign: a generation counter per job (the project's `AtomicU64` interrupt pattern),
exposed as a cheap `Cancel` the worker passes to `Job::run`. `cut`, `end` and new
candidates bump it. This is local, small and removes up to one full job (several seconds on
the Xeon) from the final latency. Do it regardless of everything else.

### 1c. Tentatives: bounded, cheap passes instead of full transcriptions

Bottleneck: a tentative is a full-fidelity transcription of the whole growing piece. Its cost
grows to that of a 28 s final, and it is thrown away at the next update.

Redesign, in order of payoff:

1. **Trailing window.** Encode only the last W seconds of the growing piece (say 8 to 10 s,
   so 500 to 600 positions with the margin, constant). Text before that comes from the
   previous tentative's stable part, and is passed as the `previous_text` prompt (already
   supported, up to half the text context) so the model continues coherently. Per-update
   encoder cost becomes constant instead of growing to 1500 positions; on the encoder's
   `p^2` attention term that is ~6 to 9x less at the end of a long piece. `Mel::section`
   already isolates a range at the scale of the whole clip.
2. **Greedy, no fallbacks, no recovery, no timestamps** for tentatives. Beam 5 versus 1 on a
   bandwidth-bound decoder is less than 5x, but still substantial, and fallbacks can turn
   one decode into six. Nobody reads tentative timestamps.
3. **Forced prefix (LocalAgreement).** Tokens that two successive tentatives agree on are
   fed as one batched `prefill` (matrix-matrix, cheap) instead of being searched again step
   by step; only the tail is decoded autoregressively. The decoder's `prefill` already takes
   arbitrary tokens and wanted rows; what is missing is a `decode_window` entry point that
   starts the search after a forced prefix (rules state included). Combined with the
   trailing window, the forced prefix is the agreed text that falls inside the window.
4. Optionally a smaller model for tentatives (small keeps up on the Xeon today) and medium
   only for final candidates and cut pieces. The engine is cheap to hold twice in 32 GB;
   on the customer's Xeon memory is the question. This is the bluntest version of the same
   idea and trivially correct.

Payoff: tentative cost becomes roughly constant per update (a few hundred milliseconds on the
Xeon for medium with a short window and greedy, versus seconds), so updates come about
once a second regardless of piece length, and the worker has headroom for the final
candidates of 1a.

Risk: tentative text quality and stability (flicker) change; the trailing window can misread
words straddling its start. None of it touches the final text. The `Snapshot` rule
"tentative follows committed" is unchanged, but "tentative" now has its own stable/unstable
split, which the UI may want.

### What Live needs from the engine (the new boundary)

Today Live can only call `Engine::transcribe(samples, options)`. The redesign wants:

- `transcribe_mel(&Mel, first, frames, options)` or equivalent, so Live can keep one growing
  spectrogram and hand sections to the engine (see 3b) and the stt retry can reuse it.
- A tentative entry point: encode a section, decode with a forced token prefix and a
  `previous_text` prompt, greedy, returning tokens (so the next update can find agreement
  on tokens, not on re-tokenized strings).
- The existing `Cancel`, honored between layers (it already is).

### What to ask of sibling scopes

- Decoder/decoding scope: a `decode_window` variant that accepts forced tokens after the
  prompt and starts the search from there, with the timestamp rules primed by them. This is
  the one change that unlocks 1c.3. Also the batched fallback in 2a.
- Encoder scope: nothing that would make live exact is possible (bidirectional attention).
  The useful thing is that short contexts (500 to 600 positions) are genuinely cheap: make
  sure per-pass fixed costs (KV allocation, buffer resizing, thread fan-out per layer) do not
  dominate at that size, since tentatives will live there.
- Kernels scope: tentatives at greedy width 1 make the decoder a matrix-vector workload; the
  Xeon's memory bandwidth decides it. Weight format per tier may matter.

## 2. Medium value, local: inside one transcription

### 2a. Fallback temperatures run sequentially; batch them

`decode_window` re-prefills the prompt and runs a full single-row `Draw` search per
temperature, up to five in a row, until one is good. Each draw is one row, and the decoder
already handles `max_beams` (5) independent rows per step. Running all five temperatures as
five rows of one batched search costs little more than one row on a weight-bandwidth-bound
decoder, then pick the first good one in temperature order. Needs one RNG stream per
temperature (today one `Random` is shared sequentially, so draw 2 depends on how many numbers
draw 1 consumed). That changes the sampled text but keeps it seeded, deterministic and
thread-independent, so it fits the contract if accuracy holds. Worst-case window cost drops
from 1 + 5 decodes to about 1 + 1.3. Payoff is real only on clips that fall back, which on
noisy dictations with `avg_logprob < -1` is not rare. Speculatively starting the batched
draws alongside the beam (rows 6 to 10) is possible but wasteful in the common case; no.

Also: each fallback re-prefills the same prompt. With a vocabulary prompt (up to ~223
tokens) that is a full batched pass through every layer, repeated per temperature. Snapshot
the text cache right after the first prefill and restore it, instead of recomputing. Cheap
to do; the decoder scope owns `BeamCache`, so ask for a checkpoint/restore.

### 2b. Recovery multiplies the worst case

`recovery::retry` decodes two halves, each with its own encode (Fit, so smaller than the
whole), and each half runs the full options, fallbacks included. Worst case for one window:
(1 + 5) + 2 x (1 + 5) = 18 decodes and 3 encodes. It is rare (needs >= 9 s, an end token >=
3 s before the end, and modulated sound after it), so I would not restructure it, but two
local points: run the halves with fallbacks disabled or capped (a half that needs fallback
is unlikely to pass `credible` anyway: `avg_logprob >= -0.5` is stricter than the fallback
threshold of -1.0), and run the cheap `pause` test before anything else, which it already
does. The left result is computed before the right even when the right half could reject
early; not worth changing.

### 2c. Multi-window clips re-encode overlapping audio

When a window ends with an unfinished segment, the next window starts at `advance` and
re-encodes everything after it, including audio the previous window already saw, at the full
1500 positions. Irrelevant to røst and live, since pieces are capped at 28 s and so always
fit one window with the margin. Note that the bench's `whole` comparison in
`rost-bench/src/live.rs` transcribes the entire recording in one call, which for recordings
over 28 s is multi-window and will legitimately differ from the live text; the "equals"
column only means something up to 28 s.

## 3. Small or follow-up

### 3a. stt.rs retry recomputes everything

`Transcriber::transcribe` re-runs the whole clip with `AudioContext::Full` when the text is
impossibly long. The mel is identical and could be reused (needs the `transcribe_mel` entry
point of section 1). The encoder must run again at 1500 positions; that is the price of the
retry and is fine as long as it is rare.

### 3b. Incremental mel is possible exactly

Each frame's log energy depends only on its own 400 samples; only the scale (clamp at
`max - 8`, then affine) depends on the clip. Store unscaled log energies, append frames as
audio arrives (recompute only the last two frames that straddled the old end), track the
running max, and apply the scale in `copy_window`. Exact, removes the mel from every live
job. Small payoff next to the encoder; do it only as part of the new boundary.

### 3c. Job copies samples

`Live::job_for` copies the piece (up to 1.8 MB) per job. Irrelevant to throughput; mention
only because a `transcribe_mel` boundary would remove it for free.

## Lateral findings

- `Live` has no way to drop the submit word or trailing audio, but røst's `Dictation` does
  both (`remove_last_word`, `finish` dropping quiet pieces). When Live replaces
  `Dictation`, the final range will differ from every tentative range, so the "reuse the last
  tentative" rule will practically never fire. Section 1a turns this from a problem into
  the mechanism.
- `Live` and `Dictation` duplicate the piece cutting rule (`PIECE_FRAMES`, `MIN_PIECE_FRAMES`,
  `cut_point`, quiet pieces left out). `rost-live` computes `PIECE_FRAMES` as
  `28 * 16000 / FRAME_SAMPLES` while `dictation.rs` uses `LONGEST_CLIP / FRAME_SAMPLES`;
  equal today (875), but nothing ties them together. There is also a small behavioral
  difference: `Live::cut` keeps the speech-heard flag per piece and `Dictation` tracks
  `quiet_before` for the submit word. Afterwards, if the redesign works, one owner.
- `Live::apply` for an ended recording clears `tentative` whenever any piece matches, even a
  cut piece that is not the last one. Harmless only because after `end` the tentative is
  shown until the final arrives; worth a test.
- `Engine::transcribe` doc says recovery is disabled by an explicit token limit; it is also
  disabled when timestamps are off, which the doc does not say.
- The bench's live replay pushes audio only between jobs and never cancels, so it measures
  exactly the stale-job penalty of 1b; once cancellation exists it should model it.
