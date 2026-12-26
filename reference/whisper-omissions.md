# When a timestamp changes the words

On bygg at ea9b63c, nb-whisper medium q5_0 missed one of seven repetitions on
`dump.wav`. The speaker supplied the count. Both engines saw the whole recording
in one window. The omission is already in the chosen tokens, before segment
cutting, silence detection or any cleanup in the application.

## Greedy decoding

At four threads and 1286 audio positions, the first eight
tokens agree. Token nine ends the first segment. These are natural log
probabilities at the same prefix. Higher wins.

| Scorer | 4.52 s | 5.72 s | Repetitions |
|---|---:|---:|---:|
| roest-whisper, AVX2 | -1.449 | -1.332 | 6 |
| whisper.cpp via whisper-rs 0.16 | -1.374 | -1.436 | 7 |
| whisper.cpp, one thread | -1.436 | -1.272 | 6 |

Force just token nine to the other engine's choice and resume greedy decoding.
The complete texts swap. After 4.52 s the next segment starts at 4.54 s and
ends at 7.78 s. After 5.72 s it starts at 5.82 s and ends at 9.26 s. The
different segment boundaries change what the decoder sees before the run of
four repetitions. Both paths cover that audio. Only one emits all four.

Replaying each completed sequence in both decoders gives a second check.
Apply the same Rust token restrictions to both rows of logits after each
prefix. On the 65-token Rust path the only disagreement about the next
best token is at token nine. On the 73-token whisper.cpp path there is one
more at token 46, another timestamp. Both paths are legal in both engines.

## Beam search

For a greedy comparison in `brokkr bench transcribe`, use `--beam 1 --fallback off`.
At wider beams, roest-whisper keeps the likeliest continuations and whisper.cpp
samples with replacement. Even identical token scores can lead to different texts.

At width five the winning paths differ from the very first timestamp. Rust's
winner starts at 0.06 s, whisper.cpp's at 0.02 s. The latter is the most
likely first token in both engines. Both paths survive in Rust until token
20. Here is what happens if the Rust search runs first on its own decoder,
then on whisper.cpp's decoder via `TokenModel`, with the same search rules.
The scores are cumulative log probabilities, before length normalization.

| Decoder | Best continuation of the 4.52 s path | Rank among candidates | Fifth place |
|---|---:|---:|---:|
| roest-whisper | -7.457 | 9 | -7.014 |
| whisper.cpp | -7.339 | 11 | -6.818 |

Neither run keeps that path. The two runs return identical tokens.
Sampling in whisper.cpp can miss higher scoring alternatives and keep this path.

Restricting token nine to 4.52 s in Rust recovers the seven-repetition text
at width five too. Its mean log probability is -0.26661, just below the
unrestricted winner's -0.26537. That winner passes the entropy test and
comfortably clears the -1 fallback threshold. A confident omission gives
the retry logic no signal. Even keeping both completed paths would leave
the six-repetition text ahead under the current ranking rule.

## Independent arithmetic check

Rust's packed q5_0 products quantize blocks of activations too. To check
the model without that rounding, expand both sets of weights to f32 with
`WeightFormat::F32`. In a probe copy of whisper.cpp, use ggml's own q5_0
reader to expand the same matrices, use f32 convolutions and attention
caches, and evaluate GELU with erf. Feed both encoders the same Rust mel
window. This checks the network independently of differences in the audio
front ends. It cannot recover precision already lost in the model file.

At eight threads the norm of the encoder difference divided by the norm
of whisper.cpp's output was 0.000017. With the Rust search and each decoder
in turn, all 65 greedy tokens and all 66 beam-5 tokens agreed. Replaying
these paths with the same token restrictions gave maximum absolute
differences in chosen-token log probabilities below 0.0001. Both still
gave six repetitions. This rules out the packed kernels as a necessary
cause. It does not single out one rounding operation in the stock engines.

## Sensitivity to context

These are counts on the same recording and model at four threads. Each cell
gives roest-whisper followed by whisper.cpp. Turning temperature fallback on
or off made no difference to any of these texts.

| Audio positions | Greedy | Beam 5 |
|---:|---:|---:|
| 1186 | 7 / 6 | 6 / 6 |
| 1236 | 6 / 6 | 6 / 6 |
| 1286 | 6 / 7 | 6 / 7 |
| 1336 | 7 / 7 | 6 / 7 |
| 1500 | 6 / 7 | 6 / 6 |

The counts alone say nothing about the accuracy of the other words. Neither
full context nor agreement between engines establishes the correct count.
With 1286 positions Rust also returns six at widths 2, 3, 4, 6 and 8.
At widths 1 and 5 the Rust texts were unchanged at 1, 4 and 12 threads.

### How much silence to leave after speech

Keep 100 positions (2 s). For each window, count the complete 10 ms frames
left, round up to pairs, add the margin and cap at 1500 positions. A 3 s
clip uses 250 positions. A 28 s clip still gets the whole margin.

The loader enforces the full window size exported by `roest-whisper`.
`roest::transcribe::policy` reserves the margin and `Boundary` takes as many whole
detector frames as fit in the remaining positions. Live can append a final
partial frame, but only to a piece with room for another whole frame, so it
never takes from the margin. Whole-recording scoring with
`--live` runs only final jobs and applies the requested margin to each
decode. Streaming previews fit their own audio independently. The default
in `roest::live::PreviewPolicy` is also 100 positions. Vary it with
`brokkr bench live --preview-margin` without changing the final search.

On bygg with the engine at 51590b2, run `brokkr run rost-bench -- score`
with each `--folder` below, `--model models/stt/nb-whisper-small-q5_0.bin`
or its medium counterpart and the indicated `--margin`. Use beam 5, timestamps,
fallback on, f32 audio cache and no prompt. Score the engine output before
application filters or the full-context retry. Each cell counts **wrong /
missing / invented** words against the folder's key. In this comparison
invented includes repeated insertions.

| Model | Margin | `brokkr.d/speech` (5) | `recordings/second` (22) | `recordings/dialect` (4) | All 31 |
|---|---:|---:|---:|---:|---:|
| Small | 100 | 13 / 4 / 0 | 27 / 3 / 19 | 23 / 8 / 3 | 63 / 15 / 22 |
| Small | 75 | 13 / 4 / 0 | 26 / 3 / 19 | 24 / 7 / 3 | 63 / 14 / 22 |
| Small | 50 | 13 / 4 / 0 | 26 / 10 / 20 | 23 / 8 / 3 | 62 / 22 / 23 |
| Medium | 100 | 7 / 8 / 0 | 15 / 3 / 29 | 21 / 8 / 3 | 43 / 19 / 32 |
| Medium | 75 | 8 / 8 / 0 | 14 / 3 / 25 | 22 / 7 / 3 | 44 / 18 / 28 |
| Medium | 50 | 8 / 8 / 2 | 14 / 4 / 25 | 21 / 8 / 3 | 43 / 20 / 30 |

At 50, small lost seven extra words on one clip. At 75, total edits fell
by one on small and four on medium. Three of the four came from fewer
insertions against an empty reference. Medium made one more substitution
on NPSC. The seven clips up to 6 s scored the same at all three margins
(small 3 / 1 / 1, medium 5 / 0 / 0). Using a smaller margin only for
those clips would therefore tie the baseline on both models.

Check that tie against changes in where short clips end. Take every run
of complete NPSC sentences up to 6 s in the five clips, using the corpus
start and end times. Append 0, 250, 500, 1000 or 1500 ms of zeros, keep
only results up to 6 s and exclude the unchanged originals. For longer
speech compare the two leading margins on the 19 cuts and joins described
under "Check against human transcripts" below. These are sensitivity
checks on the same voices. Overlapping cuts can count one error repeatedly.

| Margin | Small, 30 short | Medium, 30 short | Small, 19 longer | Medium, 19 longer |
|---:|---:|---:|---:|---:|
| 100 | 28 / 4 / 0 | 25 / 7 / 0 | 50 / 23 / 4 | 29 / 31 / 4 |
| 75 | 29 / 4 / 0 | 24 / 8 / 0 | 48 / 22 / 4 | 30 / 33 / 3 |
| 50 | 37 / 6 / 0 | 25 / 7 / 0 | untested | untested |

Very short phrases can also cost a second decode. On 28 cuts at pauses
from `dump.wav` and seven FLEURS recordings (0.78 to 6.22 s, no added
quiet), raw text exceeded 20 letters and digits per second once on small
and once on medium at 100. At 75 the counts were one and three, at 50
zero and three. These are warnings only. Application filters run before
the length check and the cuts have no word key.

The modest gains at 75 on the original clips do not hold across cuts.
Neither side of the 6 s split protects medium from additional omissions.
Choosing a finer cutoff on these same few speakers risks fitting their
particular pauses. Before reducing the margin, check new voices, a new
model or different decoding settings against human keys, including short
phrases and genuine repetitions.

### How much of the silence at the end to transcribe

A dictation ends after two seconds without speech. Its text is made from the audio up to 1.2 s after the
last sound (`KEPT_SILENCE` in `segmentation.rs`), so that the final can begin while the listener still waits.
The rest of the silence is left out and nothing replaces it. The margin above comes on top.

On a Ryzen 5900X on 26 December 2026, with a working tree based on 37bfd50, cleaned text through the driver, beam 5. `rost-bench
score --live VAD --clean --quiet N` ends every clip N detector frames after its last sound, with the clip's own
quiet and then room sound from the clips. The last column has the 62 frames of an end by silence. The first
two rows are whole recordings of 4 to 37 s (the user's 42 with speech and four in dialect), each length averaged with its
neighbours, since single clips jump back and forth between two texts from one length to the next. The other two
are 130 phrases of 0.6 to 5 s cut from them at pauses, against the best matching part of the key, which cannot
show words missing at either end. All of `N` was transcribed. With today's rule nothing after 1.2 s is, so to repeat
this, build with a longer `KEPT_SILENCE`. **Wrong / missing / invented**, or all errors:

| | 10 to 12 | 23 to 27 | 36 to 40 | 60 to 64 |
|---|---:|---:|---:|---:|
| Small, 46 recordings | 79 / 38 / 43 | 78 / 41 / 41 | 78 / 32 / 42 | 80 / 33 / 45 |
| Medium, 46 recordings | 53 / 32 / 39 | 52 / 31 / 38 | 54 / 28 / 38 | 54 / 26 / 41 |
| Small, 130 phrases | 204 (10 only) | 181 | 183 | 184 |
| Medium, 130 phrases | 142 (10 only) | 128 | 129 | 127 |

Ten frames, the shortest pause that sets a submit word apart, cost the short phrases more errors than the whole
silence did. From 31 to 40 frames every length was level with the longest. Ten frames with the rest made up by a
larger margin came close to that, without saving work.

The detector can find a word clearly quiet that Whisper still hears. In 32 recordings the last words after a
pause were turned down by 25 dB, with the room sound filled in again. Cut 25 frames after the last frame that
was not clearly quiet, medium missed 173 words instead of 159. So a frame counts as silent only below a score of
0.1 (`TRACE`), which 349 of 351 frames of real room sound do. With that and 37 frames it missed 161, and small 163
instead of 161. Turned down by 15 dB instead, the two missed 62 words with the rule and 70 without.

With both rules, and against the whole silence, the 46 recordings and the five NPSC clips gave

| Model | Whole silence | Up to 1.2 s |
|---|---:|---:|
| Small | 90 / 38 / 44 | 89 / 39 / 40 |
| Medium | 61 / 34 / 42 | 62 / 37 / 42 |

The three words more that medium missed are all in one dialect recording of 37 s, where each length gives another
mix of missing and invented words. The scorer counts repeated words as invented.

### When the only sound is a trace

Keep traces when trimming a piece that already qualifies. Skip a piece whose whole frames are all clearly
quiet, even with traces. This can lose soft words, but on their own these pieces produced more wrong words
than they recovered. Both models also wrote text on every room sound control that passed the proposed rule.

On 26 December 2026 on the Ryzen 5900X, working tree based on a2438a4, a local trial in the scorer used 41
recordings from the two standard sets shorter than 28 s with at least eight frames of room sound. Turn down
the whole recording by 15 to 55 dB in steps of two. Mix back its longest quiet stretch from `Quiet::find`,
repeated forwards and backwards, with gain `sqrt(1 - g*g)` for speech gain `g`. Take the first mix per
recording whose peak Silero score reaches 0.1 but stays below 0.35. This gave 37 clips. For controls,
play the room sound alone for the same duration and apply the same score limits. Seven passed.

The keys gave 567 missing words for empty text. Below are **wrong / missing / invented** with beam 5
and cleaning. For the end, use the whole-file driver with speech threshold 0.2 so quiet ends at 0.1,
keeping the usual 37 frames after the last trace. For a cut, decode the full clip to test leaving the
silence intact. These are simulations with attenuated speech and a fresh detector per clip. They do
not measure natural whispers or the detector state carried across a real cut.

| Model | Trimmed end | Full clip |
|---|---:|---:|
| Small | 113 / 425 / 2 | 114 / 404 / 1 |
| Medium | 106 / 401 / 0 | 152 / 339 / 10 |

Even requiring seven trace frames, one more than any control had, left 30 clips with 411 missing words
for empty text. Trimming the end gave 91 / 295 / 2 with small and 84 / 272 / 0 with medium. A substitution
costs as little as an omission in this score, but puts a wrong word into the focused window.

### Cost on a short dictation

On the same engine and host, use `brokkr bench --iterations 1 encode` and
`brokkr bench --iterations 1 transcribe --engine rost` with
`--recording npsc-short` (4.373 s), `--model`, `--threads` and `--margin` as below.
Compare margins within each model. These are median milliseconds per
pass excluding the first, from one process per cell. The encode bench
includes mel and decoder audio projections. Transcribe includes that
work and wrote the text in one window without fallback or recovery.

| Model | Threads | Margin | Positions | Encode ms | Transcribe ms | Encode and transcribe run IDs |
|---|---:|---:|---:|---:|---:|---|
| Small | 3 | 100 | 319 | 73.93 | 143.57 | 1dc5fcf1, f10d0d7a |
| Small | 3 | 75 | 294 | 67.39 | 135.72 | fdfbe155, e58ce16d |
| Small | 3 | 50 | 269 | 60.99 | 129.08 | 2817e4d5, 9f11c301 |
| Medium | 16 | 100 | 319 | 57.18 | 187.09 | fc95a301, d9520e5a |
| Medium | 16 | 75 | 294 | 52.68 | 181.57 | 97a7045c, b8320661 |
| Medium | 16 | 50 | 269 | 47.74 | 173.59 | 19b786d1, 4ce3c810 |

The bench pass counts changed during the comparison. Small at 100 had
550 encode passes, other encode runs 1200 and all transcribe runs 700.
Restricting each run to passes 2 through 550 changes every median by
less than 0.2 ms. These runs measure neither variation between processes
nor the cost of a full-context retry. The latter encodes 1500 positions
for every window it decodes. Sharing encoder products
across recovery halves would only help when a split actually runs and
would still require separate attention for each half.

## Why the driver waits for a full piece before cutting

An earlier cut can settle words sooner, but changes the context on both sides. On plantasjen
(Ryzen 5900X), a trial on a working tree based on 1efd470 took the first completed pause of at
least ten quiet frames with midpoint at or after frame 312. From frame 380 on, it cut at that midpoint when 62 more
frames had arrived after the pause, including some clear speech. That leaves room for a submit
word and avoids a tiny next piece. At frame 875 the usual cut still took precedence.

With `rost-bench score --clean --live`, default threshold, beam 5, fallback on, q5_0 models, 12
threads, 11 of 31 clips got early cuts (22 standard, four dialect and five NPSC clips tested).
Counts are wrong / missing / invented words against the same human keys.

| Model | Usual cuts | Earlier cuts |
|---|---|---|
| small | 62 / 28 / 23 | 64 / 24 / 28 |
| medium | 47 / 27 / 22 | 55 / 24 / 24 |

Both models missed fewer words overall but made more errors. On standard clip 15 medium went
from zero errors to one wrong and three invented words. On npsc-long the first window had no
eligible ten-frame pause. Splitting the remaining audio cost medium one omission and saved
small one. Keep the full context and independent pieces. The trial gives no evidence for
overlapping forced cuts or guessing which words to discard at a join.

Starting the work sooner is a separate decision. At each of three distances from a full piece,
take the current best pause if there is audible sound on both sides. Count a hit if the window
fills and the actual cut agrees. The nine files were npsc-long, npsc-window, standard and second
20 and 21, dialect 24 and 27, and `recordings/s-mem2.wav`. The last file accounts for 40 of
the 43 cuts. These are opportunities from Silero scores, independent of worker timing.

| Frames left | Predictions | Hits |
|---|---|---|
| 187 | 33 | 19 |
| 125 | 32 | 23 |
| 62 | 28 | 25 |

The last equal pause wins. To rule out a tie, a completed pause must beat the trailing quiet
plus the remaining frames. To improve on the current 62-frame lead this way takes at least
64 quiet frames, longer than the default silence endpoint. Only one of the 43 cuts had such
a pause with sound after it by frame 812. Even a certain winner cannot be committed then.
If input ends before the window fills the driver still transcribes the piece as one.

## When a scrap is left at the end

A clip just longer than a whole number of windows can leave a last window with a fraction of a second,
often only the quiet after the last word. The model then writes words nobody said. Eight dictations
of 60 s, synthetic Norwegian speech cut to 60.256 s, all did so with medium q5_0 and beam 5: the
third window held 0.25 s, and in seven of them the last retry, at temperature 1.0, won.

With `Timing::Recover` and a fitted or full context, `engine/windows.rs` therefore plans ahead. If a
full window would leave 11 to 99 frames, it ends at the quietest 200 ms between 20 and 26 s that pass
the same tests for a pause and activity as recovery's. The last window then has at least 4 s. Without
such a pause nothing changes. Ten frames or fewer never get a window. All eight endings were gone.

On a Ryzen 5900X, medium q5_0, beam 5, cleaned text, score 31 keyed recordings (the five in
`brokkr.d/speech`, the user's 22 and four in dialect) joined with
`rost-bench score --clean --join 30.25 --join 60.25 --tail off --tail 1s`. Eleven joins fit:

| Last window | Wrong | Missing | Invented |
|---|---:|---:|---:|
| As it falls | 36 | 57 | 81 |
| Ended early at a pause | 39 | 60 | 54 |

The joins share clips and have digital silence between them, which makes pauses easy to find.

The known cost: one join lost four words, the opening of a sentence well before the cut. Two of the
eight synthetic dictations also lost a phrase at the start of the shortened window, and three got
words back. A shorter window is a different context, and nothing compares the words afterwards as
recovery does. `roest::live::Dictation` never gets here, since its pieces are at most 28 s.

## Controls

On the eight complete FLEURS recordings, greedy decoding with the fitted
context and fallback off gave identical trimmed text across engines on
both small and medium. Beam 5 with fallback agreed on all eight for small
and seven for medium. Switching Rust from the fitted context to 1500
positions changed six of eight texts for small and two for medium at beam
5. These comparisons measure agreement, without a reference transcript.

On the 1.26 s cut starting just before the first repetition, medium with
beam 5 and fallback gave 61 words with 163 positions and two with 1500,
before application filters. Choosing the longer text would keep the error.

## What to test before changing the search

Use speaker-verified counts or transcripts. Include genuine repetition,
short clips, silence, several voices and both model sizes. Measure omissions
and insertions separately. For example, a second decode with different
context can expose a disagreement, but preferring more words also rewards
hallucinations. Test whether independent evidence of speech in the disputed
interval can select the better result. A timestamp spanning that interval
does not tell how many words were said.

## When the end token leaves speech behind

There is a second failure with a different remedy. On the dictation starting
4.352 s into `dump.wav`, small q5_0 at beam five ended its second segment
at 7.08 s and chose the end token. Its mean log probability was -0.292.
The engine advanced by all 19.35 s of complete frames. Five words survived.
The two-part retry below gave 19, including the remaining greetings, with
some spelling changes.

On 579 arbitrary cuts of the same recording and eight read sentences,
64 small-model texts had fewer than 60% of the local median word count.
In 54 of those the last segment left at least three seconds. All 100
arbitrary cuts with such a gap that we replayed ended in a closing
timestamp and the end token and advanced the full window. Their mean
token log probabilities ranged from -0.682 to -0.160. Even an early end
with high confidence can be wrong. Sometimes the words are from the end
of the audio and the missing speech comes *before* them.

### Recovery in Engine::transcribe

The default `TranscribeOptions::timing` is `Timing::Recover`. It requests
timestamps and leaves the token limit to the model. Both `Timing::Timed`
and `Timing::Untimed` disable recovery and allow an explicit token limit.
With recovery enabled, consider a whole advance that stops on the end
token or a timestamp at the clip end. After an early close, an opening
timestamp at the clip end leaves the same gap as the end token. The beam
counts these endings once, preferring a text that passes the entropy
test and then the likelier ending. Only the timestamp counts towards
entropy. Require at least nine seconds of audio in
the window and three seconds after the last segment. Allow one second
of timestamp error before checking the remaining signal. Use the tenth
and ninetieth percentiles of power in 10 ms frames. Require a factor of
16 between them and a high level within 20 dB of the window's high level.
This rejects steady noise and faint room sound without assuming a mic gain.
It is a conservative test for activity. Other varying sounds can pass.

Split at the quietest 200 ms in the middle third that are at least 10 dB
down with activity on both sides. Retry the two parts independently using
the original mel scale and the caller's context policy. No overlap,
recursion or change of advance. Each part must advance its whole window
and stop on the end token or a timestamp at the clip end. Trust the end
token even without a closing timestamp. Reject repetition and token or
context limits, even if the last token was a timestamp. An unclosed first
segment gets the whole span regardless of why the search stopped.
The last segment must leave less than three seconds. Require a score of
at least -0.5 and at most 20 letters and digits per second.

Judge each part as soon as its winning search is final. If it fails these
tests, keep the original and stop the other part before the next model pass.
Count two `Work::recovery_halves` even then, since both parts were encoded,
projected and given their prompts. Count fallback searches started on either
side up to that decision, even if unfinished.

If the paired decode encounters an error, keep the
original and increment `Work::recovery_failures`. `WindowReport::recovery`
says which half and why, or only the kind of an unexpected error. Neither half nor its fallback
searches count in that case, even if one finished. Cancellation still
stops the transcription.

Require at least three additional words and reject a repeated passage
of eight words or more. Keep at least half of the original words in order
and miss at most two, ignoring case and punctuation. Comparing letters
instead let a replacement lose five consecutive words while matching
90% of the letters. The check can reject real repetitions and can still
miss substitutions. A rejected retry leaves the first text intact.

### Evidence and limits

Small q5_0, beam five, margin 100 and normal temperature fallback on
bygg. Replay the original cuts with gaps of at least three seconds,
keeping the archived baseline on the other cuts. The local median uses
up to five adjacent cuts each way, Rust greedy and beam five and
whisper.cpp beam five. Neighbours can fail together. The cuts overlap
and the numbers are comparisons on these recordings only.

| Policy | Below 60% of median, of 579 | Unmatched reference words, of 8084 | New repeated passages | New insertion runs |
|---|---:|---:|---:|---:|
| Original | 64 | 1344 | 0 | 0 |
| Append from last timestamp | 18 | 974 | 30 | 6 |
| Replace with full context | 28 | 804 | 2 | 4 |
| Replace with two parts | 12 | 588 | 1 | 1 |
| Guarded two parts | 34 | 1026 | 0 | 0 |

The last three columns use the 309 cuts of read speech. For omissions
match the words of fully contained sentences, transcribed in isolation,
in order against the whole output. For extra text align to all sentences
touched by a cut, allowing free truncation at either end of the reference.
Count cuts newly repeating a three-word sequence (all are unique in the
reference), then cuts with at least three consecutive insertions and no
such repeat. A split without checks repeated a 17-word passage.

These are proxies. With the guarded retry, individual inserted words
outside repeated word pairs rose from 424 to 447. Insertions in repeated
pairs stayed at 47. Three cuts each lost one previously matched reference
word. Spelling, partial words, and mistakes in the isolated text can
all affect these counts. They cannot establish zero invention or loss.

The guarded retry changed 60 arbitrary cuts and none of 194 cuts with
room sound at the end. On a separate systematic sample of 72 cuts with
medium, two changed. Both retained the original words in order. The
models share the same source audio. Neither test establishes performance
on new speakers. The omission inside a segment at the start of this
document remains possible.

For each model also check five lengths of zeros, five of room sound,
15 of random noise and eight sentences with nine seconds of quiet room
sound added. No guarded retry changed any of them. The unfiltered
baseline itself returned words on 24 of 25 non-speech clips for small
and 22 for medium. This recovery does not solve silence detection.

### Check against human transcripts

On bygg at 3ab9691, score the five NPSC speakers in `brokkr.d/speech`
with `rost-bench score`, nb-whisper q5_0, beam five, fallback on, fitted
context with margin 100, f32 audio cache and no prompt. Use the accepted
forms in `fasit.json`. Count substitutions separately from deletions.
Of inserted words, count extra adjacent copies of a word or passage as
repeated and the rest as invented. A repetition in the key is speech.

| Model | Wrong | Lost | Invented | Repeated |
|---|---:|---:|---:|---:|
| Small | 13 | 4 | 0 | 0 |
| Medium | 7 | 8 | 0 | 0 |

All errors were on `npsc-long` except one substitution by small on
`npsc-short-south`. Both models reached the final words. Small lost
four single words. Medium lost six singles and one pair. The counts
describe the alignment, which can also charge a rephrasing as a deletion
and a substitution.

Neither model left a three-second gap on a whole advance with the end
token. In a probe, skip the gap and the activity test past the timestamp.
Keep the nine-second minimum, quiet cut, activity on both sides and checks
on both pieces. This gives three candidate replacements, all on
`npsc-long`. Small left 1.04 s and 0.16 s in successive windows, medium
1.08 s in the first. None gained even one word. Lowering the minimum gain
from three to one as well would still change nothing.

Taking those replacements without the word checks gives these scores for
`npsc-long` alone. Each cell gives the original followed by the replacement.

| Model | Wrong | Lost | Invented | Repeated |
|---|---:|---:|---:|---:|
| Small | 12 / 6 | 4 / 32 | 0 / 1 | 0 / 0 |
| Medium | 7 / 9 | 8 / 15 | 0 / 5 | 0 / 0 |

In the first 30 s both models split at 17.72 s. Small jumped over 29
consecutive reference words. Medium moved part of a later sentence into
an earlier one, so some words count as both inserted and missing elsewhere.
Both halves passed the timing, confidence and speech rate tests in each
model.

As a sensitivity check on small, take all runs of complete sentences
lasting 9 to 30 s within `npsc-window` and `npsc-long`, excluding the
originals (13 cuts at NPSC sentence boundaries). Join the short clips in key
order and its two rotations, with 0.7 or 2 s of zeros between clips.
These 19 inputs reuse the same speech. Eight gave candidates, none longer
than the original. Taking all eight changed the totals from 22 lost words
to 24, with 50 substitutions, four inventions and no extra repeats in
either case.

Keep the guards. These speakers give no evidence that a shorter gap
identifies a recoverable omission. They also leave the choice among
replacements for gaps of three seconds or more untested. Relaxing the
word checks there needs verified examples where those checks actually
reject a better text.
