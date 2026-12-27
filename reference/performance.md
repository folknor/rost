# Performance

Measured numbers, each with when and how it was measured. How to run and read the benchmarks is in
the comments of `brokkr.d/bench.toml`.

## Accuracy

As recorded on 21 December 2026, from the user's own recordings scored against their answer keys:

| Speech | nb-whisper small | nb-whisper medium |
|---|---|---|
| Standard Bokmål | about 8 words in 100 wrong | about 4 words in 100 wrong |
| Jæren dialect | about 3 in 10 wrong | about 3 in 10 wrong |

The dialect errors are mostly place names and dialect words.

## From 37bfd50 to 349b74c

The performance work of 26 December 2026 as a whole, on plantasjen, a Ryzen 5900X, with 12 threads, beam 5 and q5_0
models. `brokkr bench transcribe`, medians, seconds a pass, the same text digest in every run:

| Model | Recording | Rounds | 37bfd50 | 349b74c |
|---|---|---|---|---|
| small | `npsc-window` | 2 | 0.900 | 0.784 |
| small | `npsc-short` | 2 | 0.119 | 0.106 |
| medium | `npsc-window` | 1 | 2.71 | 2.36 |

`brokkr bench live` with medium on `npsc-window`, one round of two replays, the same final text. The recording ends with the
speech, so a final begun in a pause does not show here:

| | 37bfd50 | 349b74c |
|---|---|---|
| Final after the end, s | 2.76, 2.64 | 2.52, 2.55 |
| Highest age of the sound on screen, s | 0.46, 0.47 | 0.33, 0.27 |
| Words erased while speaking | 59, 57 | 71, 74 |

Wrong, missing and invented words with `rost-bench score --clean --live`, over 48 of the user's clips and the five `npsc-`
and other clips in `brokkr.d/speech`:

| Model | 37bfd50 | 349b74c |
|---|---|---|
| small | 88, 38, 47 | 88, 40, 41 |
| medium | 62, 35, 43 | 61, 38, 42 |

The three more words that medium misses are all in the four dialect clips. Which change loses them was not tried.

## Speed on the Xeon E5-1650

One round on 21 December 2026 at commit 07d88d9: q5_0 models, 6 threads, beam 5, the 27 s recording
`window`.

| Model | Seconds a pass |
|---|---|
| small | 3.17 |
| medium | 9.6 |

The rest of this section is from 27 December 2026, 6 threads, q5_0 models, at 43b62ce or d85dc29 except where two
commits are compared. `npsc-window` is 25 s of read Norwegian speech. One round unless it says otherwise, so differences
of a few percent are not certain. The texts were the same within every comparison.

### Against whisper.cpp on the Xeon

`brokkr bench transcribe`, whisper.cpp 1.8.3 with OpenBLAS, `npsc-window`, beam 5, fallback on, the same fitted context. Seconds
for a process that loads the model and transcribes once, two rounds. Invocations `420fbfa6548d4efca62789e27b79b1b9` and
`c750a8c567844947addc364d6f8f22fe`.

| Model | roest-whisper | whisper.cpp |
|---|---|---|
| small | 2.8, 2.8 | 14.1, 14.3 |
| medium | 8.3, 8.2 | 38.2, 37.9 |

With one beam and no fallback, medium took 5.7 s against 22.5, without loading.

### Changes measured on the Xeon

| Change | Measured | Before | After |
|---|---|---|---|
| 15a57ac to 2e660d9 | One frame of speech detection | 125 us | 56 us |
| 5600f26 to 30e3341, encoder products in bands | 20 or 80 `encode` passes, small short and long, medium short and long | 15.5, 22.7, 51.7, 72.1 s | 15.5, 22.6, 50.0, 70.6 s |
| 30e3341 to eac3566, vocabulary in units | 10 transcriptions, small and medium | 26.4, 83 s | 26.1, 76 s |
| eac3566 to 15a57ac, keys written in place | 20 `encode` passes, small and medium | 22.6, 69.3 s | 21.5, 67.8 s |
| The same | Encoder attention alone | 16.1 s | 14.7 s |
| The same | Transcriptions with small, short and long clip | 16.7, 26.0 s | 17.3, 26.7 s |

The last two rows disagree about the same change, and nobody has looked into why.

### Audio cache on the Xeon

Ten transcriptions of `npsc-window`, seconds with model loading, f32 always first:

| Model and beams | f32 | bf16 |
|---|---|---|
| small, 1 | 19.5 | 17.8 |
| small, 5 | 25.1 | 23.7 |
| medium, 1 | 56.9 | 52.7 |
| medium, 5 | 74 | 70 |

Projecting the audio took 99 ms the first time and 94 after that with small, 334 and 321 with medium, both in bf16. The extra
invented words on dialect clips, see "Audio attention kernel", still speak against bf16 as the default.

### Live text on the Xeon

`brokkr bench live`, one replay each. The clips end with the speech, so no final begins in a pause.

| | small, 25 s | medium, 25 s | small, 45 s | medium, 45 s |
|---|---|---|---|---|
| Median age of the sound on screen, s | 0.20 | 0.67 | 0.21 | 0.74 |
| Highest age, s | 0.35 | 1.18 | 3.13 | 9.24 |
| Longest gap between updates, s | 2.48 | 2.03 | 3.47 | 8.30 |
| Final after the end, s | 2.48 | 7.46 | 1.73 | 5.14 |

The 45 s clip is cut into two pieces. 2e660d9 against 45cb46e on it, and 37bfd50 against 5600f26 on the shorter clip, showed no
difference beyond the spread of single replays.

Preview margins of 25, 50 and 100 positions with waits of 0, 4 and 8 frames, on the 25 s clip. With small, the defaults of 100
and 8 erased 75 words, the others 105 to 271, for a median age of 0.20 s against 0.14 to 0.18. With medium, margin 100 erased
41 to 50 words, margin 25 erased 68 to 112, with a median age of 0.57 to 0.68 s against 0.41 to 0.53. The wait made no
clear difference there. The time to the final text did not depend on either.

### Keeping up on the Xeon

`brokkr bench driver --plan sustained`, 211 s of real and synthetic clips without long gaps, previews on, one replay for each
model. No audio was refused. The most sealed audio that waited was 27 s with both models, which was a single piece, and no
earlier piece still waited at any later cut. The final text came 2.3 s after the end with small and 6.6 with medium.

### Early finals on the Xeon

`brokkr bench driver`, predicted ends on and off, 9, 3 and 4 replays. Joined clips, some synthetic, and digital silence for
the pauses, so this shows how the mechanism works and not how often real pauses set it off.

| Seconds from the confirmed end to the text | On | Off |
|---|---|---|
| small, 5 s dictation | 0.00 | 0.44 to 0.49 |
| small, 17 s | 1.22 to 1.30 | 2.02 to 2.08 |
| medium, 5 s | 0.58 to 0.70 | 1.35 to 1.44 |
| medium, 17 s | 6.63 to 7.01 | 6.84 to 7.18 |

The final can start 0.77 s before the end. With medium after 17 s it started 0.47 and 0.06 s before, and once not at all until
the end. When speech resumed after a pause of 1.6 s, small had spent 0.45 s on a final that was cancelled, and new words
showed 0.11 s later, against 0.11 to 0.14 with predicted ends off. Medium had not started a final by then.

### Kernels tried on the Xeon

`brokkr bench kernel-brief` at d85dc29, seconds. Four-output panels keep the integer products in 128 bits. Decoded bytes take
288 bytes a group in place of 176.

| Case | Kept | Four-output panels | Decoded bytes |
|---|---|---|---|
| Layer product, small, 1 and 5 rows | 18.0, 20.8 | 19.1, 21.7 | 12.8, 17.1 |
| Layer product, medium, 1 and 5 rows | 18.2, 24.7 | 19.5, 22.8 | 12.9, 17.6 |
| Vocabulary, small, 1 and 5 rows | 33.2, 24.3 | 33.0, 24.9 | 48.2, 35.6 |
| Vocabulary, medium, 1 and 5 rows | 32.7, 24.1 | 32.5, 24.4 | 47.2, 25.5 |
| Transcription, small, two rounds | 2.47, 2.46 | 2.47, 2.48 | 2.51, 2.51 |
| Transcription, medium, two rounds | 7.36, 7.30 | 8.00, 7.76 | 7.90, 7.48 |

The layer cases repeat one matrix, which fits in the cache. A real step reads all layers in turn.

- Encoder weights expanded to floats in scratch took 45.8 to 62.3 s on the feed-forward block, and permanent f32 49.9,
  against 21.8 for the integer kernel. The whole encoder with f32 weights took 1.6 to 2 times as long.
- One, two and three bands took 22.1, 22.4 and 22.1 s there, against 21.8 with six.
- A bf16 cache with adjacent halves was 0.3 to 3.4% slower to read and no faster to write.
- Prompts of 36 to 192 rows took 2 to 46% less time in strips than in independent blocks of rows, in all sixteen cases, over
  300 and 1372 audio positions with small and medium.
- The longest time between two cancellation checks in a transcription was 34 ms with small and 53 with medium, in the
  encoder's attention.
- Adding a second of sound to a growing clip took 0.17 to 0.45 ms, and the copy to the convolution input 0.04 to 0.14 ms.

## Rows shared by temperature retries

On 27 December 2026, the scripted decoder tests counted rows after the
prompt. Two retries of a repeating phrase needed 32 rows together in place
of 64. Both still stopped at token 33. In a second test three retries shared
one token and then followed two paths for three more steps. They used seven
rows together and twelve when run separately, with identical results. These
counts exclude the initial search. Elapsed time was not measured.

## Branching text histories

On plantasjen, Ryzen 5900X, 27 December 2026, working tree based on 33da877.
A temporary test through `brokkr test` ran 12 threads on AVX2. Five prompt
positions, then 192 steps of five beams, using deterministic noise for the
queries (seed 44) and different projected rows at each step (seed 43).
Small had 12 layers of width 768 and medium 24 of width 1024. Each step
timed opening the cache, storing the rows and computing self-attention in
every layer, through publication. No projections, search or audio.

Four variants in one process, reversing their order each round. All planned
the groups and allocated recent tables at layer writes. The first packed on
the caller, scored recent keys one position at a time and shared products
only between adjacent beams. Each subsequent column adds one change. Median
microseconds per step after a warmup, six rounds. The last column gives the
95th percentile for the first and last variants. All output bits agreed.

| Model | Parents after first fork | Caller | Parallel packing | Vector dots | Group by ancestry | p95 before / after |
|---|---|---:|---:|---:|---:|---:|
| small | 0 1 2 3 4 | 324 | 289 | 241 | 231 | 1803 / 949 |
| small | 0 1 0 1 0 | 213 | 212 | 200 | 172 | 822 / 269 |
| small | 0 0 0 0 0 | 193 | 160 | 160 | 173 | 232 / 227 |
| medium | 0 1 2 3 4 | 2018 | 2043 | 1844 | 1839 | 5197 / 4609 |
| medium | 0 1 0 1 0 | 791 | 757 | 738 | 577 | 2114 / 1515 |
| medium | 0 0 0 0 0 | 542 | 430 | 446 | 453 | 671 / 574 |

With five distinct parents, opening a step that packed a panel took a median
1496 and 262 us on small, 3608 and 999 us on medium, first and last variants.
Grouping helps when siblings are separated. With just one parent every step
promotes one row and there are no packed panels or full vectors of recent
positions, so differences between the last three columns there show the noise.

## Preparing decoder products

On plantasjen, Ryzen 5900X, 26 December 2026, a working tree based on 301ff99.
`brokkr run rost-bench -- transcribe` on `npsc-short`, AVX2, 12 threads, q5_0 as stored,
f32 audio cache, fitted context with margin 100, fallback on, empty prompt.
A temporary switch in one process per case alternated the order of each successive pair.
Both arms read self queries in place and normalized the requested rows directly.
One used the old ceiling division of panels and packed the hidden and attention rows on
the caller. The other balanced panels and packed each hidden strip and attention head
on its producer. After a warmup pair, 20 pairs per case. Times are medians in ms for
a whole transcription. Savings are the median of paired differences.

| Model | Beams | Caller | Workers | Saved | Faster pairs |
|---|---:|---:|---:|---:|---:|
| small | 1 | 89.7 | 86.8 | 1.3 | 13 |
| small | 5 | 130.1 | 129.6 | 3.7 | 15 |
| medium | 1 | 323.1 | 328.3 | 1.5 | 10 |
| medium | 5 | 413.0 | 407.5 | 15.1 | 15 |

All four cases gave the same text digest throughout, also in separate runs before and
after removing the copies. The clearest gains were at beam five. For medium with one
beam the pairs split evenly. Separate runs varied by several times even on small, so
these numbers say little about other clips or machines.

## Decoder prompt length

On plantasjen, Ryzen 5900X, 27 December 2026, working tree based on b9bd769,
AVX2, nb-whisper q5_0 as stored, f32 audio cache. A temporary decoder test
through `brokkr test` alternated the order of ten pairs in one process. Both
paths used the same pool and weights. Encoded rows were deterministic noise
(seed 21), projected before timing. Each pass started a fresh prompt with
token IDs from zero up and asked for raw logits at its last position. The
digest of those logits agreed in every pair.

The old path divided long prompts into independent blocks of rows. The new
one gives each strip of quantized weights all rows above 12, and keeps the
team together on attention tiles of up to 24 queries. Times are median ms
per prompt, including scoring. Saved is the median of paired differences.

| Model | Threads | Audio positions | Rows | Old | New | Saved | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| small | 6 | 300 | 36 | 11.03 | 9.20 | 1.93 | 10 |
| small | 6 | 300 | 37 | 16.61 | 9.54 | 7.26 | 10 |
| small | 6 | 300 | 97 | 42.21 | 21.90 | 20.12 | 10 |
| small | 6 | 300 | 192 | 62.20 | 44.53 | 15.70 | 10 |
| small | 12 | 1372 | 36 | 13.84 | 12.26 | 1.47 | 9 |
| small | 12 | 1372 | 37 | 15.07 | 13.42 | 1.50 | 10 |
| small | 12 | 1372 | 96 | 39.31 | 33.02 | 6.28 | 10 |
| small | 12 | 1372 | 97 | 43.33 | 34.27 | 9.89 | 10 |
| small | 12 | 1372 | 192 | 69.26 | 62.28 | 6.16 | 9 |
| medium | 12 | 1372 | 36 | 48.00 | 42.37 | 5.56 | 10 |
| medium | 12 | 1372 | 37 | 46.01 | 37.62 | 6.69 | 10 |
| medium | 12 | 1372 | 96 | 112.91 | 94.53 | 16.47 | 9 |
| medium | 12 | 1372 | 97 | 125.88 | 101.01 | 23.42 | 10 |
| medium | 12 | 1372 | 192 | 183.01 | 188.58 | -5.56 | 4 |

At 13 rows the new path won at least nine pairs in all three configurations.
At four and ten rows both used direct products, with median differences under
0.2 ms. The gain at 97 rows did not carry over to 192 on medium. These times
exclude the encoder and tell little about a whole transcription.

## How many parents a final needs

On plantasjen, Ryzen 5900X, 26 December 2026, a working tree based on 1efd470, AVX2, 12 threads,
small and medium q5_0, beam 5, margin 100, fallback on. Temporary counters in the search during
`rost-bench score --clean --live` over the 22 standard clips counted 50 initial searches across
both models, including recovery. After the prompt they took 1649 generation steps of five rows
each. Steps here are per window, even when two windows share a pass. Draws are excluded.

After each step, count all parents whose cumulative log probability was at least the fifth live
child's. Even with advance knowledge of the cutoff, those parents cannot be skipped by the rule
that a child's sum never exceeds its parent's. This leaves 8088 of 8245 rows. All five were
needed by this rule at 1527 steps. Only one adjacent pair of steps in the same search fit in
five rows together. The zero timestamp led nine openings and only twice could that parent alone
resolve the next step by this rule. No search could stop sooner by comparing a finished non-loop
against every live sum divided by the maximum possible final token count.

Another trial kept five places for endings and ranked for five on every row. Until the first
ending it dropped the least likely live paths whose combined probability was at most a fraction
of the leader's. At 1% the same 1649 steps took 8204 rows with unchanged word error counts.
At 50% they took 5253 rows but 1657 steps.

For the 50% trial, one round over all 53 clips with both models in the same binary, full beam
first in each folder, took 65.8 s in total for full width and 62.1 s with pruning. These are
whole program times including loading, with row counters on the pruned arm. Only three sets
of counts changed. Medium on dialect clip 24 had one fewer wrong word and two fewer missing.
On `npsc-long.wav` small missed two fewer words and medium missed one more. Keep the full beam.
A word below 1% can win when the leader splits over many timestamps, even when either result
passes the retry checks.

## Growing previews

On plantasjen, Ryzen 5900X, 27 December 2026, 12 threads, AVX2, nb-whisper q5_0.
A temporary probe in `rost-bench live` compared the scaled mel bits including silence
and the position count with the last completed projection, even if decoding was then
cancelled. One real-time replay each of npsc-short, npsc-window and npsc-long with
previews on, margin 100 and agreement wait 8. No two consecutive projections matched
in 1,704 with small or 565 with medium. Five on each model were for beam searches.
The driver already keeps a predicted final when its range is confirmed.
There is little reason here to keep a second copy of the final result or to carry
projected audio across searches. Replaying the same fixed clip in a benchmark would
give a very different impression.

For greedy searches the common prefix covered 250,472 of 429,099 positions with small
and 72,695 of 136,607 with medium, counting through the last position whose five
input frames agreed, before shortening constant silence. A preview now keeps the
second convolution of its first window in the engine workspace. Only positions inside
both shortened inputs can come from there. A change to the peak that alters even one
scaled bin stops reuse at the first position that could see it. Finals skip this cache.

The first projection of queries, keys and values took 0.80 of 46.25 s with small
and 0.40 of 47.97 s with medium, from the start of encoding through decoder setup
for these greedy searches. Only a fraction of that could be saved. Keeping three more
vectors per position would also mean moving them as the spacing between heads changes.

On the same machine a temporary `brokkr test` compared two growing clips on one
engine, alternating which went first. Each used its own draft and spectrogram.
Each round took npsc-window in sections of up to 10 s, requesting a preview every
320 ms from the start of each section, 78 calls per arm. The two arms differed
only in whether the convolution prefix was enabled. All 468 pairs of reports agreed.

Median totals over three rounds. The convolution times include finding the constant
suffix, matching and saving the prefix when enabled, and adding positions.

| Model | Convolutions without / with (ms) | Whole previews without / with (s) | First attention without (ms) |
|---|---|---|---|
| small | 105.5 / 35.3 | 5.188 / 5.096 | 41.1 |
| medium | 154.4 / 45.4 | 14.172 / 14.008 | 50.1 |

Whole previews took 10 to 117 ms less per round on small and 39 to 164 ms less
on medium. The first attention alone took under 1% of preview time. Only the
old queries against whole unchanged tiles could skip work there. Keeping their
partial sums and softmax state looks too costly for that share.

## Block attention in previews

On plantasjen, 27 December 2026, a temporary engine test under `brokkr test` ran
`Engine::preview` on the four dialect recordings, small and medium q5_0, 12 threads.
It rolled every 8 s, keeping the last text of each completed window. Within each window
it asked at 1 s, every 512 ms thereafter and at the end, with 100 positions of silence.
That gave 136 previews per setting. These are raw greedy texts before the driver's
agreement check. No final search ran.

Blocks started at the window origin. Once the fitted length covered a block, its
lookahead, three guard positions and the silence margin, queries in that block saw
all keys up to the block end plus lookahead in layer one, and up to the block end
in later layers. All other queries saw the whole window. Each position is 20 ms.
The test recomputed every row with these limits to check accuracy before caching.

| Model | Block / lookahead | Prefix errors | Words revised | Last errors | Of those, missing | Common correct | Mean delay, s |
|---|---|---|---|---|---|---|---|
| small | full | 1939 | 277 | 64 | 13 | - | - |
| small | 96 / 0 | 1926 | 229 | 76 | 33 | 33 | 4.44 |
| small | 96 / 48 | 1929 | 284 | 71 | 32 | 36 | 4.59 |
| small | 96 / 96 | 2019 | 315 | 70 | 21 | 38 | 3.87 |
| small | 192 / 48 | 1951 | 289 | 70 | 31 | 41 | 0.40 |
| medium | full | 1783 | 211 | 53 | 15 | - | - |
| medium | 96 / 0 | 1373 | 182 | 84 | 65 | 20 | 15.04 |
| medium | 96 / 48 | 1463 | 299 | 83 | 59 | 24 | 13.27 |
| medium | 96 / 96 | 1451 | 287 | 76 | 52 | 30 | 10.75 |
| medium | 192 / 48 | 1790 | 235 | 74 | 35 | 33 | 6.93 |

Words are lowercase alphanumeric runs, 106 in the answer keys, without spelling
alternatives or ignore rules. Last errors count word edits against the whole key
at each recording's end. Earlier previews use the shortest key prefix giving the
fewest edits. Prefix errors sum both across all updates, so an early error can count
many times and saying less can improve the score. Words revised count the old words
after the common prefix at each change.

For reference words aligned correctly at the end in both runs, delay measures how
much later they first stayed correct through the end with blocks than with full
attention. This uses audio time only. Alignments can shift, especially across
repeated words, and the keys lack word times. Every limit increased both errors
and omissions at the end. Keep full attention. No cache speed was measured.

## Checking a preview after a correction

On plantasjen, Ryzen 5900X, 26 December 2026, 12 threads, q5_0, fitted audio with a margin of 100
positions. A temporary engine test under `brokkr test` took up to 20 seconds each of recordings 06, 07,
20 and 21, in clips of up to 10 seconds. It added one whole second at a time and timed two calls to
`Engine::preview` on the same clip with the same previous draft, alternating which went first. The
second could reuse mel work. One round, 73 calls per arm per model.

| Model | Stop checking at first mismatch or 32 tokens | Resume checking | Mismatches in 65 nonempty drafts | Within first four tokens |
|---|---|---|---|---|
| small | 5.60 s | 5.13 s | 53 | 31 |
| medium | 17.33 s | 15.89 s | 49 | 38 |

All paired transcripts and window reports agreed. Four small drafts and no medium drafts exceeded
32 tokens. No matching prefix exceeded 32. The saving here came from resuming after a correction.

## When a preview draft can follow a cut

On plantasjen, Ryzen 5900X, 27 December 2026, a temporary engine test under `brokkr test`
used the first 28 seconds or less of each of the 22 standard clips, 12 threads, small and
medium q5_0, fitted margin 100. It split previews every 8 seconds, omitting tails shorter
than a second. At each roll it compared the previous preview's raw text tokens with the
first second of the next window. It also compared the concatenated previews with the first
window of a beam 5 final on the whole excerpt, before recovery. Counts sum matching prefix
lengths, starting over at each comparison.

| Model | Across 19 rolls | Across 22 finals | Same finals with timestamps removed |
|---|---|---|---|
| small | 0 of 113 | 0 | 277 of 708 text tokens |
| medium | 1 of 74 | 0 | 267 of 711 text tokens |

Every final began with a timestamp and branched five ways on the first choice. The text
agreement after stripping timestamps cannot save a pass while those paths compete.
An ordinary roll hears different speech. A piece cut can leave the growing preview intact,
though. In that case the driver keeps its clip so the next preview can check the draft
from the same start, even if the driver first has to fill a gap before that window.

## Waiting for agreement in live text

One round on bygg on 22 December 2026, before the 0.1.0 release: nb-whisper-small, `npsc-window`,
6 threads, slowdown 2, two replays per arm. The default waits up to 8 frames (256 ms) before it shows a
correction. Brokkr invocation `425c28f56025465780c3175c402794ed`.

| Measurement | No wait | Default wait |
|---|---|---|
| Words erased | 294 to 328 | 93 to 106 |
| Revisions | 171 to 176 | 60 to 63 |
| Median gap between updates | 77 ms | 242 to 274 ms |
| Median age of the audio on screen | 78 ms | 114 to 121 ms |
| Time to the final text | 1.17 to 1.21 s | 1.18 to 1.20 s |

The final text was the same in all four replays.

## Audio attention kernel

On bygg on 21 December 2026, `attention-audio-small-beam5-f32` with avx2 on one thread, two rounds: 68.7
and 64.5 s at fdfbecc, 62.2 and 62.6 s at 3814a50, with the same output. Brokkr invocation
`3bf6a66d511c480ab431f6d647d8f57f`.

On plantasjen, Ryzen 5900X, 26 December 2026. The vector audio cache now keeps a head's key panels
together and each of its value strips contiguous across time. At 1500 positions, padded to 1504,
small has 105.75 MiB of f32 data and medium 282 MiB. Bf16 halves those sizes. One medium projection
now hands out 384 heads, where it used to build 36,096 borrowed parts every window.

Mean milliseconds per step for cross-attention alone. Native dev builds of `rost-bench kernel` under
`brokkr lock run`, `attention-audio-medium-beam{1,5}-{f32,bf16}`, 12 threads, count 35 per thread,
420 steps per cell, new layout first. Both builds were from the working tree based on a2438a4.
Worker waiting also
changed between builds, so the difference cannot all be attributed to layout. The AVX rows select
the AVX kernels on the Ryzen. They say nothing about Xeon timings.

| Kernels and beams | f32 before | f32 after | bf16 before | bf16 after |
|---|---|---|---|---|
| AVX2, 5 | 7.09 | 6.27 | 3.51 | 2.96 |
| AVX2, 1 | 6.80 | 5.92 | 3.18 | 2.63 |
| AVX, 5 | 7.05 | 6.05 | 3.48 | 2.72 |
| AVX, 1 | 6.94 | 5.90 | 3.09 | 2.69 |

All eight output digests matched across layouts within the same precision and instruction set.
The sums still visit every position in order within each of the same three pieces.

On an earlier build with the new layout, `rost-bench score --clean --live` with both q5_0 models,
beam 5, margin 100 and fallback on, gave the same counts in both precisions on two sets of 22 clips
and the five benchmark clips. On four dialect clips the counts of wrong, missing and invented words
were 28, 5, 3 with f32 and 28, 5, 6 with bf16 for small. For medium they were 25, 7, 4 and 26, 4, 6.
The extra invented words in both models are why f32 stays the default.

## Encoder convolutions

On plantasjen, a Ryzen 5900X, 12 threads, on 26 December 2026. A temporary test run with
`brokkr test` compared two paths in one optimized test build. Both started sums in registers.
One took whole strips through the full window and added positions serially. The other cut strips
at 48 rows, shortened the constant suffix and restored it while adding positions in parallel.
These were synthetic inputs with 80 mel bins and 100 positions of constant silence at the end,
before switching the input and output buffers to aligned storage. Times include test scratch
overwrites. They cover the two convolutions and positions alone.

Milliseconds per pass, median of three rounds of 100 short or 25 long passes.

| State width | Positions | Whole strips | Short strips and shared silence |
|---|---|---|---|
| 768 | 180 | 1.27 | 0.56 |
| 768 | 1372 | 13.92 | 7.31 |
| 1024 | 180 | 1.97 | 0.76 |
| 1024 | 1372 | 19.13 | 11.31 |

For the feed-forward products alone with q5_0 weights, 1372 positions, the same machine and
thread count, three rounds of 50 passes, changing the loops from 448, 464 and 460 positions
to 384, 416 and 572 took the median from 6.00 to 5.93 ms at width 768 and from 10.19 to
10.12 ms at width 1024. The longer interval between cancellation checks in the last loop
was enough reason to keep the nearly equal cuts.

## Encoder products in bands

On plantasjen, a Ryzen 5900X, on 26 December 2026, 12 threads, native code, q5_0 weights, `brokkr bench encode`. Before
3d4025b every product between two attentions was a loop of its own over the whole window. From that commit a thread
takes a band of positions through all of them, and threads without a band help. Seconds for all passes, the median
of three rounds for small and one round for medium. Brokkr invocations `07a31d180b59426288a6b1bcf29796e8` and
`01049261e01b4218a51ffc3b3de3a575`.

| Model and recording | 5600f26 | 3d4025b |
|---|---|---|
| small, `npsc-short` | 47.98 | 46.16 |
| small, `npsc-window` | 30.76 | 29.26 |
| medium, `npsc-short` | 156.42 | 148.44 |
| medium, `npsc-window` | 96.67 | 89.72 |

`brokkr bench transcribe` gave the same text digests at both commits on both recordings with small, with 0.6 and 1.0%
less time in all, one round (`e16af76f8ffc45d4aa2f925cc439b1e1`).

Loops of at most 600 positions, which let a cancel in between, cost about 2% of the encoder on `npsc-window` with small
against one loop for the window, over three rounds. Buffers owned by each thread instead of by the encoder made no
difference beyond the spread between rounds.

## Encoder weight panels on AVX2

On plantasjen (Ryzen 5900X), 12 threads, AVX2 with FMA, release, rustc 1.102.0-nightly
(61893d563), `-Ctarget-cpu=native`, no explicit target features. Temporary tests with
`brokkr test` in the working tree at 1efd470 used the installed nb-whisper q5_0 models and
synthetic mel frames. Each time in ms is the median of three means, reversing the order in
the middle round, one warmup before each mean. Each pair compared the two tiles in one
binary. Every bit of the encoder rows and projected f32 keys and values matched.

The encoder columns end at the last encoder layer. Projection includes the final norm.
A single group covers eight outputs and takes four positions at once. A pair interleaves the
quads of two adjacent groups in scratch and takes two positions, broadcasting each quad once
for both groups. Both expand the same packed weights once per band.

| Model | Positions | Passes per arm per round | Encoder single | Encoder paired | Projection single | Projection paired |
|---|---:|---:|---:|---:|---:|---:|
| small | 192 | 20 | 19.41 | 17.82 | 2.50 | 2.28 |
| small | 672 | 7 | 77.17 | 72.38 | 9.28 | 8.87 |
| small | 1500 | 4 | 205.86 | 207.61 | 19.31 | 20.33 |
| small | 1500 | 16 | 207.80 | 197.76 | 20.09 | 18.62 |
| medium | 192 | 7 | 61.85 | 58.09 | 8.84 | 8.37 |
| medium | 672 | 3 | 236.09 | 222.38 | 31.77 | 29.03 |
| medium | 1500 | 2 | 654.70 | 600.19 | 73.38 | 67.29 |

The short run at 1500 positions with small was inconclusive, so we repeated it with
16 passes per arm, starting with the paired tile. It won all three pairs in that run.

The compiler spilled vectors when it unrolled all eight quads. With the fixed loop the paired
tile took 246 ms for the full small encoder and 766 ms for medium. Hiding the trip count of
the loop over pairs of quads from LLVM let it keep the dots in registers. In a separate trial,
three positions per pair split the six rounds at 1500 positions evenly with two.

In another trial with the original tile, keeping expanded bytes and f32 scales between calls
saved 2 to 4% on medium and under 2% on small at the same three lengths. The trial read
only the expanded copy for the encoder layers and kept the final projection packed.
Replacing the 176-byte groups by 288-byte groups would cost an extra
35.44 MiB for small and 126 MiB for medium. We kept the compact format.

With synthetic inputs to one feed-forward layer at 1500 positions, the existing f32 kernel
took 12.68 ms against 6.47 for single-group q5_0 at width 768 and 22.72 against 11.02 at width 1024.
These are medians of three means of 20 and 12 calls respectively, with weights already in
the requested format. This comparison measures speed only. Float weights bypass activation
quantization and the two benchmark cases generate different weights.

## Encoder attention by head

On plantasjen, a Ryzen 5900X, on 26 December 2026, release build, AVX2 kernels, q5_0 weights. Before, bands
wrote queries, keys and values as rows over all heads, and a loop of its own copied the keys and values for attention, in
chunks of 16 positions with all heads. Now a band writes each head's queries, keys and values where attention reads them,
in tiles of 64 positions, and attention keeps the scores of a tile in registers until they are scaled. Milliseconds for the
encoder alone, without spectrogram and projection for the decoder: the median of 48 to 120 passes for small and 32 for
medium, in four or six rounds that alternated between a build of eac3566 and the same with the change.
Every bit of the rows was the same.

| Model and threads | Positions | Before | After |
|---|---|---|---|
| small, 12 | 319 | 33.4 | 32.1 |
| small, 12 | 1372 | 194.4 | 183.8 |
| small, 6 | 319 | 52.4 | 51.4 |
| small, 6 | 1372 | 326.8 | 307.9 |
| medium, 12 | 319 | 106.6 | 102.7 |
| medium, 12 | 1372 | 601.4 | 569.9 |

Separate trials with the small model at 1372 positions and 6 threads, milliseconds with the spectrogram and the
projection: 361 before, 350 with tiles that the loop still filled, 347 with products that wrote straight into
chunks of 16 positions for each head, and 343 with products that wrote straight into tiles. Vector instructions for turning
the keys around in the loop saved nothing: its time was moving lines between cores. For the Xeon see "Changes measured on the Xeon".

## Waiting for the wake word

On plantasjen, Ryzen 5900X, 26 December 2026, one run of
`brokkr test -p roest-dictation idle_mailbox_sends_at_microphone_speed` with the configured
models. After three seconds of silence, four more seconds at microphone speed took 50 sends to
the driver for 125 frames, 12.5 sends per second. The old relay sent every frame, 31.25 per
second, after a separate send from capture. This counts mailbox sends. The test uses synthetic
frames and measures neither operating system wakeups nor microphone latency.

On plantasjen, a Ryzen 5900X, on 26 December 2026, one thread, native code, `brokkr bench wake`: 400 passes over
the 27 s recording `window`. Milliseconds of processor time per second of audio, the median pass, before and
after the embedding network's sums stayed in registers. Both on 37bfd50, the second with the change
that became 30e3341. One round.

| Part | Before | After |
|---|---|---|
| Spectrogram and embedding | 6.1 | 2.5 |
| One classifier, `hey_jarvis` | 0.14 | 0.13 |

With a fast Fourier transform in place of the matrix in the model file, the spectrogram and embedding take 1.8, the
median of 400 passes, on the same machine and day. One hop took 200 us before and 150 after, timed in one process.

With the classifier's dense weights in panels of 32 outputs, scoring `hey_jarvis` takes 0.11 in place of 0.13. The
spectrogram and embedding cost the same with the check for digital silence as without. 4adf551 against b9bd769, two rounds
on 27 December 2026, every score with the same bits.

Between the first two versions every embedding and score had the same bits. The transform rounds otherwise. Over 155
recordings and test signals, 104 classifiers and 5.9 million scores, all 261 rises across the threshold were the same,
and no score moved by more than 0.0001. The ends of recordings after digital silence, which is how a submit word is
heard again, gave no other answer at half the threshold either.

Before the transform, of the 0.20 ms that an embedding takes after the change, 0.05 is the
spectrogram. With the caches emptied before each stage the two take 0.27 ms. The convolutions alone, over made-up rows:

| Build | Before | After |
|---|---|---|
| native | 0.41 ms | 0.13 ms |
| sandybridge, AVX without FMA | 0.56 ms | 0.16 ms |
| any x86-64, SSE2 | 0.47 ms | 0.23 ms |

## A frame of speech detection

On plantasjen, a Ryzen 5900X, on 26 December 2026, one thread. Microseconds for one frame of 32 ms, the median of 101
batches of 100 frames, before and after Silero got a fast Fourier transform and weights packed for several outputs. Both
in one process, except where marked.

| Build | Before | After |
|---|---|---|
| native | 40 | 17 |
| sandybridge, AVX without FMA | 53 | 20, a draft |
| any x86-64, SSE2 | 60 | 22, a draft |

The drafts had the same transform and layout, and one long sum where there are now blocks of 16 inputs. In the
native draft, of 17 us, about 1.3 were the transform, 5 the first convolution, 5 the products of the recurrent cell
and 2.4 its exp and tanh.

How far the probabilities are from those of the same network in `f64`, with the matrix in the file, over 161188 frames of
recordings and test signals at each level. Version 6.2.1, mean and largest:

| Level | Before | After |
|---|---|---|
| as recorded | 3.2e-8, 4.9e-6 | 3.3e-8, 4.4e-6 |
| 3% | 6.7e-8, 1.3e-5 | 7.8e-8, 6.5e-6 |
| 0.1% | 3.3e-7, 1.2e-5 | 4.8e-7, 1.5e-5 |
| 20 times as loud | 1.1e-7, 5.3e-5 | 9.7e-8, 8.9e-5 |

No frame fell on the other side of 0.5 or 0.35, and no range of speech changed. In versions 5.0, 5.1, 6.0 and 6.3 one
frame of 6.0 and three of 6.3 did, all at 0.1%, and no range.

## Waiting for the final text

On plantasjen, a Ryzen 5900X, on 26 December 2026, 12 threads, without live text, `rost-bench live` at real
speed. From the end of the dictation, which comes 2 s after the last sound, until the final text is there. Before
5600f26 all the silence was transcribed, so the final began at the end. From that commit it begins 0.8 s earlier.
Two passes each.

| Recording and model | 37bfd50 | 5600f26 |
|---|---|---|
| 6 s, small | 0.17 and 0.17 s | 0.00 and 0.00 s |
| 27 s, medium | 2.93 and 2.82 s | 2.07 and 2.02 s |

## Two callers of one engine

On plantasjen, on 26 December 2026, 12 threads, stored weights, beam 5. One thread transcribes `npsc-window`, 25 s. Another
checks the first 1.6 s of `npsc-short` and waits 0.4 s before the next check, or not at all. Medians of the checks that ended
while the long one still ran, in five rounds with pauses and two without, and of the long transcriptions
with the pauses. Before, both took the thread pool whenever the other let go of it. Every text was the same.
These runs preceded the change that excludes time a waiting caller spends answering a cancellation
check from the urgent allowance.

| Model | Check alone | Check before | Urgent check | Urgent check, no pauses | Long alone | Long beside checks before | Long beside urgent checks |
|---|---|---|---|---|---|---|---|
| small | 0.05 s | 0.22 s | 0.06 s | 0.12 s | 0.83 s | 0.93 s | 1.08 s |
| medium | 0.17 s | 0.79 s | 0.18 s | 0.36 s | 2.64 s | 3.14 s | 3.94 s |

The long one takes longer beside urgent checks also because more checks fit in. Checks that are not urgent take 0.26 and
0.96 s, longer than before, since the two now alternate strictly. A transcription that has the engine to itself takes as long as before: 0.839 against 0.844 s
with small and 2.67 against 2.69 with medium, interleaved.

## Waiting in the thread pool

On plantasjen, a Ryzen 5900X, 26 December 2026. An isolated optimized build of the pool from
a2438a4, then with bounded waits, 12 threads. Three repetitions in one process per build.
CPU time sums all threads, in ticks of 10 ms from `/proc/self/stat`.

| Work | Before | Bounded waits |
|---|---|---|
| Owner sleeps 200 ms between two phases, CPU seconds | 2.20 to 2.21 | 0 to 0.01 |
| 100 regions of one phase, 3 ms asleep after each, CPU seconds | 2.21 | 0.28 to 0.30 |
| 100000 consecutive phases in one region, elapsed ms | 68 to 69 | 62 to 63 |

Each phase gave each thread its index to pass to `black_box`. This measures polling and
coordination alone. The short phases give no estimate of transcription speed or the cost
of waking workers between real decoder steps.

### Waking after a gap

27 December 2026, plantasjen. A temporary test through `brokkr test` timed one region
of one phase on 12 threads, with one index per thread passed to `black_box`. Time from
entry to return includes waking, scheduling and joining. The caller slept before each
region. Two sets of 500 samples per cell, in the order 250, 2000, 2000, 250 us of idle
wait. The hard spin stayed at 50 us. Times in us, rounded to the nearest us.

| Other busy threads | Requested sleep, us | Idle wait, us | Median | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| 0 | 400 | 250 | 8, 8 | 13, 13 | 22, 27 |
| 0 | 400 | 2000 | 2, 2 | 3, 3 | 5, 14 |
| 6 | 400 | 250 | 11, 10 | 189, 249 | 273, 356 |
| 6 | 400 | 2000 | 2, 2 | 10, 3 | 346, 10 |
| 6 | 3000 | 250 | 16, 13 | 438, 269 | 4773, 421 |
| 6 | 3000 | 2000 | 13, 13 | 241, 253 | 628, 471 |

The shorter wait costs a wake at 400 us. At 3 ms both waits allow sleep and
the tail varies widely. The frequency of such gaps in speech determines how
much the saved CPU time costs in latency.

### Placement and team size

27 December 2026, plantasjen, Ryzen 5900X, two groups of six physical cores.
A temporary test through `brokkr test` on the working tree at 06daecb timed
`Lender::run_bands` and `Lender::region` from entry to return. The engine had
12 threads throughout. The caller could run anywhere.

- Grouped workers had the affinity of their L3 group, five workers on CPUs
  0-5 and 12-17, six on 6-11 and 18-23. The test used Linux `taskset` at startup.
- With a representative, one worker in the second group waited for the other
  five in that group and reported their failures along with its own. The caller
  waited for that worker and all five in the first group.
- With local help first, workers scanned the boards of their own group before
  scanning all boards. The caller kept its usual search order.
- With six in a region, only workers 0 to 4 could join a region. They and the
  caller split every phase. All workers could still join ordinary loops and bands.

For each q5_0 model and beam width, warm up once, then transcribe four
three-second tones, sample `0.1 * sin(0.075 * n + k)` for sample index n and
k from 1 through 4. Fixed 180 positions, Norwegian, untimed, at most 12 tokens,
fallback off. The transcripts agreed across schedules for each input.
Three rounds, reversing the order in the second. Times in ms, median of the
three totals with the range in parentheses. Bands sum both beam widths.
Regions include both layers and scoring. These are parts of synthetic runs,
so they cannot establish latency on speech.

| Model | Schedule | Bands | Greedy regions | Beam 5 regions |
|---|---|---:|---:|---:|
| small | Unbound | 117 (113-120) | 82 (79-90) | 101 (97-106) |
| small | Grouped | 114 (113-118) | 77 (77-79) | 95 (94-107) |
| small | Grouped, representative | 114 (113-118) | 76 (73-77) | 93 (90-110) |
| small | Grouped, local help first | 113 (112-114) | 79 (78-79) | 96 (94-103) |
| small | Grouped, six in regions | 118 (117-119) | 93 (86-101) | 109 (108-109) |
| small | Unbound, six in regions | 125 (123-128) | 85 (82-87) | 109 (108-121) |
| medium | Unbound | 391 (376-431) | 330 (328-366) | 405 (388-440) |
| medium | Grouped | 406 (391-437) | 339 (335-350) | 395 (394-481) |
| medium | Grouped, representative | 382 (381-384) | 324 (322-332) | 387 (372-404) |
| medium | Grouped, local help first | 380 (375-391) | 324 (323-325) | 407 (396-420) |
| medium | Grouped, six in regions | 381 (381-401) | 359 (357-394) | 407 (400-408) |
| medium | Unbound, six in regions | 403 (396-439) | 361 (352-370) | 422 (419-439) |

Six threads took longer at the median for both beam widths on both models,
with and without placement. The representative improved some grouped medians,
but band times moved too, even though bands never used the representative.
No consistent gain from searching local boards first stood clear of that spread.

## Short spectrogram updates

26 December 2026, plantasjen, Ryzen 5900X, 12 threads. A temporary test through `brokkr test` compared
the mel code at 47319a2 with the working tree. Synthetic noise, seed 1, 80 filters of weight 0.2 within
two frequency bins of twice the filter index, zero elsewhere. Median microseconds per call, one run
before and the range of three run medians after. A repeat reads the same prefix again, 2400 samples
short of the stated length, so only the edge needs a transform.

| Request | Calls per run | Before | After |
|---|---:|---:|---:|
| Repeat near 10 s | 500 | 25.8 | 17.0 to 17.1 |
| Repeat near 28 s | 500 | 44.5 | 34.4 to 38.2 |
| Fresh 2400 samples, 17 frames, after the shorter repeat | 500 | 49.7 | 39.1 to 40.9 |
| Fresh 10 s | 80 | 328 | 275 to 363 |
| Fresh 28 s | 80 | 768 | 722 to 788 |

The short calls gained from keeping the Fourier coefficients and filter spans and running up to two
tasks inline. Workers also find each frame's peak and the caller checks for cancellation more often.
The spread leaves the cost of full pieces uncertain. These times exclude the encoder and decoder.

## Growing clips and piece boundaries

27 December 2026, plantasjen, Ryzen 5900X. Temporary tests through `brokkr test`, working
tree before and after each change. These times exclude both neural networks.

- Repeating a 28 s spectrogram section, including the padded edge, took 36.8 to 37.1 us
  before and 26.2 to 28.0 us scaling the cached rows as they were copied. Three means of
  1000 calls, one thread, noise with seed 1, 80 filters with unit weights at twice the
  filter index and the next frequency, zero elsewhere. A separate copy to a 3000-frame
  input took 16 to 20 us. Results at 8 s were inconclusive.
- A scripted preview worker took a job every 4, 8 or 16 detector frames, finishing the
  previous job then. Speech lengths from 40 to 840 frames in steps of 8. An abrupt end
  needed a longer clip while a job held the old one 29, 30 and 32 times respectively
  in 101 recordings. Ending after another 62 silent frames never did. These counts
  describe the schedules, not how often speakers stop that way.
- Pushing 875 frames into a recording with sample capacity reserved, asking for both
  possible cuts and ends with submit enabled after each frame and refreshing a rolling
  preview every eighth frame. Median of three means of 500 pieces in us, before and
  after tracking pauses incrementally. Continuous speech 138 to 32, with 15 quiet
  frames at the start of every 90 frames 132 to 32, all quiet 760 to 32. Scores 0.9
  and 0.0. No detector, decoding or text handling in the loop.

## Against whisper.cpp

On the Xeon at commit 3ab9691, 50 passes of small on `npsc-window` took about 145 s with our engine and about
700 s with whisper.cpp.
