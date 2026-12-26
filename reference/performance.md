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

## Speed on the Xeon E5-1650

One round on 21 December 2026 at commit 07d88d9: q5_0 models, 6 threads, beam 5, the 27 s recording
`window`.

| Model | Seconds a pass |
|---|---|
| small | 3.17 |
| medium | 9.6 |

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
the keys around in the loop saved nothing: its time was moving lines between cores. Not measured on the Xeon.

## Waiting for the wake word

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

## Against whisper.cpp

On the Xeon at commit 3ab9691, 50 passes of small on `npsc-window` took about 145 s with our engine and about
700 s with whisper.cpp.
