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

## Waiting for the wake word

On plantasjen, a Ryzen 5900X, on 26 December 2026, one thread, native code, `brokkr bench wake`: 400 passes over
the 27 s recording `window`. Milliseconds of processor time per second of audio, the median pass, before and
after the embedding network's sums stayed in registers. Both on 37bfd50, the second with the change
that became 30e3341. One round.

| Part | Before | After |
|---|---|---|
| Spectrogram and embedding | 6.1 | 2.5 |
| One classifier, `hey_jarvis` | 0.14 | 0.13 |

Every embedding and score had the same bits. Of the 0.20 ms that an embedding takes after the change, 0.05 is the
spectrogram. With the caches emptied before each stage the two take 0.27 ms. The convolutions alone, over made-up rows:

| Build | Before | After |
|---|---|---|
| native | 0.41 ms | 0.13 ms |
| sandybridge, AVX without FMA | 0.56 ms | 0.16 ms |
| any x86-64, SSE2 | 0.47 ms | 0.23 ms |

## Waiting for the final text

On plantasjen, a Ryzen 5900X, on 26 December 2026, 12 threads, without live text, `rost-bench live` at real
speed. From the end of the dictation, which comes 2 s after the last sound, until the final text is there. Before
5600f26 all the silence was transcribed, so the final began at the end. From that commit it begins 0.8 s earlier.
Two passes each.

| Recording and model | 37bfd50 | 5600f26 |
|---|---|---|
| 6 s, small | 0.17 and 0.17 s | 0.00 and 0.00 s |
| 27 s, medium | 2.93 and 2.82 s | 2.07 and 2.02 s |

## Against whisper.cpp

On the Xeon at commit 3ab9691, 50 passes of small on `npsc-window` took about 145 s with our engine and about
700 s with whisper.cpp.
