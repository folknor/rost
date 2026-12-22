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

## Against whisper.cpp

On the Xeon at commit 3ab9691, 50 passes of small on `npsc-window` took about 145 s with our engine and about
700 s with whisper.cpp.
