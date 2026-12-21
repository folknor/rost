# To do

## Measurements not run yet

They compare the code before the cleanup, fdfbecc, with the code after it, 2d6a8b9. Each takes the
brokkr lock, so the user decides when they run. Times are for bygg, without builds.

- Encoder kernels, about 4 minutes each:
  `brokkr bench --rounds 2 --commit fdfbecc --commit 2d6a8b9 kernel --kernel attention-encoder --isa avx2`,
  and the same with `--kernel expand-q5_0`.
- Audio attention, about 5 minutes, once a fix for its slowdown exists: the same command with
  `--kernel attention-audio-small-beam5-f32`, the commit of the fix in place of 2d6a8b9. See below.
- Score the local recordings with both versions. `.plans/score/score.py convert` has made copies
  that the scorer accepts, and `score.py compare OLD NEW` compares two saved outputs without
  printing text. Time not known.
- Changes to the kernels from the rest of the notes: a before and after run of each kernel changed.

`transcribe`, `encode` and `live` cannot run at fdfbecc, whose reports have an older schema.

## Audio attention became slower in the cleanup

`attention-audio-small-beam5-f32`, avx2, one thread, on bygg, in seconds for each of two rounds:

| Commit | Round 1 | Round 2 |
|---|---|---|
| fdfbecc, before the cleanup | 67 | 67 |
| 7adee00 | 72 | 71 |
| b729b3c | 71 | 71 |
| 9336b23 | 74 | 74 |
| 818ac0e | 72 | 72 |

The output is the same at every commit. `brokkr results --invocation bda2024fbdc041bebdfe4d8aa7567d53`
has the runs. Other work was running on the machine, but the rounds agree.

- Most of it, 4 to 5 seconds, came between fdfbecc and 7adee00. Of the commits in between, only
  7adee00 changed `roest-whisper`. 9336b23 added about 3 more, and 818ac0e took back about 2.
- The cause is not known. The parts of 7adee00 read so far (attention, cache, dispatch and SIMD
  tokens) leave the arithmetic of the inner loops alone. That could mean the compiler now inlines or
  arranges the loops differently, but nobody has checked the generated code.
- `logits-q5_0` and `attention-text-long` did not become slower beyond noise. How much this costs in a
  whole transcription has not been measured.
