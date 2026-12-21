# To do

## Measurements not run yet

They compare the code before the cleanup, fdfbecc, with the code after it, 2d6a8b9. Each takes the
brokkr lock, so the user decides when they run. Times are for bygg, without builds.

- Encoder kernels, about 4 minutes each:
  `brokkr bench --rounds 2 --commit fdfbecc --commit 2d6a8b9 kernel --kernel attention-encoder --isa avx2`,
  and the same with `--kernel expand-q5_0`.
- Score the local recordings with both versions. `.plans/score/score.py convert` has made copies
  that the scorer accepts, and `score.py compare OLD NEW` compares two saved outputs without
  printing text. Time not known.
- Changes to the kernels from the rest of the notes: a before and after run of each kernel changed.

`transcribe`, `encode` and `live` cannot run at fdfbecc, whose reports have an older schema.

## Audio attention regression resolved at 3814a50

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
- `logits-q5_0` and `attention-text-long` did not become slower beyond noise. How much this costs in a
  whole transcription has not been measured.

### What changed at 7adee00 on a Ryzen 5900X

In `kernels/key_values.rs`, `Shape` went from storing the lane count as a `usize` to deriving
it from `Layout`. That changed register allocation inside `decoder::attention::avx2`. In the
five-query F32 key product (`float_tile` with T = 5), the loop over two key columns grew from
42 to 52 instructions. It loads the same query row stride from the stack ten times per trip.
Callgrind counted 252,672 trips in seven single-layer steps. The extra loads account for
2,526,720 of the 2,713,536 extra instructions in that function. The FMA count stayed the same.

Local probe with rustc 1.102.0-nightly (61893d563), `-O -Zthreads=8 -Ctarget-cpu=native`.
Used the benchmark's seeds, shape and AVX2 path with one layer to keep the cache on chip.
Medians of five rounds on one pinned core, 900 steps per round after five warmups. All output
checksums matched.

| Build | Microseconds per step |
|---|---:|
| fdfbecc | 295 |
| fdfbecc with a panel flag in place of the lane count | 304 |
| 7adee00 | 302 |
| 7adee00 with the lane count restored | 293 |
| 7adee00 with only the compiled loop changed to load the stride once before it | 296 |
| 2324c7c | 299 |

The 12-layer case reads about 111 MB per step and showed no clear separation here. The
repeated loads were already gone at b729b3c on this CPU. Adding a stored lane count to
2324c7c gave 305 us, so carrying that change forward is unwarranted.

The local compiler targeting `znver5` did not reproduce the ten loads in the F32 loop at
7adee00.

### Packed queries at 6c839ee

For five queries of width 64 and more than one key panel, pack the queries once per piece
and use a single five-row tile per panel. Both native and znver5 builds now use fixed offsets
for all five rows. On the 5900X the same local probe against 2324c7c gave 302 to 289 us for
one layer (750 steps per round) and 8381 to 8228 us for twelve (60 steps per round). These
are medians of five rounds with matching output checksums.

On bygg the median was 71.301 s against 68.419 s for fdfbecc, still 4.2% slower.
Both rounds matched the baseline checksum. See invocation 3b5c33484fb14d28a8892dde535f2166.

### Contiguous value strips

On bygg, sampling the saved binaries with perf on core 13 for 400 steps each put most of the
extra cycles in the weighted value sum. At fdfbecc and 7adee00 the five-query inner loop there
has the same instructions. Moving the code by multiples of 16 bytes in a separate probe of
6c839ee did not explain the gap. The exact reason for the historical change is still open.

For a head of width 64 the sum used to read a 64-byte line every 256 bytes, four passes
over the same F32 panel. Grouping each strip across positions makes those reads contiguous.
The layout is shared with text and encoder attention and with BF16.

Short standalone AVX2 probes on bygg, one thread pinned to core 13, 12 layers, 200 steps per
round after five warmups, three rounds. Median us per step for the five-beam F32 case:

| fdfbecc | 6c839ee | Contiguous strips |
|---|---|---|
| 3594 | 3506 | 3140 |

All three checksums matched. These probes were linked separately from rost-bench and did
not reproduce the historical ranking.

### Full comparison on bygg

Invocation `3bf6a66d511c480ab431f6d647d8f57f`, same one-thread AVX2 workload, in seconds:

| Commit | Round 1 | Round 2 | Median |
|---|---:|---:|---:|
| fdfbecc | 68.668 | 64.497 | 66.582 |
| 3814a50 | 62.200 | 62.616 | 62.408 |

3814a50 won both rounds and reduced median time by 4.174 s (6.3%). All four checksums
were `01e0c323f16d816c`. This closes the five-beam F32 kernel regression.
