# Whisper quality and execution limits

Both short-tail planning and recovery choose the quietest qualifying 200 ms
in their search range, earliest on ties. A quieter centre that fails the
activity check on either side leaves other centres eligible.

## Constants

A test that `brokkr check` runs compares every row with the code, so a value is
given exactly as the code writes it. It does not see the numbers elsewhere on
this page. `DEFAULT.x` is the field `x` of the constant `DEFAULT`. Sources are
relative to `crates/`. A new constant has to be added by hand.

| Constant | Value | Source | What it sets |
|---|---|---|---|
| `SAMPLE_RATE` | `16_000` | `roest-whisper/src/lib.rs` | Samples per second of the input |
| `SAMPLES_PER_FRAME` | `160` | `roest-whisper/src/lib.rs` | Samples per mel frame, 10 ms |
| `FRAMES_PER_POSITION` | `2` | `roest-whisper/src/lib.rs` | Mel frames per encoder position |
| `WINDOW_POSITIONS` | `Positions::covering(Frames::from_secs(30))` | `roest-whisper/src/lib.rs` | The full window |
| `MAX_LETTERS_PER_SECOND` | `20` | `roest-whisper/src/lib.rs` | Alphanumeric characters per second of audio that count as plausible speech |
| `DEFAULT_AVG_LOGPROB` | `-1.0` | `roest-whisper/src/options.rs` | Fallback below this average log probability |
| `DEFAULT_NO_SPEECH_PROB` | `0.6` | `roest-whisper/src/options.rs` | Above this no-speech probability, a low average alone causes no fallback |
| `DEFAULT_ENTROPY` | `2.4` | `roest-whisper/src/options.rs` | Entropy of the tail in nats, below which a text is a loop |
| `DEFAULT_FALLBACK_TEMPERATURES` | `[0.2, 0.4, 0.6, 0.8, 1.0]` | `roest-whisper/src/options.rs` | Temperatures of the retries, in order |
| `FALLBACK_BATCH_CAP` | `8` | `roest-whisper/src/options.rs` | Retries decoded together. A longer ladder takes several batches |
| `MAX` | `Self(8)` | `roest-whisper/src/options.rs` | Widest beam. A wider beam never starts more retries together |
| `LIMIT` | `if usize::BITS >= 64 { 8_u64 << 30 } else { (1_u64 << (usize::BITS - 1)) - 1 }` | `roest-whisper/src/loader/plan.rs` | Bytes for a model's weights, checked against the sizes in the header. Counted as if every weight were expanded to `f32`, whatever the file or `WeightFormat` says, plus what packing the largest stack needs |
| `VERSION_FACTOR` | `1000` | `roest-whisper/src/loader/file.rs` | Splits the header's type number into quantization version and type |
| `QUANTIZATION_VERSION` | `2` | `roest-whisper/src/loader/file.rs` | The only version of q5_0 that loads |
| `LONGEST_PIECE` | `1024` | `roest-whisper/src/loader/file.rs` | Bytes in a vocabulary piece |
| `LONGEST_NAME` | `256` | `roest-whisper/src/loader/file.rs` | Bytes in a tensor name |
| `FFT_SIZE` | `400` | `roest-whisper/src/mel.rs` | Samples that one mel frame sees |
| `ENERGY_FLOOR` | `1e-10` | `roest-whisper/src/mel.rs` | Least energy the logarithm sees |
| `RANGE` | `8.0` | `roest-whisper/src/mel.rs` | Powers of ten kept below the loudest point |
| `TASK_FRAMES` | `16` | `roest-whisper/src/mel.rs` | Mel frames per task. Up to two tasks run on the caller alone |
| `BATCH_FRAMES` | `1024` | `roest-whisper/src/mel.rs` | Mel frames computed or scaled between two cancellation checks |
| `BLOCK` | `32` | `roest-whisper/src/kernels/q5_0.rs` | Weights in a q5_0 block |
| `DEFAULT.encoder_rows` | `48` | `roest-whisper/src/kernels/schedule.rs` | Rows per input slice in encoder and wide decoder products. Also the most output rows in a task writing a float product to rows, including each convolution |
| `DEFAULT.linear_rows` | `48` | `roest-whisper/src/kernels/schedule.rs` | Row limit for standalone linear blocks, including scalar vocabulary scoring |
| `DEFAULT.encoder_blocks` | `16` | `roest-whisper/src/kernels/schedule.rs` | q5_0 blocks at a time in encoder and wide decoder strips |
| `DEFAULT.decoder_blocks` | `32` | `roest-whisper/src/kernels/schedule.rs` | q5_0 blocks at a time in direct decoder and vocabulary products |
| `DEFAULT.float_depth` | `256` | `roest-whisper/src/kernels/schedule.rs` | Columns of a float panel |
| `DEFAULT.window_queries` | `24` | `roest-whisper/src/kernels/schedule.rs` | Queries in a tile of encoder attention. Taking 96 of them, 24 at a time, through each tile of keys and values before the next one saved at most 0.7% of the encoder on a Ryzen 5900X |
| `DEFAULT.decoder_queries` | `24` | `roest-whisper/src/kernels/schedule.rs` | Queries in a tile of decoder attention |
| `DEFAULT.value_positions` | `4 * LINE` | `roest-whisper/src/kernels/schedule.rs` | Text positions visited for all queries before moving on. Audio reads each value strip through the whole piece |
| `DEFAULT.product_rows` | `12` | `roest-whisper/src/kernels/schedule.rs` | Most rows using direct products in a decoder layer. Also the most positions per task adding positional embeddings |
| `DEFAULT.row_step` | `4` | `roest-whisper/src/kernels/schedule.rs` | Row increment for standalone linear blocks and positional embedding tasks |
| `DEFAULT.norm_rows` | `4` | `roest-whisper/src/kernels/schedule.rs` | Rows per normalization task |
| `DEFAULT.norm_serial` | `12` | `roest-whisper/src/kernels/schedule.rs` | Most rows that one thread normalizes alone |
| `DEFAULT.scalar_outputs` | `256` | `roest-whisper/src/kernels/schedule.rs` | Outputs at a time in the scalar kernels |
| `DEFAULT.ranges_per_thread` | `4` | `roest-whisper/src/kernels/schedule.rs` | Ranges per thread where workers take tasks dynamically |
| `DEFAULT.audio_columns` | `256` | `roest-whisper/src/kernels/schedule.rs` | Columns of audio keys per thread, and as many of values, projected between two cancellation checks. At least one head per thread. Sets the size of a loop, not which thread does how much |
| `DEFAULT.band_rows` | `32` | `roest-whisper/src/kernels/schedule.rs` | Fewest encoder positions in a band, unless the loop has fewer. Bands meet at multiples of 16 positions, so that no two threads write one line of keys. Each band reads and unpacks all weights of its products |
| `DEFAULT.loop_rows` | `592` | `roest-whisper/src/kernels/schedule.rs` | Most encoder positions that go through the products between two attentions before the next cancellation check, just under 12 seconds |
| `DEFAULT.region_rows` | `256` | `roest-whisper/src/kernels/schedule.rs` | Decoder rows times layers between two cancellation checks. At least one layer |
| `POSITIONS` | `64` | `roest-whisper/src/kernels/attention/encoder.rs` | Positions per tile in a window. Part of how a result is rounded |
| `PIECES` | `3` | `roest-whisper/src/kernels/attention/decoder.rs` | Pieces of a text or audio window longer than `WHOLE`. Part of how a result is rounded |
| `WHOLE` | `256` | `roest-whisper/src/kernels/attention/decoder.rs` | Positions of text or audio that are not divided. Part of how a result is rounded |
| `SPIN` | `Duration::from_micros(250)` | `roest-whisper/src/pool/loan.rs` | Idle time before a worker sleeps between loops or regions |
| `SPIN_HARD` | `Duration::from_micros(50)` | `roest-whisper/src/pool/loan.rs` | Spinning before yielding or waiting on a condition variable |
| `PARK_AFTER_SPINS` | `4096` | `roest-whisper/src/pool/loan.rs` | Spins before sleeping on a phase start, a worker's acknowledgment or a search for a band to help |
| `ALLOWANCE` | `Duration::from_secs(1)` | `roest-whisper/src/engine/turns.rs` | How long urgent work can compute ahead of the normal work that waits, before they share equally |
| `GRACE` | `Duration::from_millis(1)` | `roest-whisper/src/engine/turns.rs` | How long normal work holds back while the caller of the last urgent stretch is asked |
| `POLL` | `Duration::from_millis(10)` | `roest-whisper/src/engine/turns.rs` | How often a transcription that waits for its turn asks its caller whether to stop |
| `TAIL` | `32` | `roest-whisper/src/decoding/search.rs` | Last tokens searched for repetition |
| `LONGEST_PHRASE` | `8` | `roest-whisper/src/decoding/search.rs` | Longest repeated phrase in tokens that stops a text |
| `DRAFT_TOKENS` | `32` | `roest-whisper/src/decoding/draft.rs` | Candidate tokens verified per pass |
| `RESTART` | `4` | `roest-whisper/src/decoding/draft.rs` | Candidate tokens after a correction or realignment. Double on agreement up to `DRAFT_TOKENS` |
| `WORDS` | `256` | `roest-whisper/src/token_model/scoring/units.rs` | Vocabulary scores that are summed as one unit, before the last |
| `LATEST_FIRST` | `Positions::covering(Frames::from_secs(1))` | `roest-whisper/src/token_model/scoring/rules.rs` | Latest first timestamp, only if the first generated token is a timestamp |
| `TOO_SHORT` | `Frames::new(10)` | `roest-whisper/src/token_model/window.rs` | Stop when no more than this is left of the clip. A fixed context can decode as few as two frames while more remain |
| `DEFAULT.below` | `Frames::from_secs(1)` | `roest-whisper/src/engine/windows.rs` | A last window shorter than this is avoided |
| `PAUSE_HALF_WIDTH` | `FRAMES_PER_SECOND / 10` | `roest-whisper/src/engine/pause.rs` | Half of the pause looked for, in frames: 100 ms |
| `MIN_ACTIVITY_CONTRAST` | `16.0` | `roest-whisper/src/engine/pause.rs` | Ratio of loud to quiet power above which sound counts as activity |
| `MAX_ACTIVITY_ATTENUATION` | `100.0` | `roest-whisper/src/engine/pause.rs` | How many times weaker than the loud frames of the whole stretch activity can be, in power |
| `MIN_PAUSE_ATTENUATION` | `10.0` | `roest-whisper/src/engine/pause.rs` | How many times weaker than the loud frames a pause must be, in power: 10 dB |
| `GAP` | `Frames::from_secs(3)` | `roest-whisper/src/engine/recovery.rs` | Sound after the last words that suggests missed speech |
| `SHORTEST_WINDOW` | `Frames::from_secs(9)` | `roest-whisper/src/engine/recovery.rs` | Shortest window that is tried again |
| `TIMING_SLACK` | `Frames::from_secs(1)` | `roest-whisper/src/engine/recovery.rs` | Distance from the last words at which activity counts |
| `MIN_LOGPROB` | `-0.5` | `roest-whisper/src/engine/recovery.rs` | Least average log probability of the last segment of each half |
| `MIN_ADDED_WORDS` | `3` | `roest-whisper/src/engine/recovery.rs` | Words a replacement must add |
| `MAX_MISSING_WORDS` | `2` | `roest-whisper/src/engine/recovery.rs` | Old words a replacement may lose. It must also keep at least half of them |
| `REPEATED_WORD_SPAN` | `8` | `roest-whisper/src/engine/recovery.rs` | Words in a passage whose repetition refuses a replacement |

## Rules

Paths in the rest of this page are relative to `crates/roest-whisper/src`.

The kernel schedule can change without changing a bit of any result. The
attention constants marked as part of the rounding cannot. Neither can
`WORDS`: the total that scores are held against is a sum over units of the
vocabulary, each with a maximum of its own, so that no result depends on which
thread had which units. That goes for every text and for the probability of
silence. What a temperature draws from is a softmax over the whole row.
The last unit has all timestamps and is never cut, since rounding could turn
around whether a word or a timestamp follows. `pool/loan.rs` checks the clock
after batches of 32 spins during idle waiting.

The caller's cancellation check runs only while its thread holds no pool and
no lock of the engine, so it can use the engine or wait for a thread that does.
`cancel.rs` panics rather than ask while a pool is held. It cannot see the locks,
so whoever takes one has to let go before the next check. A loop of the pool or a
decoder region that has begun therefore always runs to its end. The encoder checks
before each convolution, before each attention, and before each loop of at most
`loop_rows` positions through the products that lead to the first attention or follow one. Between two attentions those have at most a
fifth more multiplications than the expansion of a full window.
In the projection for the decoder it checks between groups of heads. A decoder pass checks before each group
of layers and before it scores.

The checks are also where the callers of one engine take turns (`engine/turns.rs`). One
of them computes at a time, from one check to the next. Urgent runs go first, then who has
waited longest. Whoever waits for a turn asks its caller every `POLL`, so others
on the engine hardly delay a stop. Urgent work can be ahead by `ALLOWANCE`, counted in
time that it had the engine while a normal run waited, and normal work pays that back
by computing. After that each gets half. So single checks have the engine to themselves,
and a transcription still ends under checks that never pause. A turn is given up before
the caller is asked, whose answer may wait for another run. That is why a
normal run holds back for `GRACE` after an urgent stretch and no longer.
Order changes no result.

Omission recovery is enabled by default (`Timing::Recover` in `options.rs`).
The rationale of its constants is in [Omissions](whisper-omissions.md). With
`Timing::Recover` and no fixed context, a window that would leave 11 to 99
frames ends at a pause 20 to 26 s in, if there is one (`engine/windows.rs`).

The engine prepares a plan for one model in `decoding/plan.rs`. It
reserves enough rows for the wider of the initial beam and the fallback
batch. The last cached token still predicts one output token. If that
output reaches the model and caller limits together, the report gives
the model context limit. A draft only needs scores up to this output.

The search checks for periodic tokens to stop decoding early. Recovery looks
for any two disjoint copies of a passage before accepting a replacement. The
app's final text filter collapses consecutive runs of identical groups of
whitespace-delimited words. Those checks operate at different stages and count
different units. The app and recovery share `transcript::fits_speech_rate`.

`decoding/search.rs` orders beam extensions by descending cumulative log
probability. Completed candidates prefer a non-loop, then higher mean log
probability for word-bearing text or total log probability otherwise. The
first equal candidate wins.

`decoding/batch.rs` assigns retries by ladder index. `Random::for_attempt` in
`decoding/search.rs` starts SplitMix64 at seed zero and skips one full text
context of draws per preceding index. Changing batch boundaries preserves each
retry's stream.
Within a batch, retries with the same parent row and token share one
decoder row. The search masks and weighs it once per step. Each attempt
still draws at its own temperature and keeps its own score and stopping
state. Sharing a row never opens a place for another temperature.

## Execution choices

`engine.rs` exposes five load settings through `EngineOptions`.

| Choice | Default and alternatives |
|---|---|
| Kernel level | Highest supported of scalar, AVX (also SSSE3 and SSE4.1) and AVX2 (also FMA). An unsupported explicit level fails at load. See `cpu.rs`. |
| Threads | One per physical core when known, otherwise one per logical CPU, including the caller. Linux respects affinity and available parallelism. |
| Encoder and decoder weights | Choose independently in `loader.rs`. Stored format widens f16. Expanding to f32 also bypasses q5_0 activation quantization and can change the result. |
| Cross-attention cache | `kernels/key_values/audio.rs` defaults to f32. Vector kernels keep each head's keys and each value strip contiguous in time. Bf16 halves their storage but added invented words on dialect clips. Scalar kernels round too and still store f32. |
