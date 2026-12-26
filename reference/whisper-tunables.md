# Whisper quality and execution limits

Both short-tail planning and recovery choose the quietest qualifying 200 ms
in their search range, earliest on ties. A quieter centre that fails the
activity check on either side leaves other centres eligible.

Paths in the table are relative to `crates/roest-whisper/src`.

| Setting | Default or limit | Source |
|---|---|---|
| Fallback quality thresholds | Average log probability -1.0, no-speech probability 0.6, tail entropy 2.4 nats | `options.rs` and `options/thresholds.rs`, `Thresholds::default` |
| Fallback temperatures | 0.2, 0.4, 0.6, 0.8, 1.0 | `options.rs`, `DEFAULT_FALLBACK_TEMPERATURES` |
| Beam width and fallback batch | 8 each, independent of each other: a wider beam never starts more retries together. Longer temperature ladders span multiple batches | `options.rs`, `BeamWidth::MAX` and `FALLBACK_BATCH_CAP` |
| Memory for a model's weights | 8 GiB on 64-bit systems, just under 2 GiB on 32-bit ones, checked against the sizes in the header. Counted as if every weight were expanded to `f32`, whatever the file or `WeightFormat` says, plus what packing the largest stack needs | `loader/plan.rs`, `LIMIT` |
| Kernel schedule | Blocks, tiles and tasks that can change without changing a bit of any result | `kernels/schedule.rs`, `Schedule::DEFAULT` |
| Attention rounding | Position tiles of 64 in a window, and three pieces beyond 256 positions of text. These are part of how a result is rounded | `kernels/attention/encoder.rs`, `POSITIONS`, and `kernels/attention/decoder.rs`, `PIECES` and `WHOLE` |
| Search repetition | Last 32 tokens, repeated phrases up to 8 tokens | `decoding/search.rs`, `TAIL` and `LONGEST_PHRASE` |
| Latest first timestamp | 50 encoder positions (1 s) only if the first generated token is a timestamp | `token_model/scoring/rules.rs`, `LATEST_FIRST` |
| Minimum remainder | Stop when the clip has 10 frames or fewer left. A fixed context can decode as few as two frames while more remain | `token_model/window.rs`, `TOO_SHORT` |
| Draft verification | Up to 32 candidate tokens per pass | `decoding/draft.rs`, `DRAFT_TOKENS` |
| Omission recovery | Enabled by default. The selection constants and their rationale are in [Omissions](whisper-omissions.md) | `options.rs`, `Timing::Recover`, and `engine/recovery.rs` |
| Short last window | With `Timing::Recover` and no fixed context, a window that would leave 11 to 99 frames ends at a pause 20 to 26 s in, if there is one. See [Omissions](whisper-omissions.md) | `engine/windows.rs`, `TailPolicy`, and `engine/pause.rs` |
| Mel scheduling | 16 frames per task, 3000 per batch | `mel.rs`, `TASK_FRAMES` and `BATCH_FRAMES` |
| Pool waits | 2 ms idle spin before sleep, 50 us before yielding or waiting on a condition variable, 4096 spins before yielding to a peer within a region | `pool.rs`, `SPIN` and `SPIN_HARD`, and `pool/region.rs`, `YIELD_AFTER_SPINS` |

The engine prepares a plan for one model in `decoding/plan.rs`. It
reserves enough rows for the wider of the initial beam and the fallback
batch. The last cached token still predicts one output token. If that
output reaches the model and caller limits together, the report gives
the model context limit. A draft only needs scores up to this output.

The search checks for periodic tokens to stop decoding early. Recovery looks
for any two disjoint copies of an eight-word passage before accepting a
replacement. The app's final text filter collapses consecutive runs of three
or more identical groups of three to ten whitespace-delimited words. Those
checks operate at different stages and count different units. The app and
recovery share `transcript::fits_speech_rate`, with a ceiling of 20
alphanumeric characters per second of audio (`MAX_LETTERS_PER_SECOND` in
`lib.rs`).
