# Dictation and wake tunables

The program's sources are in `crates/roest-dictation/src/`, written `cli/` below.

| Area | Where to look |
| --- | --- |
| Dictation endpoint | `roest::vad::EndpointOptions::default()` sets the dictation defaults, including the 300-second cap. The `[vad]` table in `config.toml` can override speech threshold, trailing silence, minimum speech and time to first speech. |
| Piece cutting | `crates/roest/src/segmentation.rs` defines `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES` and `MIN_WINDOW`, the least a cut leaves behind. The maximum piece size follows `roest::transcribe::policy::LONGEST_CLIP`, and `SHORTEST_CLIP` beside it is what a shorter final is padded to. |
| Transcription | [Whisper tunables](whisper-tunables.md) covers the decoder and context policy. `crates/roest/src/transcribe/filter.rs` owns the phrase list, bracketed segment byte limit, and n-gram size and repetition bounds. The speech rate that triggers a second transcription is `roest_whisper::transcript::fits_speech_rate`, shared with engine recovery. See [dictation filtering](dictation-filtering.md). |
| Driver backlog and output | `crates/roest/src/live/dictation.rs` sets how much audio may wait for the driver before it is refused (`AUDIO_BUDGET`) and how many bytes of text updates may wait for the consumer before a dictation is abandoned (`UPDATE_BUDGET`). `cli/stt.rs` sets the gap marker for failed pieces. |
| Typing timeouts | `cli/ydotool.rs` sets `BASE_LIMIT`, `LIMIT_PER_BYTE` and `POLL_INTERVAL`. |
| Wake classifier | `[words]` sets the shared model directory. `[words.wake]`, `[words.submit]` and `[words.cancel]` each set a model and an optional fallback threshold. A `probability_cutoff` at the top level of the classifier's JSON sidecar wins over the setting. The wake probe print threshold is in `cli/commands/probe.rs`. |
| Wake model input | `crates/roest/src/wake/embedding.rs` sets the openWakeWord mel normalization and initial frames to skip. These values follow the model's input convention. |
