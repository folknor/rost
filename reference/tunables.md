# Dictation and wake tunables

The program's sources are in `crates/roest-cli/src/`, written `cli/` below.

| Area | Where to look |
| --- | --- |
| Dictation endpoint | The `[vad]` table in `config.toml` sets speech threshold, trailing silence, minimum speech and time to first speech. `cli/listener.rs` defines the 300-second cap and passes it to `roest::listen::Listener` in its endpoint options. |
| Piece cutting | `crates/roest/src/segmentation.rs` defines `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP` and `MAX_WORD_FRAMES`. The maximum piece size follows `roest::transcribe::policy::LONGEST_CLIP`. |
| Transcription | [Whisper tunables](whisper-tunables.md) covers the decoder and context policy. `crates/roest/src/transcribe/filter.rs` owns the phrase list, bracketed segment byte limit, and n-gram size and repetition bounds. `roest_whisper::MAX_LETTERS_PER_SECOND` is shared with engine recovery. See [dictation filtering](dictation-filtering.md). |
| Driver backlog and output | `crates/roest/src/live/dictation.rs` sets how much audio may wait for the driver before it is refused (`AUDIO_BUDGET`) and how many bytes of text updates may wait for the consumer before a dictation is abandoned (`UPDATE_BUDGET`). `cli/stt.rs` sets the gap marker for failed pieces. |
| Typing timeouts | `cli/ydotool.rs` sets `BASE_LIMIT`, `LIMIT_PER_BYTE` and `POLL_INTERVAL`. |
| Wake classifier | The `[wake_word]` table sets the model and fallback threshold. The classifier sidecar can supply its own cutoff. The wake probe print threshold is in `cli/lib.rs`. |
| Enrollment and custom wake detection | `cli/enroll.rs` sets capture duration, attempts and threshold headroom. `VadConfig::for_enrollment` sets enrollment-specific endpoint defaults. `cli/dtw.rs` sets the distance cap and template length slack. `cli/detect.rs` sets the refractory period and verbose print cadence. |
| Wake model input | `crates/roest/src/wake/embedding.rs` sets the openWakeWord mel normalization and initial frames to skip. These values follow the model's input convention. |
