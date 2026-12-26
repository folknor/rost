# Dictation and wake tunables

The program's sources are in `crates/roest-dictation/src/`, written `cli/` below.

| Area | Where to look |
| --- | --- |
| Dictation endpoint | `roest::vad::EndpointOptions::default()` sets the dictation defaults, including the 300-second cap. The `[vad]` table in `config.toml` can override speech threshold, trailing silence, minimum speech and time to first speech. |
| Piece cutting | `crates/roest/src/segmentation.rs` defines `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES` and `MIN_WINDOW`, the least a cut leaves behind. The maximum piece size follows `roest::transcribe::policy::LONGEST_CLIP`, and `SHORTEST_CLIP` beside it is what a shorter final is padded to. |
| Transcription | [Whisper tunables](whisper-tunables.md) covers the decoder and context policy. `crates/roest/src/transcribe/filter.rs` owns the phrase list, bracketed segment byte limit, and n-gram size and repetition bounds. The speech rate that triggers a second transcription is `roest_whisper::transcript::fits_speech_rate`, shared with engine recovery. See [dictation filtering](dictation-filtering.md). |
| Driver backlog and output | `crates/roest/src/live/dictation.rs` sets how much audio may wait for the driver before it is refused (`AUDIO_BUDGET`), the least each chunk counts for (`MIN_CHARGE`) and how many bytes of text updates may wait for the consumer before a dictation is abandoned (`UPDATE_BUDGET`). `cli/stt.rs` sets the gap marker for failed pieces and previews. `cli/output.rs` sets how many finished texts may wait to be typed (`WAITING`) and how long each may be (`MAX_BYTES`). |
| Typing timeouts | `cli/ydotool.rs` sets `BASE_LIMIT`, `LIMIT_PER_BYTE`, `POLL_INTERVAL` and `REAP_LIMIT`. |
| Wake classifier | `[words]` sets the shared model directory. `[words.wake]`, `[words.submit]` and `[words.cancel]` each set a model and an optional fallback threshold. A `probability_cutoff` at the top level of the classifier's JSON sidecar wins over the setting. The cutoffs below which the probes leave a score out are in `cli/commands/probe.rs`. They do not follow the config, so that weak scores show, but every frame judged as speech and every rise of a word is printed whatever its score. |
| Lost microphone | `cli/audio/recovery.rs` tries at once after a second of sound, then every `FIRST_PAUSE` while there is no microphone to open. One that opens but gives no lasting sound is tried at twice the pause each time, up to `MAX_PAUSE`. `cli/audio.rs` sets how long a microphone may be silent (`FIRST_AUDIO_TIMEOUT` and `NO_AUDIO_TIMEOUT`), and `cli/pulse.rs` how long the sound server has for everything from connecting to a running stream (`SERVER_LIMIT`). |
| Wake model input | `crates/roest/src/wake/embedding.rs` sets the openWakeWord mel normalization and initial frames to skip. These values follow the model's input convention. |

## Recording times and ending words

The listener logs the effective times at startup. The three positive millisecond settings in
`[vad]` each have a maximum of 300000 ms. The library also accepts zero for a one-frame limit.
Silence, minimum speech and time to first speech retain the original whole-frame counts for
existing configurations. Each rounds down to 32 ms frames with a minimum of one, so 2000,
250 and 5000 ms give 1984, 224 and 4992 ms. The recording cap rounds down to stay within
the requested maximum, with the same one-frame minimum.

Cancel wins over submit, and submit wins over the cap. The cap requires enough speech in one
attempt through the last complete frame. Submit does not: it asks for whatever was said, however
short. A submitted recording in which every frame is clearly quiet gets no text.

The loader warns when two roles resolve to the same classifier path. It refuses the same
classifier for submit and cancel, since cancel would win every time and throw the dictation away.

## Independent frame limits

Each detector frame lasts 32 ms. Tune these decisions independently.

| Decision | Owner and boundary |
|---|---|
| Count speech across a pause | VAD policy `attempt.rs`, `MAX_ATTEMPT_GAP`. Clip grouping and live qualification both retain speech through 10 frames (320 ms) and forget it on frame 11. |
| Set the submit word apart | `segmentation.rs`, `MIN_WORD_GAP`. A gap before the word counts from 10 quiet frames on. |
| Include audio before speech | `segmentation.rs`, `LEAD_IN` keeps 10 frames of context. |
| End after speech | VAD policy `endpoint.rs`, default `silence` ends at 62 quiet or unsure frames (2 seconds rounded down). |
| Stop on detector failure | VAD policy `endpoint.rs`, `VAD_FAILURE_LIMIT` counts 62 failed frames since the last speech, even with quiet frames between failures. Changing silence leaves this limit fixed. |
| Pad detected clips | VAD policy `clip.rs`, default `padding` is 300 ms. |
| Pad benchmark windows | `rost-bench/src/windows.rs`, `ROLL` keeps 8 frames (256 ms) on each side. |
