# Dictation and wake tunables

The program's sources are in `crates/roest-dictation/src/`, written `cli/` below.

| Area | Where to look |
| --- | --- |
| Dictation endpoint | `roest::vad::EndpointOptions::default()` sets the dictation defaults, including the 300-second cap. The `[vad]` table in `config.toml` can override speech threshold, trailing silence, minimum speech and time to first speech. |
| Piece cutting | `crates/roest/src/segmentation.rs` defines `PIECE_FRAMES`, `MIN_PIECE_FRAMES`, `KEPT_SILENCE`, `TRACE`, `MIN_WORD_GAP`, `MAX_WORD_FRAMES` and `MIN_WINDOW`, the least a cut leaves behind. The maximum piece size follows `roest::transcribe::policy::LONGEST_CLIP`, and `SHORTEST_CLIP` beside it is what a shorter final is padded to. |
| Transcription | [Whisper tunables](whisper-tunables.md) covers the decoder and context policy. `crates/roest/src/transcribe/filter.rs` owns the phrase list, bracketed segment byte limit, and n-gram size and repetition bounds. The speech rate that triggers a second transcription is `roest_whisper::transcript::fits_speech_rate`, shared with engine recovery. See [dictation filtering](dictation-filtering.md). |
| Driver backlog and output | `crates/roest/src/live/dictation.rs` uses `AUDIO_BUDGET` (30 s) separately for the mailbox and for sealed pieces awaiting transcription. `MIN_CHARGE` (20 ms) applies to each chunk in the mailbox and each finished dictation in the second queue. When either fills, `feed` waits and `push` reports overflow. The second limit is checked after each message, so the open piece and audio already accepted can take it over the limit. The updates for the consumer have no limit: of the texts of a dictation only the newest waits, and nothing else is dropped. `cli/stt.rs` sets the gap marker for failed pieces and previews, and how many finished jobs may wait to be logged (`JOBS_WAITING`, more for a file). `cli/sink.rs` sets how many log lines may wait while røst listens, and `cli/audio/dump.rs` how much audio the dump may be behind (`WAITING`). `cli/output.rs` sets how many finished texts may wait to be typed (`WAITING`) and how long each may be (`MAX_BYTES`). |
| Typing timeouts | `cli/ydotool.rs` sets `BASE_LIMIT`, `LIMIT_PER_BYTE`, `POLL_INTERVAL` and `REAP_LIMIT`. |
| Wake classifier | `[words]` sets the shared model directory. `[words.wake]`, `[words.submit]` and `[words.cancel]` each set a model and an optional fallback threshold. A `probability_cutoff` at the top level of the classifier's JSON sidecar wins over the setting. The cutoffs below which the probes leave a score out are in `cli/commands/probe.rs`. They do not follow the config, so that weak scores show, but every frame judged as speech and every rise of a word is printed whatever its score. |
| Lost microphone | `cli/audio/recovery.rs` tries at once after a second of sound, then every `FIRST_PAUSE` while there is no microphone to open. One that opens but gives no lasting sound is tried at twice the pause each time, up to `MAX_PAUSE`. `cli/audio.rs` sets how long a microphone may be silent (`FIRST_AUDIO_TIMEOUT` and `NO_AUDIO_TIMEOUT`), and `cli/pulse.rs` how long the sound server has for everything from connecting to a running stream (`SERVER_LIMIT`). |
| Wake model input | `crates/roest/src/wake/embedding.rs` sets the openWakeWord mel normalization, initial frames to skip and the rows the network sees. `wake/mod.rs` beside it has the mel window, stride and rows per hop. These values follow the model's input convention. |

## Constants

A test that `brokkr check` runs compares every row with the code, so a value is
given exactly as the code writes it. It does not see the numbers elsewhere on
this page. Sources are relative to `crates/`. A new constant has to be added by
hand. `Frames` of `roest` are detector frames of 32 ms, and those of
`roest_whisper` are mel frames of 10 ms.

| Constant | Value | Source | What it sets |
|---|---|---|---|
| `SAMPLE_RATE` | `16_000` | `roest/src/audio.rs` | Samples per second everywhere |
| `PCM16_FULL_SCALE` | `-(i16::MIN as f32)` | `roest/src/audio.rs` | The 16-bit value of full scale, 32768 |
| `MAX_SAMPLE` | `100.0` | `roest/src/audio.rs` | Largest sample magnitude that counts as audio, from the microphone, in the wake sound once it is mono, and in what a program gives `roest`. The engine has no limit |
| `DEFAULT_SAMPLES` | `(512 << 20) / size_of::<f32>()` | `roest/src/wav/reader.rs` | Most samples read from a WAV file unless the caller gives a limit |
| `MAX_BYTES` | `16 << 20` | `roest/src/onnx/mod.rs` | Bytes in a wake word or Silero model file |
| `MAX_RANK` | `32` | `roest/src/onnx/mod.rs` | Dimensions of a tensor in one |
| `MAX_DEPTH` | `32` | `roest/src/onnx/graph.rs` | How deep its graphs can be nested |
| `FRAME_SAMPLES` | `512` | `roest/src/vad/mod.rs` | Samples per detector frame |
| `CONTEXT` | `64` | `roest/src/vad/network.rs` | Samples of the frame before that Silero sees |
| `MIN_PAUSE` | `Frames::new(3)` | `roest/src/vad/policy/cut.rs` | Shortest pause to cut at |
| `MAX_ATTEMPT_GAP` | `Frames::floor(Duration::from_millis(320))` | `roest/src/vad/policy/attempt.rs` | Longest gap inside one attempt to speak |
| `VAD_FAILURE_LIMIT` | `Frames::floor(Duration::from_secs(2))` | `roest/src/vad/policy/endpoint.rs` | Failed frames since the last speech that end a recording |
| `WINDOW` | `512` | `roest/src/wake/mod.rs` | Samples in a mel window of the wake words |
| `STRIDE` | `160` | `roest/src/wake/mod.rs` | Samples between mel windows |
| `FRAMES` | `8` | `roest/src/wake/mod.rs` | Mel rows per hop |
| `MEL_SCALE_DIVISOR` | `10.0` | `roest/src/wake/embedding.rs` | Mel normalization, divided by this |
| `MEL_OFFSET` | `2.0` | `roest/src/wake/embedding.rs` | Mel normalization, added after that |
| `INITIAL_MEL_FRAMES_TO_SKIP` | `4` | `roest/src/wake/embedding.rs` | Mel rows left out at the start |
| `RECEPTIVE_FIELD` | `76` | `roest/src/wake/embedding.rs` | Mel rows behind one embedding |
| `PANEL` | `32` | `roest/src/wake/classifier.rs` | Outputs accumulated together in a dense layer of a word classifier |
| `MIN_PIECE_FRAMES` | `Frames::floor(Duration::from_secs(10))` | `roest/src/segmentation.rs` | Earliest cut in a piece |
| `CUT_HEAD_START` | `Frames::floor(Duration::from_secs(2))` | `roest/src/segmentation.rs` | How long before a piece is full the worker speculates |
| `PREFER` | `Frames::ceil(Duration::from_secs(6))` | `roest/src/segmentation.rs` | From here a preview window rolls at a pause |
| `ROLL` | `Frames::floor(Duration::from_secs(8))` | `roest/src/segmentation.rs` | From here it rolls even during speech |
| `LIMIT` | `Frames::floor(Duration::from_secs(10))` | `roest/src/segmentation.rs` | Most audio in one preview when catching up |
| `LEAD_IN` | `Frames::floor(Duration::from_millis(320))` | `roest/src/segmentation.rs` | Audio kept before speech |
| `KEPT_SILENCE` | `Frames::floor(Duration::from_millis(1200))` | `roest/src/segmentation.rs` | Silence transcribed after the last sound of a dictation. From here a pause can be the end |
| `TRACE` | `0.1` | `roest/src/segmentation.rs` | A detector score that counts as sound there, though it is quiet for all else |
| `MIN_WORD_GAP` | `Frames::floor(Duration::from_millis(320))` | `roest/src/segmentation.rs` | Quiet that sets the submit word apart |
| `MAX_WORD_FRAMES` | `Frames::floor(Duration::from_secs(2))` | `roest/src/segmentation.rs` | Most audio discarded as a submit word, in whole frames |
| `WORD_LEAD_IN` | `Frames::new(6)` | `roest/src/listen/recording.rs` | Quiet before a possible submit word that is checked with it |
| `MASKED_FRAMES` | `Frames::new(9)` | `roest/src/listen/masked.rs` | How much of it is silenced at first in that check |
| `HEARD_AGAIN` | `0.5` | `roest/src/listen/masked.rs` | The part of the word's threshold that counts as heard in that check |
| `DEFAULT_BEAM` | `BeamWidth::new(5).expect("supported default width")` | `roest/src/transcribe/policy.rs` | Beam width of a final unless the config sets one |
| `CONTEXT_MARGIN` | `Positions::new(100)` | `roest/src/transcribe/policy.rs` | Silence after a final, in positions of 20 ms |
| `PREVIEW_MARGIN` | `Positions::new(100)` | `roest/src/transcribe/policy.rs` | The same for a preview |
| `SHORTEST_CLIP` | `roest_whisper::Frames::new(11).samples()` | `roest/src/transcribe/policy.rs` | A shorter final is padded to this |
| `MAX_PROMPT_BYTES` | `4096` | `roest/src/transcribe/prompt.rs` | UTF-8 bytes in a trimmed prompt |
| `BRACKETED_SEGMENT_LIMIT_BYTES` | `30` | `roest/src/transcribe/filter.rs` | A bracketed segment of this many bytes or more is kept |
| `NGRAM_SIZE` | `3` | `roest/src/transcribe/filter.rs` | Fewest words in a repeated group |
| `MAX_NGRAM_SIZE` | `10` | `roest/src/transcribe/filter.rs` | Most words in a repeated group |
| `MAX_REPETITIONS` | `2` | `roest/src/transcribe/filter.rs` | A group repeated more often in a row is a loop |
| `AUDIO_BUDGET` | `30 * SAMPLE_RATE` | `roest/src/live/dictation.rs` | Samples that wait for the driver before audio is refused |
| `MIN_CHARGE` | `SAMPLE_RATE / 50` | `roest/src/live/dictation.rs` | Least that a chunk counts for, 20 ms |
| `FIRST_AUDIO_TIMEOUT` | `Duration::from_secs(5)` | `roest-dictation/src/audio.rs` | Time to the first audio of an opened microphone |
| `NO_AUDIO_TIMEOUT` | `Duration::from_secs(2)` | `roest-dictation/src/audio.rs` | Time between whole frames, while the machine is awake |
| `LOST_WAKE` | `Duration::from_secs(2)` | `roest-dictation/src/audio.rs` | How long the main loop parks before it checks for a panic during microphone setup |
| `PRECISE` | `Duration::from_micros(10)` | `roest-dictation/src/clock.rs` | Uncertainty at which a reading of the clocks is good enough. At most three are taken |
| `WAITING` | `(60 * crate::SAMPLE_RATE).div_ceil(crate::CHUNK_SAMPLES)` | `roest-dictation/src/audio/dump.rs` | Frames that the dump may be behind |
| `FIRST_PAUSE` | `Duration::from_secs(2)` | `roest-dictation/src/audio/recovery.rs` | Pause between attempts to open a microphone |
| `MAX_PAUSE` | `Duration::from_secs(16)` | `roest-dictation/src/audio/recovery.rs` | Longest pause for one that opens and gives no lasting sound |
| `SERVER_LIMIT` | `Duration::from_secs(5)` | `roest-dictation/src/pulse.rs` | Everything from connecting to a running stream |
| `VERSION` | `14` | `roest-dictation/src/pulse/wire.rs` | Version of the PulseAudio protocol |
| `FRAME_HEADER` | `20` | `roest-dictation/src/pulse/wire.rs` | Bytes before each message |
| `MAX_FRAME` | `16 * 1024 * 1024` | `roest-dictation/src/pulse/wire.rs` | Bytes in one message from the server |
| `MAX_PENDING_MESSAGES` | `256` | `roest-dictation/src/pulse/connection.rs` | Messages kept while a request waits for its answer |
| `MAX_PENDING_BYTES` | `16 * 1024 * 1024` | `roest-dictation/src/pulse/connection.rs` | Bytes in those messages |
| `PREBUFFER` | `Duration::from_millis(50)` | `roest-dictation/src/pulse/play.rs` | Sound the server holds before it plays, at most the whole sound |
| `COOKIE_LENGTH` | `256` | `roest-dictation/src/pulse/discover.rs` | Bytes in a cookie |
| `MACHINE_ID_LIMIT` | `1024` | `roest-dictation/src/pulse/discover.rs` | Bytes read of the machine ID |
| `MAX_BYTES` | `1 << 20` | `roest-dictation/src/config.rs` | Bytes in the config file |
| `MAX_CLIP_SECONDS` | `10` | `roest-dictation/src/playback/clip.rs` | Length of the wake sound |
| `MAX_CLIP_BYTES` | `64 * 1024 * 1024` | `roest-dictation/src/playback/clip.rs` | Size of its file |
| `MAX_CLIP_SAMPLES` | `MAX_CLIP_SECONDS * 192_000` | `roest-dictation/src/playback/clip.rs` | Its samples, whatever rate the file claims |
| `GAP_MARK` | `"[...]"` | `roest-dictation/src/stt.rs` | Stands for a piece or preview that failed |
| `JOBS_WAITING` | `64` | `roest-dictation/src/stt.rs` | Finished jobs that wait to be logged. A file gets more |
| `WAITING` | `64` | `roest-dictation/src/output.rs` | Finished texts that wait to be typed |
| `MAX_BYTES` | `64 * 1024` | `roest-dictation/src/output.rs` | Bytes in each of them |
| `BASE_LIMIT` | `Duration::from_secs(10)` | `roest-dictation/src/ydotool.rs` | Time to type any text |
| `LIMIT_PER_BYTE` | `Duration::from_millis(80)` | `roest-dictation/src/ydotool.rs` | More time for each byte |
| `POLL_INTERVAL` | `Duration::from_millis(10)` | `roest-dictation/src/ydotool.rs` | Between two looks at whether typing is done |
| `REAP_LIMIT` | `Duration::from_secs(1)` | `roest-dictation/src/ydotool.rs` | Time for a stopped `ydotool` to go away |
| `SAMPLES` | `3 * SAMPLE_RATE` | `roest-dictation/src/lib.rs` | Audio behind one diagnostic log line |
| `VAD_PRINT_THRESHOLD` | `0.05` | `roest-dictation/src/commands/probe.rs` | `probe-vad` prints scores above this, and every frame judged as speech |
| `WAKE_PROBE_PRINT_THRESHOLD` | `0.01` | `roest-dictation/src/commands/probe.rs` | `probe-wakeword` prints scores above this, and every rise of a word |
| `FRAMES` | `30` | `roest-dictation/src/vad.rs` | Frames of each synthetic input |
| `ROLL` | `8` | `rost-bench/src/windows.rs` | Frames that the benchmark `windows` keeps around speech |
| `MAX` | `100.0` | `rost-bench/src/live/clock.rs` | Largest slowdown of the benchmark `live`. `brokkr.d` has it too, and a test compares them |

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

Submitting and leaving out the word are separate decisions. The pauses propose a part to leave out:
from the first sound after the last gap of `MIN_WORD_GAP`, at most `MAX_WORD_FRAMES` long, with
clear speech in it. If ten quiet frames have followed the last sound, nothing is proposed.
`listen/masked.rs` then scores that part again with the submit classifier, on a front end of its own
with silence before it. It can only refuse. With the whole part there, and up to `WORD_LEAD_IN` of
the quiet before it, the score has to reach `HEARD_AGAIN` of the threshold. With `MASKED_FRAMES` or
more of the part silenced, one frame more each time, no score may reach it. The word stays also if
the check fails or there is nothing left to check.

The values were chosen and then tried on the same seven recordings of "Hey Jarvis" by one person. The
trial ran the whole listener at three levels, with three pieces of dictated speech joined to them. After a pause all 21 lone
words were left out, and right after the wake word 31 of the 41 that ended a recording. The check
removed speech joined to the word in 17 of 162 cases with 128 ms of it and in 1 of 168 with 224 ms,
and never with 320, 480 or 800 ms. The trial did not look at what else can lose speech, or at the
text. Other words and voices have not been tried. Nothing bounds the loss below `MAX_WORD_FRAMES`
and the unfinished frame at the end of the audio.

The loader warns when two roles resolve to the same classifier path. It refuses the same
classifier for submit and cancel, since cancel would win every time and throw the dictation away.

## Independent frame limits

Each detector frame lasts 32 ms. Tune these decisions independently.

| Decision | Owner and boundary |
|---|---|
| Count speech across a pause | VAD policy `attempt.rs`, `MAX_ATTEMPT_GAP`. Clip grouping and live qualification both retain speech through 10 frames (320 ms) and forget it on frame 11. |
| Set the submit word apart | `segmentation.rs`, `MIN_WORD_GAP`. A gap before the word counts from 10 quiet frames on, and so does the start of the recording. |
| Transcribe silence after speech | `segmentation.rs`, `KEPT_SILENCE` keeps 37 silent frames (1.2 s rounded down) after the last other one, and the final can start then, 25 frames before the default `silence` ends the recording. More silence, and less than a frame at the end, are left out. A frame is silent if it is clearly quiet and scores below `TRACE`. |
| Include audio before speech | `segmentation.rs`, `LEAD_IN` keeps 10 frames of context. |
| End after speech | VAD policy `endpoint.rs`, default `silence` ends at 62 quiet or unsure frames (2 seconds rounded down). |
| Stop on detector failure | VAD policy `endpoint.rs`, `VAD_FAILURE_LIMIT` counts 62 failed frames since the last speech, even with quiet frames between failures. Changing silence leaves this limit fixed. |
| Pad detected clips | VAD policy `clip.rs`, default `padding` is 300 ms. |
| Pad benchmark windows | `rost-bench/src/windows.rs`, `ROLL` keeps 8 frames (256 ms) on each side. |

## Pieces and previews

`transcribe/policy.rs` reserves `CONTEXT_MARGIN` (100 encoder positions of 20 ms)
in the 30 s window. The remaining `LONGEST_CLIP` fits 875 whole detector frames.
`segmentation.rs` starts looking for cuts at 312 frames (10 s rounded down) and
leaves at least 4 frames (11 mel frames rounded up). `CUT_HEAD_START` lets the
worker speculate 62 frames before the piece fills (2 s rounded down).

Previews have their own `PREVIEW_MARGIN` of 100 positions.
After 188 frames (6 s rounded up), a preview can roll at 3 quiet frames, `MIN_PAUSE` in
VAD policy `cut.rs`, which is also the shortest pause to cut at.
At 250 frames (8 s) it rolls even during speech. When catching up, one decode
covers at most 312 frames (10 s rounded down). These are `PREFER`,
`ROLL` and `LIMIT` in `segmentation.rs`. A preview needs at least 4 frames.
After a cut, whole preview windows on the right can stay if the speech before them fits
one preview (4 to 312 frames). A failed repair leaves a gap. Otherwise previews start over.
Once a preview has heard `MIN_PAUSE` frames of silence without a trace of speech, further silence
alone gives no refresh. In a pause of `KEPT_SILENCE`, a preview starts before the final only if
none has heard the last sound, and only one. With previews enabled, the successful search for
that exact end replaces the tentative text. Resumed speech starts a fresh window after it.

Two finals can be begun on a guess, one for a possible end and one for the cut that is near. They are kept
apart, so that neither loses the other's work, and one that is done is kept until the piece is cut.
In a pause the end goes first, unless more silence would fill the piece before it ends the recording. Otherwise the
cut does, since what follows a gap of `MIN_WORD_GAP` is seldom the submit word. A guess that is running
goes on for as long as it can come true, with one exception: the possible end interrupts the
search for a cut if more silence ends the recording first. While someone speaks one preview goes first between two such
finals, if there is anything new to show.

`transcribe/prompt.rs` bounds the trimmed prompt (`MAX_PROMPT_BYTES`) before
tokenization in the program and benchmarks. The engine counts the extra leading
space with the text, refuses at once a text too long to fit in any split, and permits at most half the model's text context, rounded
down, minus one token for the previous-text marker.

## Audio formats and discovery

- The first wake word embedding takes the rows skipped at the start and the
  receptive field, together ten hops, plus history. A classifier with a window
  of N embeddings needs another N - 1 hops (see `wake/classifier.rs` and
  `listen/words.rs` in the library). After ten consecutive all-zero PCM windows including
  history, the front end repeats the last embedding until a nonzero sample enters a window.
  Each classifier can repeat a successful score only while its entire window stays bitwise
  identical. The scores and threshold crossings still follow the same clock.
- `cli/pulse/discover.rs` selects local Unix sockets from `PULSE_SERVER` or
  searches runtime directories starting with `PULSE_RUNTIME_PATH` and
  `XDG_RUNTIME_DIR`. `PULSE_COOKIE` overrides the search for a cookie.
  `cli/pulse/wire.rs` asks for little-endian float samples.
  `cli/pulse/record.rs` requests mono fragments of one detector frame and
  leaves maximum queue length to the server. The main thread reads the socket
  and feeds the bounded driver mailbox. While idle, a wake score without a
  rise lets it group frames through the frame containing the next hop end.
  Without a recent score and during recording it sends each frame at once.
  A gap flushes even a partial frame before the listener resets.

## Values without a constant

- What `onnx/mod.rs` of the library reads from one model file may take 32 MiB,
  not counting name indexes and decoded weights.
- The file feeder in `live/dictation.rs` of the library tries one second at a
  time.
- `cli/live_test.rs` falls back to 80 columns by 24 rows and polls updates every
  50 ms. `cli/sink.rs` queues 256 log lines.
- In `vad/policy/threshold.rs` of the library speech starts at the threshold
  (default 0.5). Quiet requires a score strictly below the higher of half the
  threshold and the threshold minus 0.15. A failed score is unknown.
- `vad/policy/clip.rs` sets 100 ms minimum speech and 1 s minimum silence
  for grouping clips. Its caller supplies the maximum length.
- `cli/stt.rs` warms the model with one second of silence in half-second
  chunks for previews and a whole second for the final.
- `cli/vad.rs` repeats one frame for each synthetic input: silence, a 440 Hz
  sine of amplitude 0.5 and deterministic noise.

## Benchmark experiments

Timed runs take settings from `bench.toml`. Paths here start at `crates/rost-bench/src/`.

| Command or shared choice | Controls |
|---|---|
| Engine comparisons, `cli.rs` | Stored or expanded f32 weights, f32 or bf16 audio cache, fitted or full context, fallback on or off. For fixed windows, fit counts whole mel frames. |
| Tail experiments, `cli.rs` | Explicit `off` disables early ending. Limits of 0.5, 1 and 3 s each have a `-force` variant that permits a cut without a pause. |
| Scoring, `score/run.rs` | Repeat models, prompts or tail policies. Use vocabulary words to build one prompt. Defaults are beam 5, margin 100, fallback on, f32 audio cache and engine tail policy. `--join` replaces single clips with target durations using up to 1 s of silence between clips. |
| Scoring path, `score/run.rs` | Raw by default. `--clean` applies filtering. `--live` requires cleaning, excludes tail overrides and accepts a speech threshold in (0, 1]. |
| Window comparison, `windows.rs` | Repeat starts and tails for one length and thread count. Keep eight frames around detected speech at the default threshold. `--pieces` adds one driver run with tail off. Requires `--show-text`. |
