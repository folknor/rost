# Changelog

The three crates share one version. Before 1.0 the API can change in any release.

## 0.2.0 - 2026-12-27

- Debug formatting in all three crates hides prompts, dictated text, tokens and audio. Times, lengths and causes of
  failure still show.

### roest-whisper

- Transcription is faster. On a Ryzen 5900X with 12 threads the changes made for speed take 11 to 13 percent off, with
  the same text in the recordings measured. The gain is in the encoder, the decoder and retries at higher temperatures.
- Previews of a growing recording reuse more of the one before, also after a word that changed. Every word is still
  chosen on the new audio.
- `GrowingClip::extended` is new. It makes a longer clip from one that is still in use, and keeps its spectrogram.
- The engine's threads sleep sooner when they have nothing to do, and also while they wait for each other. They used to
  keep the processor busy.
- A clip just longer than 30 s, or a multiple of it, often ended in made-up words. When the last window
  would hold less than a second, the one before now ends earlier, at a pause if there is one. This can change other
  words in that window. `Timing::Timed`, `Timing::Untimed`, fixed contexts and previews are as before.
- Beam search keeps its full number of live texts when some of the likeliest tokens end a text. A pause to cut
  at is also found when a quieter place does not qualify. Both can change words.
- Beam search keeps both ways to end a text at the end of the clip until it knows which of them passes the
  repetition test, and looks for missed speech after either. Before, it could take a good text for a loop, or
  miss speech. Both can change words.
- Very loud samples no longer upset the search for a pause to cut at. It hears the same samples as the spectrogram, and
  is more precise, which can change words in rare close cases.
- Attention over finite values no longer overflows to infinity.
- Probabilities are summed more precisely, and no longer depend on how large the model's scores are. Layer
  normalization keeps small differences in rows with a large common offset. In rare close cases this changes words, or
  whether a window counts as silence.
- A character or a space at a timestamp is no longer lost or damaged when a text is cut into segments. A split
  character belongs to the segment where it begins. Spaces go with the next words, or with the last ones. This
  can change the text and which candidate wins.
- A replacement character that the model wrote itself is kept. Only a character cut off at the end is left out.
- A window is no longer replaced by two halves of it if either half was stopped by repetition or a limit.
- A preview without audio for a window no longer makes the next one forget its words.
- A prompt gets the same room with and without timestamps, so previews no longer refuse one that finals take. A very
  long prompt is refused much faster. `OptionError::PromptLength` gives the fewest tokens the text can have if it is
  too long however it is split.
- Transcriptions on one engine take turns between two cancellation checks, no longer whenever one lets go of the
  threads. `Run` and `Priority` are new: `Run::urgent(cancel)`, given in place of a `Cancel`, goes before all that is
  not urgent, for example to listen for a word that stops something while a long clip is transcribed. A check of 1.6 s of
  sound beside a long transcription with medium took 0.18 s in place of 0.79 s on a Ryzen 5900X. Without a break
  urgent work gets half the time, so nothing waits for ever. A transcription that waits asks its check every 10 ms.
- A cancelled transcription stops sooner, since the check is asked more often: during the spectrogram, between the
  convolutions, inside the encoder's layers, during the projection of the audio for the decoder and before scoring.
- A cancellation check can use the same engine, or wait for another thread that does, without a deadlock. The engine
  now asks only while it holds no threads or locks.
- Transcriptions of one `GrowingClip` at the same time all reuse its frames. `MelWork::cache_bypassed` is gone.
- `Engine::attempt` and `attempt_range` are new. They give an `Attempt`, which `Attempt::again_in` can try once more
  with another audio context. The `Retry` it gives computes no spectrogram, and takes over windows that are known to
  come out as before. `WindowReport::reused` marks those, and `Work` leaves them out.
- An overflow in the encoder is an error, no longer ordinary audio or silence. `Error` has the new variants
  `NonFiniteAudio`, `NonFiniteProjection`, `NoSpeechScores` and `SamplingScores`. `Error::Scores` is now only for greedy
  and beam search, and `SamplingScores` says at which retry and temperature it went wrong.
- `Recovery::DecodeFailed` is replaced by variants that say which half of a window failed, and how. `Recovery` is no
  longer `Eq`. The text from before the attempt is kept whatever goes wrong with it, unless the caller cancels.
- When a window is tried in two halves, `Work::recovery_halves` counts both even if the first rules out the
  replacement. `fallbacks` counts only the searches that started.
- The loader finds missing, extra and wrongly shaped tensors before it starts threads or reads weights. It refuses
  anything but a regular file, and a model that could need more than 8 GiB for its weights, or just under 2 GiB on
  32-bit systems, counted as if all were `f32`. It also refuses empty text tokens, other than the one old slot that
  multilingual models have, and a filter bank that is zero everywhere. A text context as long as the prompt is accepted.
- `ModelError::WeightBudget` and `ModelError::Allocation` are new. Memory that cannot be reserved for the weights is an
  error, and no longer ends the program.
- Paths and foreign tensor names in errors fit on one line.
- More threads than the pool can count is `Error::Threads` with `worker: 0`, no longer a panic.
- The default number of threads follows the CPUs that the thread loading the engine may use, not the main thread.
- `Frames` and `Positions` panic if a sum, difference or conversion does not fit, also in release builds, where
  it used to wrap.
- The engine no longer requires 64-bit atomics. No such target has been tested.

### roest

Final text and live text:

- The final text can come sooner after the end of a dictation. It is made from the audio up to 1.2 s after the last
  sound, however the dictation ends, so the transcription begins in the pause, before the end is certain. On a Ryzen
  5900X medium gave the text of a 27 s recording 2.0 to 2.1 s after the end, in place of 2.8 to 2.9. More silence than
  that is no longer transcribed, which can change words. `live::Source::Whole` has the same rule, so a program that
  decides itself when someone has finished gains as well.
- A text that is ready no longer waits behind queued audio, up to 30 s of it, or for the end of a long chunk.
  Neither does the next transcription. A cancel also takes effect inside a chunk, so a wake word later in the same
  chunk starts a new dictation.
- Live text stays on screen across several cuts until it has been replaced, and previews of what follows a cut are
  kept. When live text goes on to a new window, it keeps what was shown rather than a correction nobody confirmed.
- After about a tenth of a second of silence there are no more previews for silence alone. In a pause of 1.2 s live text
  shows the last guess without waiting for another to confirm it, and then the result of the final search, still as
  tentative text. Previews go on after it if someone speaks again.
- A preview that fails is not repeated on the same audio.
- With a submit word, a gap in the speech no longer stops the preview that is running or throws away the work begun for
  the next cut. Speech with many gaps no longer keeps new previews from starting.
- No live text is shown before speech has been detected. The final text still has all of it.
- A cut leaves at least four detector frames behind, so that what follows it can be transcribed. A final shorter
  than 110 ms is padded with silence instead of always coming out empty.
- A segment that only starts and ends with a bracket, such as `[a] keep me [b]`, is no longer left out.
  Removing a repetition loop keeps the spacing of the rest of the text.

The driver, `live`:

- `Dictation::start` returns a `Result`. It waits until both threads run, and says which one could not start.
- `Dictation::run` is new. It runs audio that is all there, such as a clip, and feeds and reads at the same time.
  `run_blocks` does the same for audio that is read in blocks, and stops on a read error. Updates sent before
  the error still count.
- `StopHandle` replaces the flag `Settings::shutdown`. `Settings::stop_handle` gives it. It stops one
  driver at once from any thread, also one that waits for audio or has not started. Setting the flag woke nobody.
  `stopped` says whether the driver was stopped, also by a panic. `Settings` is now made with `default` and then
  changed, no longer written out, and two drivers cannot share a stop.
- Once a stop has returned, no `Done` is sent any more, nor any other update but `Abandoned`. The same goes for
  dropping the driver and for a panic of its threads once it has stopped the driver. A text that was ready could
  still come, and a long chunk could start new dictations.
- `Dictation::cancel` always works until `Done` is sent, also when the text is ready or audio is waiting.
  The dictation then always ends as `Dropped::Cancelled`.
- `DictationId` differs between listeners, so the id of one driver no longer cancels in another. `get` and the
  printed number are as before.
- `Dictation::join` ends the input itself. Without `end_of_input` before it, it waited forever.
- Dropping or joining the driver from one of its own callbacks no longer hangs. It stops the driver.
- `Updates` can be read at any pace. A dictation is no longer abandoned because its updates were not read,
  and `Dropped::ConsumerLag` is gone. An unread `Update::Text` is replaced by the next one of the same dictation, so
  a slow reader sees fewer steps. All other updates wait for it. Dropping `Updates` stops the driver.
- `Updates::recv_sent` is new. It also gives the time when the driver sent an update, however late it is read.
- `Update::Ended` has the `length` of the recording.
- `Snapshot::committed` is an `Arc<str>` and `gaps` an `Arc<[usize]>`, which all views share until the text
  grows. `tentative_gaps` is new, where words are missing because a preview was passed over, and `tentative_with` marks
  them. Live text is also given when all there is to show is a gap.
- When 30 s of pieces that have been cut off await their text, `feed` waits and `push` returns `PushError::Overflow`,
  which ends the dictation going on as interrupted. Before, only audio not yet handled counted. Audio whose text is done
  is released.
- `push` counts each chunk as at least 20 ms of the 30 s that can wait. Losses with no audio between them count as one,
  with the first reason.
- `push` has the new error `PushError::NotAudio`. The samples before the bad one are taken, and the dictation ends
  there as interrupted. `feed` does the same, and returns a `Result` with how many samples it took. `run` refuses
  such audio before it starts anything.
- `Diagnostic::Job` has a `JobInfo` instead of `preview`: the dictation, the piece and the `Phase`. It also says when
  the job started, and has a serial number that tells two jobs for the same range apart. `JobOutcome::Done` has named
  fields, `Failed` has the cause, and `JobOutcome` is no longer `Copy`. `Settings::notes` gets the `JobInfo` too.
- `Diagnostic::VadFailed` is new, for frames of a `Source::Whole` that speech detection failed on.
- `Decoders::preview_options` gives the prepared options of the previews.

Cleaning text, `transcribe`:

- `Cleaner::transcribe` returns a `Cleaned`: the text, the work and why a second decode failed, if it did. Its error is
  the new `transcribe::Error`: bad audio, or the error of the engine. It takes a `roest_whisper::Run` as well as a
  `Cancel`.
- When there is more text than fits in the audio, `Cleaner` no longer decodes again what is known to come out
  the same, and computes the spectrogram once. `Note::TooLong` says with `again` whether there is a second decode.
  `policy::full_context_retry` is gone.
- `vocabulary` makes a prompt of a list of words, as the program does, and `raw_prompt` one of free text. Both refuse
  more than `MAX_PROMPT_BYTES`, 4096 bytes, with a `PromptError`.
- `join` is public: the rule for the space between two pieces of text.
- `policy::PREVIEW_MARGIN` is the margin of previews, apart from that of finals. The value is as before.

Listening, `listen`, `wake` and `vad`:

- Listening for wake words takes about a third of the processor time, and less in digital silence. Scores differ only
  by rounding.
- Speech detection takes less than half the time per frame: 17 us in place of 40 on a Ryzen 5900X, and 56 in place of
  125 on a Xeon E5-1650, which has no AVX2. Probabilities differ only by rounding.
- A submit word no longer takes along most of what was said right before it without a pause. What follows the last
  pause is listened to again without its beginning, and stays if the word is still heard. Very short words can
  still be lost. A lone submit word stays in the recording a little more often, mostly right after the wake word.
- `listen::Observation::SubmitWord` is new. It says what a submit word took with it, or why it stays, with the
  new `listen::SubmitWord` and `listen::WordKept`.
- Submit and cancel words are also heard in the last part of a frame before the audio ends.
- A recording that reaches its longest length without enough speech is dropped as `Dropped::NoSpeech`. A submit
  word still keeps speech of any length.
- A recording without speech ends one detector frame earlier, at `EndpointOptions::no_speech_timeout` in whole frames.
- `Listener::new` and `Listener::open_ended` clear what the detectors have heard before.
- `WakeWords::process` reports a `WordObservation::Chunk` at each hop, for each bad sample and for what is left before
  one or at the end, so one call can give several.
  A bad sample no longer hides the scores of the good audio around it.
- `vad::EndpointOptions::effective` gives the times as they are used, in whole detector frames.
  `vad::Endpointer::silence_left` says how much more silence ends the recording.
- Speech detection is tested for use in a browser. With `vad` as the only feature the crate builds for
  `wasm32-unknown-unknown`, where `vad::Silero::from_bytes` takes the model, and its tests run there too.
- Wake word classifiers are checked more closely, and files that are built differently are refused. So is a wake word or
  Silero file with another Fourier matrix than the usual one, with the new `ModelError::UnknownBasis`, since both now
  compute that transform themselves. The supported versions are the same.
- `Silero::file_fingerprint` returns a `vad::FileFingerprint`, no longer a `u64`. It and `Fingerprint` print as 16
  hexadecimal digits.
- `wake::ThresholdSource::load` also returns the path of the JSON file it looked for.
- `listen::Words` and `vad::FrameBuffer` take any type, and `Words::try_map` loads each word with its role.
  `wake::FrontEnd` is `Clone`, and clones share the models.

Audio, files and errors:

- A sample that is not finite, or is more than 100 times full scale, now means the same everywhere: it is not audio.
  `audio::check` finds the first one, as an `audio::NotAudio` with its position, and `audio::MAX_SAMPLE` is the limit.
  Everything that takes audio refuses it by that rule. Before, wake words, speech detection, transcription and WAV
  files each did something else with such samples. `audio::to_pcm16` only converts, and still has a value for each.
- `vad::Error::Audio` and `vad::FrameError::Audio` say which sample it was. `wav::Writer::write_samples` refuses bad
  samples instead of writing them as silence or full scale, and can go on after it.
- Files are read up to a limit, and only regular ones: 16 MiB for ONNX models, also from memory, and 1 MiB for the
  JSON file. `wav::read` and `wav::parse` give at most 512 MiB of samples, a little over two hours, with the new
  `WavError::TooLarge` beyond that. `wav::read_with_limit` takes another limit. `input::read` is the same reader.
- `wav::Reader` is new. It checks the file first and then reads the samples in blocks.
- `wav::pcm16_header` returns a `Result`, and refuses rates, channels and counts that no header can hold.
  `WavError` has the new variant `InvalidHeader`, which the reader also gives for a byte rate or block
  alignment that does not match the format. A file cut off after its samples is refused as `Truncated`.
- `wav::Writer::new` refuses a file that is not empty. A failed write stays an error for every later call, and
  `wav::WriteFailure` has both errors when the recording could not be repaired either.
- Model errors no longer have their cause in their own text, but as `source`. `{:#}` prints both, and so does the
  new `diagnostic::chain`. `diagnostic::name` and `diagnostic::path` fit foreign names on one line. ONNX errors
  say which tensor and where in the file, so `ModelError::Shape` and `NonFiniteWeight` have an `offset`.

### roest-dictation

- What changed in the two libraries holds for røst too. The text can be typed sooner after you stop, røst uses less of
  the processor while it waits for the wake word, and a submit word no longer takes along most of what you said right
  before it.
- røst opens the microphone after the models are loaded, and says that it is waiting for the wake word only when
  the detector has given its first score, also after the microphone has been gone. It no longer says so after
  each dictation.
- What `ydotool` prints is discarded, since it could contain dictated text. Errors in the config file no longer
  quote the file.
- The next text is typed after an `ydotool` that hung, no longer lost to the wait for it to go away. At most 64
  finished texts wait to be typed.
- røst stops if the part that types fails, instead of listening on without typing.
- After a crash røst types the finished texts that wait before it ends, and says so. They used to be lost.
  `live-test` likewise shows what is finished.
- Ctrl+C still drops the texts that wait, but in a terminal it no longer stops `ydotool` in the middle of one. The log
  says how long that text can take at most, counted from when its typing began. A second Ctrl+C exits at once.
- SIGTERM stops røst in an orderly way, like Ctrl+C. While røst starts, and in the commands that read a file,
  either exits at once. A forced exit is by the signal itself, which a service manager takes for a clean stop.
- A suspend ends the recording, also a short one, and what comes after it is not joined to it. Only one shorter than
  the clocks can be read, normally some microseconds, goes unseen.
- A gap or an unknown flag in the sound server's stream ends the recording, and so do numbers that cannot be sound,
  after which the microphone is opened again.
- Up to 32 ms of sound right before an interruption is no longer lost when røst is behind.
- A microphone that opens but gives no whole frame of sound counts as lost. One that gives no lasting sound is tried
  less and less often, at most 16 seconds apart. One that is gone is still tried every 2 seconds.
- Neither Ctrl+C nor a crash waits any longer for a microphone that is being opened or gives no sound. The sound server
  has 5 seconds for all of the opening, no longer for each step.
- One sound device with an odd name or description no longer hides the others. The log says why a login to the sound
  server failed.
- Relative paths in the variables of PulseAudio are skipped, and a relative `PULSE_COOKIE` is an error. The variables
  are read once, but sockets and cookie files are tried again each time.
- The wake sound must be a regular file of at most 64 MiB, and one with numbers that cannot be sound is refused at the
  start. If the server plays it on another speaker than the chosen one, that is logged.
- The config file must be a regular file of at most 1 MiB, no longer a pipe. The log says which one was read.
- Times in `[vad]` can be at most 300000 ms. The log shows the times that are used, in whole frames.
- An empty device name is an error, and so is a threshold or volume just above 1.
- The JSON file beside a wake word model may hold any other fields, but a cutoff that is not a number from 0 to
  1, or that looks misspelled, is an error.
- røst warns if two words use the same model, and does not start if submit and cancel do.
- `vocabulary` can give at most 4096 bytes of prompt. No second period is added if the last entry ends in a period,
  a question mark or an exclamation mark.
- `ROST_DUMP_WAV` never replaces a file. røst does not start if the name is taken.
- While røst listens, the log and `ROST_DUMP_WAV` are written on threads of their own, so that a stuck terminal or
  disk no longer holds up the microphone. What does not fit in their queues is left out, and counted in the log.
  A panic and a forced exit wait up to a fifth of a second for the last log lines.
- `transcribe` and the `probe-` commands read recordings in blocks, of any length that fits in a WAV file. If reading
  fails late, results can already have been shown.
- `transcribe` prints the text it has and then fails if a part could not be transcribed. `probe-wakeword`
  fails if a configured word never got a score, and `probe-vad` if the recording is too short.
- A command whose output cannot be written, such as into a closed pipe, says so and fails. It used to panic.
- `probe-dictation` prints what was said only with `--show-text`.
- `probe-vad` prints the results of its synthetic signals like the rest, no longer in the log, and also every frame
  judged as speech. The probes say what each time refers to.
- `live-test` shows the text as it comes also while the microphone is silent or gone. It marks words that are missing
  from the live text, says so when there is nothing to type, and draws nothing in a terminal of one or two columns.
- The times in `live-test` no longer include how long the terminal took. "stopped after" is the length of the recording,
  and "final in" the time from its end to the finished text.
- The log says which part of the recording was left out as the submit word, or why the word stays. It used to
  give a missing pause as the reason for everything.
- Log lines about a transcription have the dictation, the piece and whether it was a preview, a final or the warm-up.
  A preview that fails is logged with its cause, and those that follow are counted. The log says how the engine computes.
- A dictation lost to a crashed thread is logged as an error, and failures of speech detection are logged also by
  `transcribe`. Statistics of speech detection and each connection to the sound server are at debug level.
- The README downloads fixed versions of the models, checks them, and never overwrites a `models` folder.

## 0.1.0 - 2026-12-22

Initial release.

### roest-whisper

Whisper speech-to-text in pure Rust, on the CPU, with no dependencies.

- Reads Whisper models in whisper.cpp's GGML format, as q5_0 or without quantization.
- Greedy and beam search, with retries at higher temperatures when a result looks bad.
- Kernels for AVX2 with FMA and for AVX alone, chosen at run time, and plain Rust everywhere else.
- Previews of a recording that is still growing, reusing the work of the one before.
- A transcription can be cancelled at any point.

### roest

What a dictation program needs around the engine, in pure Rust. Each part is a Cargo feature.

- `vad`: Silero speech detection, for live audio and whole clips.
- `wake`: openWakeWord models for wake words, read from their ONNX files.
- `listen`: wake word, recording and end of speech, with optional submit and cancel words.
- `transcribe`: Whisper settings for dictation, and removal of known hallucinations and repetition loops.
- `live`: the whole way from audio to text, with text shown while someone speaks and the final text at the end.
- `wav`: reading and writing 16-bit WAV files.

### roest-dictation

The program `rost`, for Linux: say the wake word, speak Norwegian, and the text is typed into the focused
window.

- Audio through PulseAudio, or PipeWire with `pipewire-pulse`, without linking a sound library.
- Dictations of up to five minutes, transcribed while you speak and typed when you are done.
- Picks up again by itself when the microphone disappears and comes back.
- `live-test` shows the text live instead of typing it, and the `probe-` commands help find out why something
  is not heard.

Known limitation: typing goes through `ydotool`, which by its source (1.0.4) has no keys for "æ", "ø" and "å"
and assumes a US keyboard layout. Version 0.1.8, which older Debian and Ubuntu releases have, also drops text
after such a letter.

### Requirements

Rust 1.97 or newer. The models are downloaded separately and have their own licenses. See the README of
`roest-dictation`.
