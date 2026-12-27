# Changelog

The three crates share one version. Before 1.0 the API can change in any release.

## Unreleased

- Debug formatting in roest-whisper, roest and roest-dictation hides prompts, dictated text,
  token sequences, audio samples and intermediate speech data. Times, lengths and causes of
  failure still show. This changes diagnostic output even for enclosing types such as live
  updates and configuration.

### roest-whisper

- Growing previews reuse convolution rows whose scaled inputs agree bit for bit.
  Attention still sees the whole window. Finals skip the preview cache.
- Retries at different temperatures share decoder rows until they choose different tokens.
  Each retry keeps its own sequence of random draws.
- `GrowingClip::extended` keeps stable spectrogram rows when extending a clip still in use.
  A repeated request scales cached rows as it copies them.
- Decoder workers pack beam histories in parallel. Self-attention shares packed
  panels across beams in any order and scores recent keys in vectors on AVX
  and AVX2. The results stay the same.
- Long prompts and drafts share q5_0 decoder weights across all rows of each
  layer product. Attention divides each query tile by head across the team.
- Decoder workers quantize hidden and attention rows as they finish them for q5_0
  projections. The decoder also reads queries and requested rows in place.
- On AVX2 the encoder and final audio projection share each input broadcast across
  two groups of q5_0 weights. The packed model and the results stay the same.
- The encoder shares convolution work across identical trailing silence and adds positions
  in parallel. The window keeps its full length and the results stay the same.
- A spectrogram checks for cancellation every 1024 frames instead of 3000. Short updates of up to
  32 frames run on the caller alone. Filter spans and Fourier coefficients are prepared once.
- A preview can check the rest of the previous preview after a word changes or the first 32 tokens
  agree. It still chooses every token on the new audio.
- The decoder reads each head of the audio cache contiguously. Both f32 and bf16 keep the same results
  as before for the selected precision.
- Workers sleep when a decoder phase or an encoder band keeps them waiting. Between loops they
  poll for up to 0.25 ms in place of 2 ms. A caller waiting for a phase can now sleep too.
- A clip just longer than 30 s, or a multiple of it, often ended in made-up words. When the last window
  would hold less than a second, the one before now ends earlier, at a pause. This can change other words in
  that window. `Timing::Timed`, `Timing::Untimed`, fixed contexts and previews are as before.
- Beam search keeps its full number of live texts when some of the likeliest tokens end a text. A pause to cut
  at is also found when a quieter place does not qualify. Both can change words.
- Very loud samples no longer upset the search for a pause to cut at. It hears the same samples as the spectrogram, and
  is more precise, which can change words in rare close cases.
- Attention over finite values no longer overflows to infinity.
- Two engines whose cancellation checks use each other no longer wait for each other forever. Nor does a check that
  waits for another thread using the same engine. The engine now asks only while it holds no threads or locks.
- A cancelled transcription stops sooner: the check is also asked during the projection of the audio for the decoder,
  between the convolutions, inside the encoder's layers and before scoring. An ordinary decoder step asks twice, no
  longer once per layer.
- The encoder takes 4 to 7 percent less time on a Ryzen 5900X with 12 threads, with the same results. In windows of
  more than 12 seconds the check is also asked inside the products between two attentions.
- The encoder takes another 4 to 6 percent less time there, and 2 to 6 percent with 6 threads, with the same results.
  Its queries, keys and values are written once, where attention reads them.
- Transcriptions on one engine take turns between two cancellation checks, no longer whenever one lets go of the
  threads. `Run` and `Priority` are new: `Run::urgent(cancel)`, given in place of a `Cancel`, goes before all that is
  not urgent, for example to listen for a word that stops something while a long clip is transcribed. A check of 1.6 s of
  sound beside a long transcription with medium took 0.18 s in place of 0.79 s on a Ryzen 5900X. Without a break
  urgent work gets half the time, so nothing waits for ever. A transcription that waits asks its check every 10 ms.
- Transcriptions of one `GrowingClip` at the same time all reuse its frames. `MelWork::cache_bypassed` is gone.
- A prompt gets the same room with and without timestamps, so previews no longer refuse one that finals take.
- More threads than the pool can count is `Error::Threads` with `worker: 0`, no longer a panic.
- Probabilities are summed more precisely, and no longer depend on how large the model's scores are. In rare
  close cases this changes words, or whether a window counts as silence.
- The decoder's choice of the next token is divided better between the threads and no longer reads all scores twice.
  Probabilities are added up in parts for that, which in very rare close cases can change words.
- When retrying a window in two halves, the decoder stops as soon as one winning text rules out
  the replacement. `Work::recovery_halves` counts both halves even then. Only fallback searches
  that started count towards `fallbacks`.
- A window is no longer replaced by two halves of it if either half was stopped by repetition or a limit.
- The default number of threads follows the CPUs that the thread loading the engine may use, not the main thread.
- `Frames` and `Positions` panic if a sum, difference or conversion does not fit, also in release builds, where
  it used to wrap.
- A very long prompt is refused much faster.
- The engine no longer requires 64-bit atomics. No such target has been tested.
- A character or a space at a timestamp is no longer lost or damaged when a text is cut into segments. A split
  character belongs to the segment where it begins. Spaces go with the next words, or with the last ones. This
  can change the text and which candidate wins.
- A replacement character that the model wrote itself is kept. Only a character cut off at the end is left out.
- `Error::NonFiniteAudio` is new: an overflow in the encoder is an error, no longer ordinary audio or silence.
- Layer normalization keeps small differences in rows with a large common offset. This can change words in rare close cases.
- The loader refuses a file with empty text tokens, other than the one old slot that multilingual models have, and
  a filter bank that is zero everywhere. That one old slot is never written. A text context as long as the prompt,
  which leaves room for one token, is accepted.
- A preview without audio for a window no longer makes the next one forget its words.
- Beam search keeps both ways to end a text at the end of the clip until it knows which of them passes the
  repetition test, and looks for missed speech after either. Before, it could take a good text for a loop, or
  miss speech. Both can change words.
- The loader finds missing, extra and wrongly shaped tensors before it starts threads or reads weights. It refuses
  anything but a regular file, and a model that could need more than 8 GiB for its weights, or just under 2 GiB on
  32-bit systems, counted as if all were `f32`. `ModelError::WeightBudget` and `ModelError::Allocation` are new.
- Paths and foreign tensor names in errors fit on one line.
- `Error::NonFiniteProjection`, `Error::NoSpeechScores` and `Error::SamplingScores` are new. `Error::Scores` is now
  only for greedy and beam search, and `SamplingScores` says at which retry and temperature it went wrong. The row
  in `Scores` no longer depends on whether a preview had words of the last one to go by.
- `Recovery::DecodeFailed` is replaced by variants that say which half of a window failed, and how. `Recovery` is no
  longer `Eq`. The text from before the attempt is kept whatever goes wrong with it, unless the caller cancels.
- Memory that runs out while the weights are packed is `ModelError::Allocation`, and no longer ends the program.
- `OptionError::PromptLength` gives the fewest tokens the text can have if it is too long however it is split.
- `Engine::attempt` and `attempt_range` are new. They give an `Attempt`, which `Attempt::again_in` can try once more
  with another audio context. The `Retry` it gives computes no spectrogram, and takes over windows that are known to
  come out as before. `WindowReport::reused` marks those, and `Work` leaves them out.
- The feature `bench`, which is not for programs, no longer gives out matrices, caches and single operations.
  `bench::Compute::measure` runs one of a fixed set of cases instead. `bench::load` and `bench::Model` are gone.
  `bench::set_tail_policy` returns false for a threshold it does not take, and no longer panics.

### roest

- `wav::Reader` decodes a file in blocks. `live::Dictation::run_blocks` reads them on the
  feeder thread and stops on a read error. Earlier updates still count.
- The listener keeps track of pauses and possible cuts as the piece grows.
- Wake detection reuses embeddings during exact digital silence and scores for unchanged
  classifier windows. Every word still reports on every hop once its window fills.
- Live text can keep whole preview windows after a cut, including the growing window's
  cached mel frames and draft when its start survives. Silence stops repeated previews
  after three silent frames. A finished search for a possible end in a pause shows as
  tentative text, and previews continue after it if speech resumes.
- Dictation releases audio as pieces are transcribed. When 30 seconds of sealed pieces await text,
  `feed` waits and `push` reports overflow, even with room in the mailbox. Dropping `Updates` now stops
  the driver and cancels outstanding work.
- `live::Dictation::start` returns a `Result`. It waits until both threads run, and says which one could not start.
- `live::Dictation::run` is new. It runs audio that is all there, such as a file, and feeds and reads at the same time.
- `live::Updates` can be read at any pace. A dictation is no longer abandoned because its updates were not read,
  and `Dropped::ConsumerLag` is gone. An unread `Update::Text` is replaced by the next one of the same dictation, so
  a slow reader sees fewer steps. All other updates wait for it.
- `live::Updates::recv_sent` is new. It also gives the time when the driver sent an update, however late it is read.
- `live::Update::Ended` has the `length` of the recording.
- A text that is ready no longer waits behind queued audio, up to 30 s of it, or for the end of a long chunk.
  Neither does the next transcription. A cancel also takes effect inside a chunk, so a wake word later in the same
  chunk starts a new dictation.
- `live::Snapshot::committed` is an `Arc<str>` and `gaps` an `Arc<[usize]>`, which all views share until the text
  grows. Live text is put together only when something in it may have changed, no longer after every chunk of audio.
- `live::Dictation::cancel` always works until `Done` is sent, also when the text is ready or audio is waiting.
  The dictation then always ends as `Dropped::Cancelled`.
- `live::StopHandle` replaces the flag `live::Settings::shutdown`. `Settings::stop_handle` gives it. It stops one
  driver at once from any thread, also one that waits for audio or has not started. Setting the flag woke nobody.
  `stopped` says whether the driver was stopped, also by a panic. `Settings` is now made with `default` and then
  changed, no longer written out, and two drivers cannot share a stop.
- Once a stop has returned, no `Done` is sent any more, nor any other update but `Abandoned`. The same goes for
  dropping the driver and for a panic of its threads once it has stopped the driver. A text that was ready could
  still come, and a long chunk could start new dictations.
- `live::Dictation::join` ends the input itself. Without `end_of_input` before it, it waited forever.
- If the closure of `live::Dictation::run` panics, the rest of the audio is no longer handled first.
- `DictationId` differs between listeners, so the id of one driver no longer cancels in another. `get` and the
  printed number are as before.
- `push` counts each chunk as at least 20 ms of the 30 s that can wait. Losses with no audio between them count as one,
  with the first reason.
- Dropping or joining the driver from one of its own callbacks no longer hangs. It stops the driver.
- `Listener::new` and `Listener::open_ended` clear what the detectors have heard before.
- `transcribe::join` is public: the rule for the space between two pieces of text.
- `wav::pcm16_header` returns a `Result`, and refuses rates, channels and counts that no header can hold.
  `WavError` has the new variant `InvalidHeader`, which the reader also gives for a byte rate or block
  alignment that does not match the format. A file cut off after its samples is refused as `Truncated`.
- `wav::Writer::new` refuses a file that is not empty. A failed write stays an error for every later call.
- The final that is begun for a possible end no longer throws away the one begun for the next cut, unless that is
  still running and more silence ends the recording before the cut. One that is done is used if the cut falls there
  after all. With a submit word, a gap in the speech no longer stops the preview that is running, and speech with
  many gaps no longer keeps new ones from starting.
- `transcribe::Cleaner::transcribe` takes a `roest_whisper::Run` as well as a `Cancel`.
- `vad::Endpointer::silence_left` is new.
- Submit and cancel words are also heard in the last part of a frame before the audio ends.
- Live text stays on screen across several cuts until it has been replaced. A preview that fails is not
  repeated on the same audio.
- A segment that only starts and ends with a bracket, such as `[a] keep me [b]`, is no longer left out.
  Removing a repetition loop keeps the spacing of the rest of the text.
- Wake word classifiers are checked more closely, and files that are built differently are refused.
- `live::Decoders::preview_options` gives the prepared options of the previews.
- A cut leaves at least four detector frames behind, so that what follows it can be transcribed. A final shorter
  than 110 ms is padded with silence instead of always coming out empty.
- The final text can come sooner after the end of a dictation. It is made from the audio up to 1.2 s after the last
  sound, however the dictation ends, so the transcription begins in the pause, before the end is certain. More silence
  than that is no longer transcribed, which can change words. `live::Source::Whole` has the same rule, so a program
  that decides itself when someone has finished gains as well. If the pause was not the end, the work is dropped.
- In a pause of 1.2 s live text gets no more previews for silence alone, and shows the last guess without waiting for
  another to confirm it.
- No live text is shown before speech has been detected. The final text still has all of it.
- A recording without speech ends one detector frame earlier, exactly at `EndpointOptions::no_speech_timeout`.
- A sample that is not finite, or is more than 100 times full scale, now means the same everywhere: it is not audio.
  `audio::check` finds the first one, as an `audio::NotAudio` with its position, and `audio::MAX_SAMPLE` is the limit.
  Everything that takes audio refuses it by that rule. Before, wake words, speech detection, transcription and WAV
  files each did something else with such samples. `audio::to_pcm16` only converts, and still has a value for each.
- `live::Dictation::push` has the new error `PushError::NotAudio`. The samples before the bad one are taken, and the
  dictation ends there as interrupted. `feed` returns a `Result` and does the same. `run` refuses such audio before it
  starts anything.
- `transcribe::Cleaner::transcribe` has an error of its own, `transcribe::Error`: bad audio, or the error of the engine.
- `vad::Error::Audio` and `vad::FrameError::Audio` say which sample it was. `wav::Writer::write_samples` refuses bad
  samples instead of writing them as silence or full scale, and can go on after it.
- `vad::FrameBuffer` holds any kind of sample, `f32` unless said otherwise.
- `WakeWords::process` reports a `WordObservation::Chunk` at each hop, for each bad sample and for what is left before
  one or at the end, so one call can give several.
  A bad sample no longer hides the scores of the good audio around it.
- `Silero::file_fingerprint` returns a `vad::FileFingerprint`, no longer a `u64`. It and `Fingerprint` print as 16
  hexadecimal digits.
- `wake::ThresholdSource::load` also returns the path of the JSON file it looked for.
- `live::Snapshot` has `tentative_gaps`, where words are missing because a preview was passed over, and
  `tentative_with` to mark them. Live text is also given when all there is to show is a gap.
- When live text goes on to a new window, it keeps what was shown rather than a correction nobody confirmed.
- A recording that reaches its longest length without enough speech is dropped as `Dropped::NoSpeech`. A submit
  word still keeps speech of any length.
- A submit word no longer takes along most of what was said right before it without a pause. What follows the last
  pause is listened to again without its beginning, and stays if the word is still heard. Very short words can
  still be lost. A lone submit word stays in the recording a little more often, mostly right after the wake word.
- `listen::Observation::SubmitWord` is new. It says what a submit word took with it, or why it stays, with the
  new `listen::SubmitWord` and `listen::WordKept`. `wake::FrontEnd` is `Clone`, and clones share the models.
- Listening for wake words takes about a third of the processor time. Scores differ only by rounding.
- Speech detection takes less than half the time per frame. Probabilities differ only by rounding.
- Both compute the Fourier transform themselves and no longer multiply by the matrix in the model file. A file with
  another matrix is refused, with the new `ModelError::UnknownBasis`. The supported versions are the same.
- `vad::EndpointOptions::effective` gives the times as they are used, in whole detector frames.
- Speech detection is tested for use in a browser. With `vad` as the only feature the crate builds for
  `wasm32-unknown-unknown`, where `vad::Silero::from_bytes` takes the model, and its tests run there too.
- `listen::Words` takes any type, and `Words::try_map` loads each word with its role.
- Files are read up to a limit, and only regular ones: 16 MiB for ONNX models, also from memory, and 1 MiB for the
  JSON file. `wav::read` and `wav::parse` give at most 512 MiB of samples, a little over two hours, with the new
  `WavError::TooLarge` beyond that. `wav::read_with_limit` takes another limit. `input::read` is the same reader.
- Model errors no longer have their cause in their own text, but as `source`. `{:#}` prints both, and so does the
  new `diagnostic::chain`. `diagnostic::name` and `diagnostic::path` fit foreign names on one line. ONNX errors
  say which tensor and where in the file.
- `wav::WriteFailure` has both errors when a failed recording could not be repaired either.
- `transcribe::vocabulary` makes a prompt of a list of words, as the program does, and `transcribe::raw_prompt` one of
  free text. Both refuse more than `MAX_PROMPT_BYTES`, 4096 bytes, with a `PromptError`.
- `live::Diagnostic::Job` has a `JobInfo` instead of `preview`: the dictation, the piece and the `Phase`. `JobOutcome`
  has the cause of a failure and of a failed second decode, and is no longer `Copy`. `Settings::notes` gets the
  `JobInfo` too.
- `live::Diagnostic::Job` also says when the job started, and has a serial number that tells two jobs for the same
  range apart.
- `live::Diagnostic::VadFailed` is new, for frames of a `Source::Whole` that speech detection failed on.
- When there is more text than fits in the audio, `transcribe::Cleaner` no longer decodes again what is known to come
  out the same, and computes the spectrogram once. `transcribe::Note::TooLong` says with `again` whether there is a
  second decode. `transcribe::policy::full_context_retry` is gone.
- `transcribe::Cleaner::transcribe` returns a `Cleaned`: the text, the work and why a second decode failed, if it did.
- `live::Dictation::feed` returns how many samples it took, and sleeps until there is room.
- `transcribe::policy::PREVIEW_MARGIN` is the margin of previews, apart from that of finals. The value is as before.

### roest-dictation

- `transcribe` and all three WAV probes read audio in blocks. A late read error can follow
  results already shown.
- The microphone reader feeds the driver directly. While waiting for a wake word it can send two or
  three frames together, up to the frame containing the next score. The extra 256-frame queue is gone.
- `transcribe` prints the text it has and then fails if a part could not be transcribed. `probe-wakeword`
  fails if a configured word never got a score.
- A suspend ends the recording, also a short one, and what comes after it is not joined to it. Only one shorter than
  the clocks can be read, normally some microseconds, goes unseen.
- røst stops if the part that types fails, instead of listening on without typing.
- What `ydotool` prints is discarded, since it could contain dictated text. Errors in the config file no longer
  quote the file.
- `live-test` shows the text as it comes also while the microphone is silent or gone.
- røst opens the microphone after the models are loaded, and says that it is waiting for the wake word only when
  the detector has given its first score, also after the microphone has been gone. It no longer says so after
  each dictation.
- If a thread of røst crashes, or live text cannot be shown, while the microphone is being opened or opened again,
  røst no longer waits for the microphone before it stops.
- After a crash røst types the finished texts that wait before it ends, and says so. They used to be lost. Ctrl+C
  still drops them. `live-test` likewise shows what is finished.
- `ROST_DUMP_WAV` never replaces a file. røst does not start if the name is taken.
- `probe-dictation` prints what was said only with `--show-text`.
- Ctrl+C in a terminal no longer stops `ydotool` in the middle of a text. A second one exits at once.
- The JSON file beside a wake word model may hold any other fields, but a cutoff that is not a number from 0 to
  1, or that looks misspelled, is an error. So is an empty device name, and a threshold or volume just above 1.
- A microphone that opens but gives no whole frame of sound counts as lost, and is not reopened without a pause.
  Ctrl+C no longer waits for it.
- Up to 32 ms of sound right before an interruption is no longer lost when røst is behind.
- SIGTERM stops røst in an orderly way, like Ctrl+C. While røst starts, and in the commands that read a file,
  either exits at once. A forced exit is by the signal itself, which a service manager takes for a clean stop.
- The next text is typed after an `ydotool` that hung, no longer lost to the wait for it to go away. At most 64
  finished texts wait to be typed.
- A command whose output cannot be written, such as into a closed pipe, says so and fails. It used to panic.
- Times in `[vad]` can be at most 300000 ms. The log shows the times that are used, in whole frames.
- The log says which part of the recording was left out as the submit word, or why the word stays. It used to
  give a missing pause as the reason for everything.
- røst warns if two words use the same model, and does not start if submit and cancel do.
- The config file must be a regular file of at most 1 MiB, no longer a pipe.
- `transcribe` and the `probe-` commands take recordings of any length that fits in a WAV file.
- A gap or an unknown flag in the sound server's stream ends the recording. One device with an odd name or
  description no longer hides the others. The log says why a login to the sound server failed.
- A wake sound that the server plays on another speaker than the chosen one is logged.
- `live-test` marks words that are missing from the live text, and draws nothing in a terminal of one or two columns.
  It says so when there is nothing to type.
- The times in `live-test` no longer include how long the terminal took. "stopped after" is the length of the recording,
  and "final in" the time from its end to the finished text.
- A microphone that opens but gives no lasting sound is tried less and less often, at most 16 seconds apart. One that
  is gone is still tried every 2 seconds.
- Ctrl+C no longer waits for a microphone that is being opened again. The sound server has 5 seconds for all of it,
  no longer for each step.
- If the sound server sends numbers that cannot be sound, the recording ends as interrupted and the microphone is
  opened again. A wake sound with such numbers is refused at the start.
- The wake sound must be a regular file of at most 64 MiB.
- Relative paths in the variables of PulseAudio are skipped, and a relative `PULSE_COOKIE` is an error. The variables
  are read once, but sockets and cookie files are tried again each time.
- The log says which config file was read.
- `probe-vad` prints the results of its synthetic signals like the rest, no longer in the log, and also every frame
  judged as speech. The probes say what each time refers to. `probe-vad` fails if the recording is too short.
- `vocabulary` can give at most 4096 bytes of prompt. No second period is added if the last entry ends in a period,
  a question mark or an exclamation mark.
- While røst listens, the log and `ROST_DUMP_WAV` are written on threads of their own, so that a stuck terminal or
  disk no longer holds up the microphone. What does not fit in their queues is left out, and counted in the log.
  A panic and a forced exit wait up to a fifth of a second for the last log lines.
- Failures of speech detection are logged also by `transcribe`, with their time and number.
- Log lines about a transcription have the dictation, the piece and whether it was a preview, a final or the warm-up.
  A preview that fails is logged with its cause, and those that follow are counted. The log says how the engine computes.
- A dictation lost to a crashed thread is logged as an error. Statistics of speech detection and
  each connection to the sound server are at debug level.
- After Ctrl+C the log says how long the text being typed can take at most, counted from when its typing began.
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
