# roest

The parts of a voice dictation program, in pure Rust: speech detection, wake words, and Whisper
text while someone speaks. Use one part alone, or `live`, which runs them all from audio to text.

- Everything runs on the CPU. No C, no C++, no ONNX Runtime, no native libraries. The only
  dependency is [`roest-whisper`](https://crates.io/crates/roest-whisper), and only for
  `transcribe` and `live`.
- You bring the audio. The crate opens no microphone and does not resample: everything takes
  16 kHz mono `f32` samples with a full scale of 1. `audio::from_pcm16` converts 16-bit samples. A
  sample that is not finite, or is more than 100 times full scale, is refused by whatever takes audio,
  and `audio::check` finds the first one. Another rate, or more channels than one, cannot be told
  from the samples, so check that where you open the source.
- You bring the models, see [below](#models). None are included and nothing is downloaded.

It was made for [`roest-dictation`](https://crates.io/crates/roest-dictation), a program that
types Norwegian speech into the focused window. The language is yours to choose, but the
transcription defaults were tuned on Norwegian.

## Getting started

```toml
[dependencies]
roest = "0.2"

# Without these, a debug build is far too slow for live audio.
[profile.dev.package.roest]
opt-level = 3
[profile.dev.package.roest-whisper]
opt-level = 3
```

It needs Rust 1.97 or newer. Before 1.0 the API can change in any release, so write
`roest = "=0.2.0"` if an update must not break your build.

## Features

All are on by default. Each is a module of the same name. For one part alone, turn the defaults
off, as in `roest = { version = "0.2", default-features = false, features = ["vad"] }`.

| Feature | What it does | Also turns on |
|---|---|---|
| `vad` | Silero VAD: how likely each 32 ms of audio is speech, where the speech is in a clip, and when a speaker is done | |
| `wake` | openWakeWord: hears wake words in a stream of audio | |
| `listen` | `WakeWords`: a wake word with optional submit and cancel words. With `live` also `Listener`, which follows a dictation from the wake word to its end | `vad`, `wake` |
| `transcribe` | Whisper settings for dictation in `policy`, and `Cleaner`, which turns a clip into text without known hallucinations and repetition loops | |
| `live` | `Dictation`: audio in, text out while someone speaks, and the final text at the end | `listen`, `transcribe` |
| `wav` | Reads and writes 16 kHz mono PCM-16 WAV files | |

With `transcribe`, the engine is there as `roest::roest_whisper`, so you need not depend on it
yourself.

## Models

| For | File |
|---|---|
| `vad` | `silero_vad.onnx` from [Silero VAD](https://github.com/snakers4/silero-vad), version 5.0 to 6.3. The file of that name in openWakeWord's releases is older and is refused |
| `wake` | `melspectrogram.onnx`, `embedding_model.onnx` and one classifier for each word, such as `hey_jarvis_v0.1.onnx`, from [openWakeWord 0.5.1](https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1) |
| `transcribe` | A Whisper model in whisper.cpp's GGML format, as q5_0 or without quantization. Others, such as q5_1 and q8_0, are refused. For Norwegian there is [nb-whisper](https://huggingface.co/NbAiLab/nb-whisper-small) (`ggml-model-q5_0.bin`), for other languages the [models of whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) |

The networks are written in Rust and only their weights come from the files, so another network
is refused when it is loaded. A word classifier must have two hidden layers with layer
normalization, as Hey Jarvis and the
[community collection](https://github.com/fwartner/home-assistant-wakewords-collection) do.

Files are read up to a limit, and only regular files, so a pipe is refused: 16 MiB for an ONNX
model, 1 MiB for the JSON file beside a classifier. `wav::read` and `wav::parse` give at most
512 MiB of decoded samples, a little over two hours. `wav::read_with_limit` takes a limit of your
own. `wav::Reader` checks the container first and reads the samples in blocks.
`input::read` reads other files up to a byte limit.

The models have their own licenses. openWakeWord's pretrained words, Hey Jarvis among them, are
under CC BY-NC-SA 4.0, which does not allow commercial use.

## Finding speech in a clip

Requires `vad` and `wav`.

```rust,no_run
use std::time::Duration;

use roest::vad::{ClipOptions, Silero};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let audio = roest::wav::read("recording.wav".as_ref())?;
    let silero = Silero::load("models/silero_vad.onnx".as_ref())?;
    // No range is longer than this. Longer speech is divided, at a pause of at least 96 ms if
    // there is one in the allowed part of the range, and otherwise perhaps inside a word.
    let options = ClipOptions::new(Duration::from_secs(28));
    for range in silero.speech(&audio, &options)? {
        println!("speech in samples {range:?}");
    }
    Ok(())
}
```

For audio that is still arriving, feed `Silero::stream` and let an `Endpointer` say when the
speaker is done.

## A file to text

Requires `live` and `wav`.

`Source::Whole` makes everything you feed it one dictation, with no wake word. It can be longer than
the 30 seconds Whisper hears at a time. At 28 seconds the driver looks for a cut from frame 312
(9.984 seconds) on, leaving at least four frames for the next piece. It prefers a pause of at
least three quiet frames (96 ms). Without one it may cut through a word. The last piece can be
shorter. Changing the final search options leaves those boundaries in place.

The final text is made from the audio up to 1.2 s after the last sound. So its transcription begins in a
pause that may turn out to be the end, and the text is there sooner once it is, also with `Source::Whole`,
where your program decides when that is. If it was not the end, that work is dropped. With pauses in the
speech, the worker is therefore busy more often than there are pieces.

For a list like the program's `vocabulary`, set `Policy::prompt` with
`roest::transcribe::vocabulary(&["Varhaug", "Vigrestad"])?`. This gives the model the same
prompt as `roest::transcribe::raw_prompt("Varhaug, Vigrestad.")?`. Both check the 4096-byte
limit before the engine checks how many tokens fit.

```rust,no_run
use std::ops::ControlFlow;
use std::sync::Arc;

use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::roest_whisper::{Engine, EngineOptions, Language};
use roest::transcribe::policy::Policy;
use roest::vad::{Silero, Threshold};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::load("models/ggml-small.bin".as_ref(), &EngineOptions::default())?;
    let options = Policy { language: Language::ENGLISH, ..Policy::default() }.options();
    // None: no previews, since nobody is watching.
    let decoders = Arc::new(Decoders::new(Arc::new(engine), options, None)?);
    let source = Source::Whole {
        vad: Silero::load("models/silero_vad.onnx".as_ref())?.stream(),
        threshold: Threshold::default(),
    };
    let mut audio = roest::wav::Reader::open("recording.wav".as_ref())?;
    let mut result = Err("the recording is empty".to_owned());
    // It feeds the audio on a thread of its own while the closure gets the updates.
    Dictation::run_blocks(source, decoders, Settings::default(), |out| audio.read_samples(out), |update| {
        match update {
            Update::Done { text, .. } => result = Ok(text.render("[...]")),
            Update::Abandoned { reason, .. } => result = Err(format!("no text: {reason}")),
            _ => {}
        }
        ControlFlow::Continue(())
    })?;
    println!("{}", result?);
    Ok(())
}
```

If you feed a file yourself with `feed`, you can read the updates at the same time or afterwards.

## Dictation from a microphone

Requires `live`.

`listener` waits for "Hey Jarvis" and follows what is said after it. `dictate` shows the text while
someone speaks, and prints the final text when they stop.

```rust,no_run
use std::sync::Arc;

use roest::listen::{Listener, WakeWords, Word, Words};
use roest::live::{Decoders, Dictation, PreviewPolicy, PushError, Settings, Source, Update};
use roest::roest_whisper::{Engine, EngineOptions, Language};
use roest::transcribe::policy::Policy;
use roest::vad::{EndpointOptions, Silero};
use roest::wake::{Classifier, FrontEnd, ThresholdSource};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn listener() -> Result<Listener> {
    // The directory with melspectrogram.onnx and embedding_model.onnx.
    let front_end = FrontEnd::load("models/wake_word")?;
    let wake = Word::new(
        "hey_jarvis",
        Classifier::load("models/wake_word/hey_jarvis_v0.1.onnx")?,
        // 0.5. A lower threshold hears the word more readily.
        ThresholdSource::Default.value(),
    );
    // Set the submit and cancel fields of Words to end a dictation by a word.
    let words = WakeWords::new(front_end, Words::wake_only(wake));
    let vad = Silero::load("models/silero_vad.onnx".as_ref())?.stream();
    // Two seconds of silence after speech end a dictation, and five minutes in any case.
    Ok(Listener::new(words, vad, EndpointOptions::default()))
}

/// `microphone` gives 16 kHz mono audio in chunks of any size.
fn dictate(microphone: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let engine = Engine::load(
        "models/nb-whisper-small-q5_0.bin".as_ref(),
        &EngineOptions::default(),
    )?;
    let options = Policy { language: Language::NORWEGIAN, ..Policy::default() }.options();
    // With None instead, text shows only once a piece of up to 28 seconds is done.
    // The final text is the same.
    let previews = Some(PreviewPolicy::default());
    let decoders = Arc::new(Decoders::new(Arc::new(engine), options, previews)?);
    let source = Source::Listener(listener()?);
    let (mut dictation, updates) = Dictation::start(source, decoders, Settings::default())?;

    // Updates come while the audio goes in, so read them on a thread of their own.
    let show = move || {
        for update in &updates {
            match update {
                Update::Started { id } => println!("{id}: listening"),
                // The committed text will not change any more. The tentative text may.
                Update::Text { id, view } => {
                    // The mark goes where words are missing because a piece or preview failed.
                    let (committed, tentative) =
                        (view.committed_with("[...]"), view.tentative_with("[...]"));
                    println!("{id}: {committed} | {tentative}");
                }
                Update::Ended { id, reason, length } => {
                    println!("{id}: stopped listening after {length:.1?}: {reason}");
                }
                Update::Done { id, text, .. } => {
                    for (piece, error) in text.failures() {
                        eprintln!("{id}: piece {piece} failed: {error}");
                    }
                    // A piece that failed shows as the mark.
                    println!("{id}: {}", text.render("[...]"));
                }
                Update::Abandoned { id, reason } => println!("{id}: no text: {reason}"),
                Update::Cut { .. } => {}
            }
        }
    };
    std::thread::scope(move |scope| {
        let shown = std::thread::Builder::new().spawn_scoped(scope, show)?;
        for chunk in microphone {
            match dictation.push(&chunk) {
                Ok(()) => {}
                Err(PushError::Overflow) => eprintln!("audio lost"),
                Err(PushError::NotAudio(error)) => eprintln!("bad audio: {error}"),
                Err(PushError::Stopped) => break,
            }
        }
        dictation.end_of_input();
        dictation.join();
        shown.join().expect("display thread panicked");
        Ok(())
    })
}
```

What to know when you build on it:

- `Dictation::start` waits for both threads to start. An error names the thread and gives the
  system's reason.
- `push` never blocks, so you can call it from the thread that records. Up to 30 seconds can
  wait in the mailbox, counting each nonempty chunk as at least 20 ms. Once 30 seconds
  of sealed pieces await transcription, `push` also reports overflow and `feed` waits.
  This counts at least 20 ms per finished dictation. Already accepted audio still goes through.
- Every dictation that starts ends once, with `Done` or `Abandoned`. The next one can start while
  the text of the last is still being made, and final texts come in the order the dictations ended.
- Read the updates at any pace. The driver does not wait until one is read, and a dictation is never
  lost because its updates were not. `Text` is always the whole text so far. If you have not read one
  before the next of the same dictation comes, you only get the newer one. All other updates wait for
  you. Dropping `Updates` stops the driver and cancels outstanding work.
- To time the updates, use `Updates::recv_sent`, which also gives the time when the driver sent each. The
  time when you read one says more about your reader. How long a recording was is in `Update::Ended`.
- `Done` also has the text last shown before the end. The final text can differ from it, since it
  comes from a more thorough search.
- `Dictation::cancel` drops a dictation by its `id`, until its `Done` is sent, also when audio is
  waiting or the text is ready. It is never refused, and the dictation then ends as `Cancelled`. An
  `id` of another driver does nothing.
- After `PushError::Overflow`, keep pushing new audio. After `PushError::Stopped`, stop.
- After `PushError::NotAudio`, the samples before the bad one were taken and the rest was not. The audio
  counts as interrupted there. If a microphone gives such samples, opening it again can help, since a
  filter on the way may be stuck on them.
- Call `Dictation::lost` when the microphone was interrupted. The dictation going on ends there and
  keeps its text if there was enough speech in it. Consecutive losses, including overflow and bad
  samples, count as one gap with the first cause.
- `Dictation::join` ends the input itself and waits until every dictation has ended.
- To stop at once, drop the `Dictation`. What is not done is abandoned. Dropping waits for the
  driver's threads. To stop without waiting, or from another thread, take a `StopHandle` with
  `Settings::stop_handle` before you give the settings to the driver. Once `StopHandle::stop`
  returns, no `Done` is sent any more, nor anything else but `Abandoned` for the dictations that had
  started. Updates sent before can still be read. Each driver has settings and a stop of its own.
- If one of its threads panics, the open dictations are abandoned, the updates end, and `join` or
  dropping the `Dictation` passes the panic on. `StopHandle::stopped` is then true too: check it if
  your microphone can go quiet, since `push` cannot tell you while you are not calling it.
- If another thread reads the updates, a panic passed on to the main thread can end the program
  before the reader finishes handling a `Done` already sent. In the example, `std::thread::scope`
  waits for the reader even if `dictation.join()` panics. Move the driver into the scope so that
  even on an early return it drops and ends the updates before the scope waits for the reader.
- A listener observer and `Settings::notes` run on the driver's own threads. Never wait for
  updates or feed a file from either callback. Dropping or joining there stops the driver
  without waiting, so it cannot pass on a later panic. Join from another thread to wait. After a
  stop, callbacks can still come from the audio or the transcription being handled.
- `Settings::diagnostics` gets one `Diagnostic::Job` for every transcription, previews among them,
  though after a stop those of the last one or two can be missing. The `Diagnostic::Job`
  says which dictation and piece it was for, whether it was a preview, a guess at a coming cut or a
  final, and how it went, with the cause if it failed. `Settings::notes` gets the same `JobInfo` with
  what the cleaner did. A preview that fails shows only here and as a gap in the text. The channel is
  yours: what finds it full is left out and counted by `Dictation::diagnostics_dropped`.
- With `Source::Whole`, `Diagnostic::VadFailed` tells of frames that speech detection failed on. Set
  an observer on `Listener::open_ended` instead if you cannot afford to miss any.
- Nothing is logged. `Listener::with_observer` gives you every wake word score and speech
  probability, for finding out why a word is not heard. Do not follow dictations by it. It is called
  before the updates for the same audio are sent, and a dictation that ends by `Dictation::cancel` or by
  a stop can have a `RecordingStarted` without a `RecordingEnded`. `Update::Done` and
  `Update::Abandoned` are the endings to follow.
- A submit word keeps the dictation however short the speech in it is. The word itself is left out
  if it can be told apart: what follows the last pause of a third of a second counts as the word if
  it is at most about two seconds long, and if the word is heard in that alone but no longer when
  the beginning is silenced. In doubt the word stays. That keeps most of what is said right before
  the word, but it is no proof: very short words can go with it, and at worst about two seconds of
  speech. `Observation::SubmitWord` tells an observer what was left out, or why the word stays. A
  dictation that ends at its longest length or because audio was lost needs
  `EndpointOptions::min_speech`.

`Cleaner`, and thus `live`, leaves out segments that are only a phrase Whisper is known to make up
from silence, such as "Thank you." and "Takk for at du så på.", also when someone really said it.

## License

MIT. Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in the crate lists them
with their copyright notices, and has to go along with every copy, also one compiled into a program.
