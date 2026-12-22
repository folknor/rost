# roest

Speech detection, wake words and text while someone speaks, in pure Rust. No C, no C++, no
native libraries. The only dependency is `roest-whisper`, for `transcribe` and thus `live`.

All audio is 16 kHz mono `f32` with a full scale of 1. `audio::from_pcm16` converts 16-bit
samples, dividing by 32768. Models are read from the bytes of their files, which you
download yourself: Silero VAD and openWakeWord as ONNX, Whisper as GGML.

## Features

All are on by default. Each is a module of the same name.

- `vad`: Silero VAD. Speech probabilities per frame, where a recording ends, where to cut it
  and where the speech is in a whole clip.
- `wake`: openWakeWord in Rust. The mel front end, the streaming embeddings and the word
  classifiers.
- `listen` detects wake, submit and cancel words. With `live`, its `Listener` also follows
  the recording and end of a dictation using `vad` and `wake`.
- `transcribe` supplies the tuned Whisper options in `policy`, cleans a clip with `Cleaner`
  and renders the pieces of a recording with `FinalText`. It works without a listener.
- `live` uses `listen` and `transcribe` for text while someone speaks, telling the
  text that will not change apart from the text that may, and the final text at the end.
- `wav`: reading and writing 16 kHz mono PCM-16 WAV files. A `WavError` tells a file in another
  format from one that is damaged.

Nothing in the library logs. A listener can be given an observer, which gets what is worth
reporting. `WakeWords::process` reports all classifications for a chunk together.
Each score has its own end sample, even when the chunk spans several embeddings.
`wake::ThresholdSource::load` reads the classifier's optional JSON sidecar.
Supply a decoder for its optional `probability_cutoff` field. The sidecar wins
over a configured probability, with 0.5 as the fallback.

## Examples

`listener` builds a listener, and `dictate` shows each dictation while it is said and
prints its text when it is over. The paths are where the models happen to be; use your own.

`Dictation` is the one way from audio to text, the same that `rost`, the program in the same
repository, types by. Push audio from the thread that records it: `push` never blocks.
`Dictation` transcribes on threads of its own and gives `Update`s in order. Every dictation
that starts ends once, with `Done` or `Abandoned`. `Done` has the final text piece by piece,
cleaned of known hallucinations and repetition loops as `rost` types it, and the text last
shown before the end, since the two can differ. `Source::Whole` makes a whole file one
dictation, with no wake word. For each gap, `FinalText::failures()` gives the piece index
(starting at zero) and the Whisper error.

Keep sending new audio after `PushError::Overflow`. Stop on `PushError::Stopped`. A panic in
either driver thread sets `Settings::shutdown`, abandons open dictations and closes the
update stream. Joining or dropping the driver propagates the panic. If the microphone can
go quiet, check the shared shutdown flag between attempts to read or reopen it.

Every update carries a `DictationId` assigned by the listener. Pass that ID to
`Dictation::cancel` to withdraw a dictation still awaiting its final text.
`Ended` gives the `Kept` reason, including whether a submit word was removed.
`Abandoned` gives the `Dropped` reason. Call `Dictation::lost()` at an audio
interruption. The listener keeps qualified speech, clears word history and
starts the VAD afresh on the next wake.

```rust,no_run
use std::sync::Arc;

use roest::listen::{Listener, WakeWords, Word, Words};
use roest::live::{Decoders, Dictation, PreviewPolicy, PushError, Settings, Source, Update};
use roest::vad::{EndpointOptions, Silero};
use roest::wake::{FrontEnd, ThresholdSource};
use roest_whisper::{Engine, EngineOptions, Language, TranscribeOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn listener() -> Result<Listener> {
    let read = std::fs::read;
    let front_end = FrontEnd::load("models/wake_word")?;
    let wake = Word::from_bytes(
        "hey_jarvis",
        &read("models/wake_word/hey_jarvis_v0.1.onnx")?,
        ThresholdSource::Default.value(),
    )?;
    // Use the submit and cancel fields of Words for optional ending words.
    let words = WakeWords::new(front_end, Words::wake_only(wake));
    let vad = Silero::from_bytes(&read("models/vad/silero_vad.onnx")?)?.stream();
    // About two seconds of silence after speech end a dictation, and five minutes in any case.
    Ok(Listener::new(words, vad, EndpointOptions::default()))
}

fn dictate(microphone: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let engine = Engine::load(
        "models/stt/nb-whisper-small-q5_0.bin".as_ref(),
        &EngineOptions::default(),
    )?;
    let options = TranscribeOptions::new(Language::NORWEGIAN);
    // Pass None for committed text alone. The preview margin and wait for
    // agreement affect only what is shown while someone speaks.
    let previews = Some(PreviewPolicy::default());
    let decoders = Arc::new(Decoders::new(Arc::new(engine), options, previews)?);
    let source = Source::Listener(listener()?);
    let (mut dictation, updates) = Dictation::start(source, decoders, Settings::default());

    // Updates come while the audio goes in, so read them on a thread of their own.
    let shown = std::thread::spawn(move || {
        for update in &updates {
            match update {
                Update::Started { id } => println!("dictation {id}"),
                Update::Text { view, .. } => println!("{} | {}", view.committed, view.tentative),
                // A piece whose text failed shows as the mark.
                Update::Done { id, text, shown } => {
                    for (piece, error) in text.failures() {
                        eprintln!("{id} piece {piece} failed: {error}");
                    }
                    println!("{id}: {}", text.render("[...]"));
                    if let Some(shown) = shown {
                        println!("{id} was shown as: {} {}", shown.committed, shown.tentative);
                    }
                }
                Update::Abandoned { id, reason } => println!("{id} abandoned: {reason}"),
                Update::Cut { .. } | Update::Ended { .. } => {}
            }
        }
    });
    for chunk in microphone {
        match dictation.push(&chunk) {
            Ok(()) => {}
            Err(PushError::Overflow) => eprintln!("audio lost"),
            Err(PushError::Stopped) => break,
        }
    }
    dictation.end_of_input();
    dictation.join();
    shown.join().ok();
    Ok(())
}
```

## Notices

Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` lists them with their
copyright notices, and has to go along with every copy, also one compiled into a program.
