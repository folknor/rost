# roest

Speech detection, wake words and text while someone speaks, in pure Rust. No C, no C++, no
native libraries. The only dependency is `roest-whisper`, for `transcribe` and thus `live`.

All audio is 16 kHz mono `f32`. Models are read from the bytes of their files, which you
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
- `wav`: reading and writing PCM-16 WAV files.

Nothing in the library logs. A listener can be given an observer, which gets what is worth
reporting.

## Examples

`listener` builds a listener, and `dictate` shows each dictation while it is said and
prints its text when it is over. The paths are where the models happen to be; use your own.

`Dictation` is the one way from audio to text, the same that `rost`, the program in the same
repository, types by. Push audio from the thread that records it: `push` never blocks.
`Dictation` transcribes on threads of its own and gives `Update`s in order. Every dictation
that starts ends once, with `Done` or `Abandoned`. `Done` has the final text piece by piece,
cleaned of known hallucinations and repetition loops as `rost` types it, and the text last
shown before the end, since the two can differ. `Source::Whole` makes a whole file one
dictation, with no wake word.

```rust,no_run
use std::sync::Arc;

use roest::listen::{EmbeddingExtractor, Listener, WakeWords, Word};
use roest::live::{Decoders, Dictation, Settings, Source, Update};
use roest::vad::{EndpointOptions, Silero, Threshold};
use roest_whisper::{Engine, EngineOptions, Language, TranscribeOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn listener() -> Result<Listener> {
    let read = std::fs::read;
    let extractor = EmbeddingExtractor::from_bytes(
        &read("models/wake_word/melspectrogram.onnx")?,
        &read("models/wake_word/embedding_model.onnx")?,
    )?;
    let wake = Word::from_bytes(
        "hey_jarvis",
        &read("models/wake_word/hey_jarvis_v0.1.onnx")?,
        0.5,
    )?;
    // Optional submit and cancel words go in place of the two Nones.
    let words = WakeWords::new(extractor, wake, None, None);
    let vad = Silero::from_bytes(&read("models/vad/silero_vad.onnx")?)?.stream();
    let endpoint = EndpointOptions {
        threshold: Threshold::default(),
        silence_ms: 2000,
        min_speech_ms: 250,
        no_speech_timeout_ms: 5000,
        max_ms: 300_000,
    };
    Ok(Listener::new(words, vad, endpoint))
}

fn dictate(microphone: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let engine = Engine::load(
        "models/stt/nb-whisper-small-q5_0.bin".as_ref(),
        &EngineOptions::default(),
    )?;
    let options = TranscribeOptions::new(Language::NORWEGIAN);
    // With previews, so that there is text while someone speaks.
    let decoders = Arc::new(Decoders::new(Arc::new(engine), options, true)?);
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
        // Refused only if the audio comes faster than it is handled.
        dictation.push(&chunk).ok();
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
