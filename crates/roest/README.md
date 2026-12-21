# roest

Speech detection, wake words and text while someone speaks, in pure Rust. No C, no C++, no
native libraries. The only dependency is `roest-whisper`, for the `live` feature.

All audio is 16 kHz mono `f32`. Models are read from the bytes of their files, which you
download yourself: Silero VAD and openWakeWord as ONNX, Whisper as GGML.

## Features

All are on by default. Each is a module of the same name.

- `vad`: Silero VAD. Speech probabilities per frame, where a recording ends, where to cut it
  and where the speech is in a whole clip.
- `wake`: openWakeWord in Rust. The mel front end, the streaming embeddings and the word
  classifiers.
- `listen`: the listener. Wake word, recording and end of a dictation, from `vad` and `wake`.
  It hands you the audio of each dictation in pieces that fit Whisper's window.
- `live`: text while someone speaks, from `vad` and `roest-whisper`. Tells the text that will
  not change apart from the text that may.
- `wav`: reading and writing PCM-16 WAV files.

Nothing in the library logs. A listener can be given an observer, which gets what is worth
reporting.

## Examples

`listener` builds a listener, `final_text` writes what is said once each dictation is
over, and `live_text` shows it while it is said. The paths are where the models happen to
be; use your own.

`Listener` gives you audio: transcribe each piece when it comes, and the rest when the
dictation is over. Its handler runs on the thread that feeds the audio, so a real program
sends the audio to another thread to transcribe. `rost`, the program in the same
repository, does.

`LiveListener` follows the listener's own recording. It hands out jobs: previews of the text
so far, and the final text of each piece. Run them where you like and give back the results.
`Cleaner` gives the final text without known hallucinations and repetition loops, as `rost`
types it. `filter::preview_text` does the same for a preview, so a hallucination does not
flash up while someone speaks. Their observer gets what they did.

```rust,no_run
use roest::listen::{EmbeddingExtractor, Event, Listener, WakeWords, Word};
use roest::live::filter::{self, Cleaner};
use roest::live::{Job, ListenerEvent, LiveListener};
use roest::vad::{EndpointOptions, Silero, Threshold};
use roest_whisper::{Cancel, Engine, EngineOptions, Language, TranscribeOptions};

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

fn final_text(microphone: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let mut listener = listener()?;
    let engine = Engine::load(
        "models/stt/nb-whisper-small-q5_0.bin".as_ref(),
        &EngineOptions::default(),
    )?;
    let options = engine.prepare_options(TranscribeOptions::new(Language::NORWEGIAN))?;
    let mut text = String::new();
    for chunk in microphone {
        listener.process(&chunk, |event| {
            let audio = match event {
                Event::Started { .. } => return true,
                Event::Piece(piece) => piece.audio,
                Event::Finished { audio, .. } => audio,
                Event::Abandoned { .. } => {
                    text.clear();
                    return true;
                }
            };
            match engine.transcribe(&audio, &options, Cancel::never()) {
                Ok(report) => text.push_str(&report.transcript.text()),
                // Returning false drops the dictation.
                Err(_) => return false,
            }
            true
        });
    }
    Ok(())
}

fn live_text(microphone: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let engine = Engine::load(
        "models/stt/nb-whisper-small-q5_0.bin".as_ref(),
        &EngineOptions::default(),
    )?;
    let options = TranscribeOptions::new(Language::NORWEGIAN);
    let preview = Job::prepare_preview(&engine, &options)?;
    let cleaner = Cleaner::new(&engine, &options)?;
    let final_decode = engine.prepare_options(options)?;

    let mut live = LiveListener::new(listener()?);
    for chunk in microphone {
        live.process(&chunk, |event| {
            if let ListenerEvent::Started { dictation_id } = event {
                println!("dictation {dictation_id}");
            }
            true
        });
        // One job at a time, here on this thread. A real program uses a worker.
        if let Some(job) = live.job() {
            if job.is_preview() {
                // Previews get the same filters, without the second decode.
                match job.run((&engine, &final_decode), (&engine, &preview), Cancel::never()) {
                    Ok(report) => {
                        let text = filter::preview_text(&report.transcript, &mut |_| {});
                        live.apply_preview(&job, &report.transcript, text);
                    }
                    Err(_) => live.retry(&job),
                }
            } else {
                // Finals are cleaned as `rost` cleans what it types.
                let cancel = Cancel::never();
                match cleaner.final_text(&job, &engine, &final_decode, cancel, &mut |_| {}) {
                    Ok(text) => live.apply_final(&job, text),
                    Err(_) => live.fail_final(&job),
                }
            }
        }
        if let Some(now) = live.snapshot() {
            println!("{} | {}", now.committed, now.tentative);
        }
        while let Some(finished) = live.pop_finished() {
            // A piece whose text failed shows as the mark.
            println!("{}", finished.live.snapshot().committed_with("[...]"));
        }
    }
    Ok(())
}
```

## Notices

Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` lists them with their
copyright notices, and has to go along with every copy, also one compiled into a program.
