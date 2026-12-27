# roest-whisper

Whisper speech-to-text on the CPU, in pure Rust with zero dependencies. No C, no C++, no BLAS, no GPU.

It reads Whisper models in whisper.cpp's GGML format and turns 16 kHz mono `f32` audio into text with
timestamps. It does greedy and beam search, retries a result that looks bad, and can give previews of a
recording that is still growing.

What it does not do:

- Read audio files, resample, or record from a microphone.
- Detect speech. Whisper often makes up words for silence and noise, so leave those out. The crate
  [`roest`](https://crates.io/crates/roest) has voice detection, wake words and live dictation on top of
  this one.
- Detect the language, or translate. You say which language is spoken, and get text in it.
- Give timestamps for single words. They are for segments.

The API can change in any release before 1.0.

## Getting a model

The file must be in the older GGML format, not GGUF, and either q5_0 or not quantized (`f16` or `f32`).
Each self-attention query, key and value weight triple must be all q5_0 or all floating point.
The same holds for each decoder cross-attention key and value pair, even with `WeightFormat::F32`.
Groups may differ across layers, and f16 and f32 can mix within a group.
**Other quantizations, such as q5_1 and q8_0, do not load.**

Loading checks the whole file and refuses what the engine cannot use: a vocabulary size that no
Whisper model has, an audio context other than 30 seconds, a text context too short for the prompt,
tensors that are missing, extra, of another shape or with values that are not finite, text tokens
without text, and a filter bank that is zero everywhere. What each tensor says about its type
decides. The default type in the file's header is not used.

The file must be a regular file, not a pipe. Before it reads any weights, the engine refuses a model
that could need more than 8 GiB for them (`ModelError::WeightBudget`), counted from the sizes in the
header as if every weight were `f32`. The largest Whisper models fit. On 32-bit systems the limit is
just under 2 GiB, which keeps out medium and large also as q5_0. If memory for the weights cannot be
reserved, while the file is read or while they are packed, loading fails with
`ModelError::Allocation`. Linux often grants more memory than there is, and may then end the program
later instead.

- For Norwegian, [nb-whisper](https://huggingface.co/NbAiLab/nb-whisper-small) from the National Library of
  Norway: `ggml-model-q5_0.bin`. The engine is developed and tested with these models, mostly
  small and medium.
- For other languages, [OpenAI's models as converted for whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp).
  Take a file without a quantization in its name, such as `ggml-small.bin`, or one that ends in `-q5_0.bin`,
  such as `ggml-large-v3-turbo-q5_0.bin`. They have the same format, but are not part of our tests.

## Example

```rust,no_run
use std::path::Path;

use roest_whisper::{BeamWidth, Cancel, Engine, EngineOptions, Language, TranscribeOptions};

fn main() -> roest_whisper::Result<()> {
    let engine = Engine::load(Path::new("ggml-model-q5_0.bin"), &EngineOptions::default())?;
    let options = engine.prepare_options(TranscribeOptions {
        beam: BeamWidth::try_from(5)?,
        ..TranscribeOptions::new(Language::NORWEGIAN)
    })?;

    // Put your recording here: 16 kHz mono, of any length. This is a second of silence.
    let samples: Vec<f32> = vec![0.0; 16_000];
    let report = engine.transcribe(&samples, &options, Cancel::never())?;
    for segment in &report.transcript.segments {
        println!("{:?} to {:?}:{}", segment.start, segment.end, segment.text);
    }
    println!("{}", report.transcript.text());
    Ok(())
}
```

`Language::from_code` takes Whisper's code for any other language, such as `de`.

Samples are normally from -1 to 1, but the engine has no full scale and refuses none. Louder audio is heard as
it is, and a sample that is not finite counts as zero. If you would rather find out, check them first.

**Build with optimizations.** Without them a transcription can take minutes. Use `cargo run --release`, or
put this in the `Cargo.toml` of your program, at the root of the workspace:

```toml
[profile.dev.package.roest-whisper]
opt-level = 3
```

## Options

`TranscribeOptions::new` gives greedy decoding, with whisper.cpp's thresholds and temperature retries. A
wider beam, as in the example, compares more candidate texts and takes longer. Preparing the options checks
them against the model once. Keep the result and use it for every clip, on the engine that made it.

- `prompt` is text the model reads first, to encourage names and spellings.
- `audio_context` is how much of Whisper's 30 second window to compute. The default is all of it, also for a
  short clip. `AudioContext::Fit { margin: Positions::new(100), minimum: None }` computes only the audio and
  two seconds more. That is faster for short clips, but can change the text, and very short clips can end in
  repetition.
- With the default `Timing::Recover`, a 30 s window that would leave 11 to 99 complete 10 ms frames
  can end earlier at a pause, giving the last window several seconds of audio. Without a suitable
  pause the short window remains. This applies to `Full` and `Fit` contexts. The engine can retry
  a window in two halves if its text ends long before the sound does. `Timing::Timed` leaves out
  both steps. `Timing::Untimed` also leaves out the timestamps, for one segment per window. Both can
  limit the tokens per window.
- `fallback` is the temperatures for the retries. `TemperatureLadder::OFF` turns them off.

An `Engine` can be shared between threads. `Cancel::when` stops a transcription early. The transcription
waits for its check, which can use the engine itself or wait for another thread that does.

Transcriptions on one engine take turns, some milliseconds each. For short work that must not wait for a
long transcription, pass `Run::urgent(cancel)` where a `Cancel` goes. It goes first from the next turn on,
unless urgent work has already had a second more than the rest that waits. See `Priority::Urgent`. The order
changes no text.

With options that were prepared by the same engine, a transcription can fail in these ways:

| Error | What happened |
|---|---|
| `Cancelled` | The caller asked to stop |
| `Options(ClipRange)` | The range is not in the `GrowingClip` |
| `NonFiniteAudio` | The encoder's output overflowed |
| `NonFiniteProjection` | The audio overflowed on its way into the decoder |
| `NoSpeechScores` | The scores gave no probability of silence |
| `Scores` | Greedy or beam search got scores it cannot rank |
| `SamplingScores` | A retry at a higher temperature did. It says which |

An overflow is an error rather than made-up text, and the engine can be used again after it. Options of
another engine give `Options(WrongEngine)`.

A window can be tried again in two halves, see `Timing::Recover` above. If that attempt fails, the text
from before it is kept, and `WindowReport::recovery` says which half failed and how. For an error that
should not happen there, `Recovery::Unexpected`, it gives only the kind. Only `Cancelled` gets through.

An error does not repeat its cause in its own text. Print the whole chain of `source()`, or you will not see
why a model file was refused.

To try the same clip once more with another `audio_context`, use `Engine::attempt` instead of
`transcribe`. It gives an `Attempt` with the report, and `Attempt::again_in` prepares the second one.
That one computes no spectrogram and takes over windows that are known to come out as before. It is
`None` if that is all of them. Its text is the same as from nothing. This is for a short clip whose
text looks wrong with a fitted context, for example.

## Audio that is still arriving

Append it to a `GrowingClip` and ask for previews as it grows:

```rust,no_run
use roest_whisper::{Cancel, Engine, GrowingClip, PreviewOptions, TranscribeOptions};

fn show_live(
    engine: &Engine,
    options: &TranscribeOptions,
    chunks: impl Iterator<Item = Vec<f32>>,
) -> roest_whisper::Result<()> {
    let previews = engine.prepare_preview_options(PreviewOptions::from(options))?;
    let mut clip = GrowingClip::default();
    for chunk in chunks {
        clip.append(&chunk);
        let all = 0..clip.samples().len();
        let report = engine.preview(&clip, all, &previews, Cancel::never())?;
        println!("{}", report.transcript.text());
    }
    Ok(())
}
```

A preview is greedy, without timestamps or retries. The clip remembers its spectrogram and the words of the
last preview from the same start, which makes the next one faster and never changes its text. For the final
text use `Engine::transcribe_range`, which gives the same text as `Engine::transcribe` on those samples.

## Speed and CPUs

On x86_64 the engine picks the best kernels that the CPU has every instruction for:

| `KernelLevel` | Needs |
|---|---|
| `Avx2` | AVX2 and FMA, and all that `Avx` needs |
| `Avx` | AVX, SSSE3 and SSE4.1 |
| `Scalar` | Nothing. Plain Rust |

Other architectures, ARM among them, run the plain Rust kernels, which have no hand-written vector code.

It is made to be useful on old machines too, and is tested on a six-core Xeon E5-1650 from 2012 (Sandy
Bridge: AVX, but no AVX2, FMA or F16C). Seconds there for 25 seconds of Norwegian speech, model loading
included:

| Model | roest-whisper | whisper.cpp 1.8.3 with OpenBLAS |
|---|---|---|
| nb-whisper-small q5_0 | 2.8 | 14.1 to 14.3 |
| nb-whisper-medium q5_0 | 8.2 to 8.3 | 37.9 to 38.2 |

Both used 6 threads, a beam of 5, temperature retries and the same fitted audio context, and wrote the same
text. This is one recording on one machine, run twice with each engine on 27 December 2026. On other CPUs the
difference can be another.

By default the engine uses one thread per physical core on Linux, and one per logical CPU where it cannot
tell. Linux uses the loading thread's affinity mask and caps the count at the parallelism
reported by Rust's `available_parallelism`, which can reflect a CPU quota.
`EngineOptions` sets the threads and the kernels. Choosing lower kernels does not make a build with
`target-cpu=native` safe on an older CPU: build for the oldest CPU you intend to run on.
Every CPU that can run an engine thread must support the build baseline and the selected kernels.
Hosts embedding the engine must keep the default floating-point environment on those threads,
including round to nearest with ties to even and gradual underflow. On x86 leave both flush-to-zero
and denormals-are-zero disabled.

## License

MIT. Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` in the crate lists them with
their copyright notices, and has to go along with every copy, also one compiled into a program.
