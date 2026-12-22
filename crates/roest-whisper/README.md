# roest-whisper

Pure Rust Whisper inference with zero dependencies. No C, no C++, no BLAS, no GPU. It runs
on the CPU and picks its kernels for the instructions the CPU has, at run time.

It reads GGML model files, as whisper.cpp does, and turns 16 kHz mono `f32` audio into text.
It knows nothing about audio devices, wake words or voice detection; `roest` does those.

## Example

```rust,no_run
use std::path::Path;

use roest_whisper::{BeamWidth, Cancel, Engine, EngineOptions, Language, PreviewOptions, TranscribeOptions};

fn main() -> roest_whisper::Result<()> {
    let engine = Engine::load(
        Path::new("models/stt/nb-whisper-small-q5_0.bin"),
        &EngineOptions::default(),
    )?;
    let settings = TranscribeOptions {
        beam: BeamWidth::try_from(5)?,
        ..TranscribeOptions::new(Language::NORWEGIAN)
    };
    let previews = engine.prepare_preview_options(PreviewOptions::from(&settings))?;
    let options = engine.prepare_options(settings)?;

    let samples: Vec<f32> = vec![0.0; 16_000]; // 16 kHz mono, of any length
    let report = engine.transcribe(&samples, &options, Cancel::never())?;
    println!("{}", report.transcript.text());
    Ok(())
}
```

Preparation checks the language, tokenizes the prompt and resolves the search
limits once for that engine. Reuse the prepared options across clips. Width
one is greedy. `Timing::Recover` is the default. To cap a window at a positive
number of tokens, choose `Timing::Timed` or `Timing::Untimed` and supply
`max_tokens`. Both disable missed-speech recovery. `TemperatureLadder::OFF`
disables temperature retries independently.

For audio that is still arriving, append it to a `GrowingClip`. `Engine::transcribe_range`
gives the same text as `Engine::transcribe` on those samples. `Engine::preview` takes
`previews` for untimed greedy decoding without retries. The clip remembers its log-mel
frames and the words of the last preview from the same start, so the next one is faster.
That never changes the text.

`TranscriptionReport` has the text, a report for each window and what the spectrogram
took. `TranscriptionReport::work` adds up the counts.

An `Engine` can be shared between threads. `Cancel::when` stops a transcription early.

On x86_64 the engine defaults to the highest kernel level the CPU supports.
Other architectures use the scalar kernels. To compare
kernels, set `EngineOptions::level` to `KernelLevel::Scalar`, `Avx` or `Avx2`. An
unsupported level fails at load. This selects the kernels for the whole transcription,
including score reductions. It does not change the target features used to compile the
binary. For example, picking `Avx` in a build made with `target-cpu=native` on an
AVX2 machine does not make that binary safe to run on Sandy Bridge.
`Engine::level` and `Engine::threads` tell what an engine computes with.

An error does not repeat its source in its own text. Print the whole chain, or the reason
a model file was refused is lost.

The feature `bench` exports single stages of the engine for røst's own benchmarks. It is not
meant for programs, and what it has can change in any version.

## Notices

Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` lists them with their
copyright notices, and has to go along with every copy, also one compiled into a program.
