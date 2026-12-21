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

By default each engine uses the highest kernel level the CPU supports. To compare
kernels, import `roest_whisper::kernels::Level` and set `EngineOptions::isa` to
`Some(Level::Scalar)`, `Some(Level::Avx)` or `Some(Level::Avx2)`. An unsupported level fails at load.
This selects the kernels for the whole transcription, including score reductions.
It does not change the target features used to compile the binary.

The modules are public so that benchmarks can run one stage at a time. Build matrices
and caches with the engine's `Compute`. AVX and AVX2 can share them. Scalar kernels
use a different layout.

## Notices

Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` lists them with their
copyright notices, and has to go along with every copy, also one compiled into a program.
