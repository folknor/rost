# roest-whisper

Pure Rust Whisper inference with zero dependencies. No C, no C++, no BLAS, no GPU. It runs
on the CPU and picks its kernels for the instructions the CPU has, at run time.

It reads GGML model files, as whisper.cpp does, and turns 16 kHz mono `f32` audio into text.
It knows nothing about audio devices, wake words or voice detection; `roest` does those.

## Example

```rust,no_run
use std::path::Path;

use roest_whisper::{Cancel, Engine, EngineOptions, Language, TranscribeOptions};

fn main() -> roest_whisper::Result<()> {
    let engine = Engine::load(
        Path::new("models/stt/nb-whisper-small-q5_0.bin"),
        &EngineOptions::default(),
    )?;
    // Check the options and read the prompt once, then transcribe as often as you like.
    let options = engine.prepare_options(TranscribeOptions::new(Language::NORWEGIAN))?;

    let samples: Vec<f32> = vec![0.0; 16_000]; // 16 kHz mono, of any length
    let report = engine.transcribe(&samples, &options, Cancel::never())?;
    println!("{}", report.transcript.text());
    Ok(())
}
```

An `Engine` can be shared between threads. `Cancel::when` stops a transcription early.

The modules are public so that benchmarks can run one stage at a time. A program needs only
what the crate root re-exports.

## Notices

Some parts are adapted from other projects. `THIRD-PARTY-NOTICES.md` lists them with their
copyright notices, and has to go along with every copy, also one compiled into a program.
