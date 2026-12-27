# røst

Dictation for Norwegian on Linux, in pure Rust and on the CPU. Say a wake word, speak, and the text is typed
into the window that has focus.

**To install and use it, see [the program's README](crates/roest-dictation/README.md).** This page is about the
repository.

It also runs on old processors. On a six-core Sandy Bridge Xeon from 2012, without AVX2, the medium model takes
about 8 seconds for 25 seconds of speech, where whisper.cpp takes 38, and the small one under 3 seconds against 14.
[How that was measured](crates/roest-whisper/README.md#speed-and-cpus).

Built with LLMs. See [LLM.md](LLM.md).

## The crates

| Crate | What it is |
|---|---|
| [`roest-dictation`](crates/roest-dictation/README.md) | The program `rost`: microphone, config file, typing |
| [`roest`](crates/roest/README.md) | Wake words, speech detection and live dictation, as a library |
| [`roest-whisper`](crates/roest-whisper/README.md) | The Whisper speech-to-text engine, with no dependencies |

`crates/rost-bench` has the benchmarks and is not published. [CHANGELOG.md](CHANGELOG.md) covers the other three,
which share one version.

## How it works

```
microphone -> wake word -> speech detection -> speech to text -> ydotool -> focused window
              openWakeWord  Silero VAD          nb-whisper
```

røst reads the ONNX and GGML files itself and runs the networks in Rust. Everything between the microphone and
the output is one driver, `roest::live::Dictation`, which any program can use.

- **The main thread** passes audio from the microphone to the driver and never waits for it. If transcription falls
  so far behind that the audio no longer fits in the driver's queue, the dictation going on ends as interrupted.
- **The driver** has one thread for wake words, speech detection and recording, and one that transcribes a piece at
  a time. Whisper hears at most 30 seconds at once. The driver looks for at least three quiet frames (96 ms)
  in the allowed cut range. If it finds none, it may cut through a word. It transcribes each piece while you
  speak. If either thread panics, `rost` types the finished texts that wait and then stops with the panic.
- **The output** has one thread that logs and plays the wake sound, and one that types finished dictations in order.

More is in [`reference/`](reference).

## Building

```bash
cargo build --release -p roest-dictation
```

The program is then `target/release/rost`. The [`config.toml`](config.toml) here expects the models in `models/`,
laid out as in the program's README. Its `input_device` is the author's microphone, so set your own, or
`"default"`. [`models.tsv`](models.tsv) has the source, size and checksum of each model.

Use `target/release/rost --config ./config.toml` to select the checkout explicitly. Otherwise an absolute
`$XDG_CONFIG_HOME` (or `$HOME/.config` with absolute `HOME`) supplies `rost/config.toml` first. Only a missing
installed file or no absolute root lets røst try the current directory.

Without `-p roest-dictation`, cargo also builds the benchmarks, in plain Rust like the rest. With `--all-features`
they include whisper.cpp to compare the engine with, which needs a C++ compiler, cmake, libclang and
`libopenblas-dev`.

## Tests

```bash
cargo test -p roest-whisper -p roest -p roest-dictation --all-features
```

The ignored microphone and playback tests in `roest-dictation` require `ROST_TEST_INPUT` and
`ROST_TEST_OUTPUT` respectively. Set each to a device name, a matching substring or `default`
to use the server default. Without its setting a test fails before it opens a device.

Tests write in `target-tests/` in the checkout, or in the folder named by `ROST_TEST_DIR`. In a crate unpacked
from crates.io they use the system's temporary folder.

The tests that need model files are ignored by default. Those of `roest` run with:

```bash
cargo test -p roest --all-features --lib -- --ignored --nocapture
```

They look in `models/wake_word`, `models/vad` and `models/stt`, or in the folders named by
`ROST_TEST_WAKE_MODEL_DIR`, `ROST_TEST_VAD_MODEL_DIR` and `ROST_TEST_STT_MODEL_DIR`, and fail if a file is missing.
The comparison of Silero VAD with ONNX Runtime needs the file from version 6.2.1. `roest-whisper` and the
benchmarks have such tests too, which take the Whisper models from the same place.

`brokkr`, which other files here mention, is the author's own build tool.

## Thanks to

- [The National Library of Norway](https://www.nb.no/) (Nasjonalbiblioteket): the
  [nb-whisper](https://huggingface.co/NbAiLab) models røst transcribes with, and the Norwegian
  Parliamentary Speech Corpus ([NPSC](https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-58/),
  CC0), from which the Norwegian benchmark clips in `brokkr.d/speech/` are cut.
- [OpenAI Whisper](https://github.com/openai/whisper) and [whisper.cpp](https://github.com/ggml-org/whisper.cpp):
  the model, its decoding rules and the GGML file format.
- [Silero VAD](https://github.com/snakers4/silero-vad): the speech detection model.
- [openWakeWord](https://github.com/dscripka/openWakeWord): the wake word models and their front end.
- [CMU Flite](http://www.festvox.org/flite/): the synthetic English benchmark speech.
- oxinfer, kjarni, svod, wavo and pulseaudio-rs, whose code parts of røst are adapted from. What came from
  each, and under which terms, is in the notices files listed below.

## License

Copyright (c) 2026 folknor. røst is released under the [MIT License](LICENSE).

Parts of røst are adapted from other projects or use their constants. Their notices are in
`THIRD-PARTY-NOTICES.md` in [`crates/roest-dictation`](crates/roest-dictation/THIRD-PARTY-NOTICES.md), for the
program, and in [`crates/roest-whisper`](crates/roest-whisper/THIRD-PARTY-NOTICES.md) and
[`crates/roest`](crates/roest/THIRD-PARTY-NOTICES.md). Each must go along with every copy of
what it covers, also one compiled into a program.
