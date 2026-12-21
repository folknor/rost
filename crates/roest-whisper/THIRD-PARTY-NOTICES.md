# Third-party notices for roest-whisper

Parts of this crate are adapted from other projects, or use their lists and constants. Their notices
are below. This file must go along with every copy of the crate, in source or inside a compiled
program such as `rost`.

It covers only what came from others. It does not say under which license the crate itself is
released.

## Under the MIT License

The license text is the same for all of these and stands once, after the last of them.

### oxinfer

https://github.com/KarpelesLab/oxinfer

    Copyright (c) 2026 Karpelès Lab Inc.

- Counting the physical cores a process may use, and one thread per core as the default:
  `linux_cores`, `cpu_list` and `physical_cores` in `src/cpu.rs`, and the explanation at
  `EngineOptions::threads` in `src/engine.rs`. Adapted from `src/pool.rs`.
- Picking the highest scores: `extend_best` in `src/token_model/scoring.rs`, adapted from
  `top_k` in `src/whisper/decode.rs`. The test in `src/token_model/scoring/tests.rs`
  uses the same scores.

### svod

https://github.com/npatsakula/svod

    Copyright (c) 2025 Patsakula Nikita

- How one step of the search turns candidates into live and ended texts, with greedy decoding and
  sampling as searches of width one: `Attempt::pick` in `src/decoding/search.rs`, adapted from
  `model/src/whisper/decode.rs`.

### kjarni

https://github.com/kjarni-ai/kjarni

    Copyright (c) 2025 Ólafur Aron Jóhannsson
    Copyright (c) 2026 Ólafur Aron Jóhannsson

The first line is from the license of its crate `kjarni-models`, the second from that of the whole
project. It is offered under the MIT License or the Apache License 2.0, and is used here under the
former.

- The form of `SYMBOLS` in `src/vocab.rs`, its description, and how a lone space is kept
  from starting a text in `src/token_model/scoring/rules.rs`. Adapted from
  `crates/kjarni-models/src/models/whisper/suppress.rs`.

### wavo

https://github.com/vladkens/wavo

    Copyright (c) 2026 vladkens
    Copyright (c) 2026 The transcribe.cpp authors
    Copyright (c) 2026 the parakeet.cpp authors
    Copyright (c) 2023-2026 The ggml authors
    Copyright (c) 2026 Giga

These are all the lines in wavo's license file, which covers more than what is used here. The files
named below begin with:

    // Copyright (c) vladkens | MIT License | https://github.com/vladkens/wavo

- The layout of the attention weights, with query, key and value stacked into one matrix and zeros
  for the bias the key lacks: `projections` in `src/loader.rs`, and `src/model.rs`. It follows
  `src/cpu/transformer.rs`.
- `Epilogue` in `src/kernels/mod.rs`, which follows the type of that name in `src/gpu/mod.rs`.

### Whisper

https://github.com/openai/whisper

    Copyright (c) 2022 OpenAI

- The languages and their order in `src/language.rs`, and the symbols that are not speech in
  `src/vocab.rs`. Both lists are from `whisper/tokenizer.py`.
- The beam search in `src/decoding/search.rs` and the timestamp masks in
  `src/token_model/scoring/rules.rs`.
- How a text is split before it is encoded, GPT-2's pattern as Whisper's tokenizer uses it, in
  `split` in `src/vocab.rs`, and how the caller's text goes before the start of the transcript, in
  `prompt` in `src/decoding/plan.rs`. Both follow `whisper/tokenizer.py` and `whisper/decoding.py`.
- The expected tokens in the test of the Norwegian models in `src/loader/tests.rs`, worked out from
  the ranks in `whisper/assets/multilingual.tiktoken`.

### whisper.cpp and ggml

https://github.com/ggml-org/whisper.cpp

    Copyright (c) 2023-2024 The ggml authors

This is the license of the copy in the crate `whisper-rs-sys` 0.15.0, which is the one that was read.

- The sign of repetition, which is a low entropy of the last 32 tokens, in `src/decoding/search.rs`,
  and the default thresholds and temperatures in `src/options.rs`.

The crate also reads ggml's file format and its q5_0 blocks, with code of its own.

### The MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Under other terms

### Cephes Math Library

https://netlib.org/cephes/

    Cephes Math Library Release 2.2:  June, 1992
    Copyright 1984, 1987, 1989 by Stephen L. Moshier

- The approximation in `exp` in `src/kernels/micro/math.rs`: the polynomial and the two parts of ln 2 are
  those of `expf` in `single/expf.c`.

The archive's readme gives these terms:

> Some software in this archive may be from the book _Methods and Programs for Mathematical
> Functions_ (Prentice-Hall or Simon & Schuster International, 1989) or from the Cephes Mathematical
> Library, a commercial product. In either event, it is copyrighted by the author. What you see here
> may be used freely but it comes with no support or guarantee.

The source and the readme were read in the mirror https://github.com/jeremybarnes/cephes.
