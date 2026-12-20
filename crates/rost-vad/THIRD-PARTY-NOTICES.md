# Third-party notices for rost-vad

Parts of this crate are adapted from other projects. Their notices are below. This file must go along
with every copy of the crate, in source or inside a compiled program such as `rost`.

It covers only what came from others. It does not say under which license the crate itself is
released.

## Under the MIT License

The license text is the same for both and stands once, after the last of them.

### kjarni

https://github.com/kjarni-ai/kjarni

    Copyright (c) 2025 Ólafur Aron Jóhannsson
    Copyright (c) 2026 Ólafur Aron Jóhannsson

The first line is from the license of its crate `kjarni-models`, the second from that of the whole
project. It is offered under the MIT License or the Apache License 2.0, and is used here under the
former.

- Running the network: `src/network.rs`, adapted from
  `crates/kjarni-models/src/models/silero_vad/mod.rs`.

### Silero VAD

https://github.com/snakers4/silero-vad

    Copyright (c) 2020-present Silero Team

- The network itself, and how far below the threshold a probability has to be to count as silence, in
  `src/threshold.rs`. The numbers in `src/golden.txt` were computed with its model file.

The model file is not part of the crate. A program that comes with the file needs this notice for it
as well.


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
