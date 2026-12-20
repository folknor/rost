# Third-party notices for rost-onnx

Parts of this crate are adapted from other projects. Their notices are below. This file must go along
with every copy of the crate, in source or inside a compiled program such as `rost`.

It covers only what came from others. It does not say under which license the crate itself is
released.

## Under the MIT License

The license text stands after the notice.

### oxinfer

https://github.com/KarpelesLab/oxinfer

    Copyright (c) 2026 Karpelès Lab Inc.

- Going through the fields of a protobuf message, with lists that come packed or one by one, and
  collecting the parts of a tensor: `src/wire.rs` and `Tensor::read` in `src/tensor.rs`, adapted from
  `src/onnx.rs`.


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
