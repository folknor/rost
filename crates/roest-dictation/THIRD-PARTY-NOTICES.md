# Third-party notices for røst

Parts of the program, the package `roest-dictation` with its sources in `src/`, are adapted from other
projects. Their notices are below. Each other crate that took something from others has its own
`THIRD-PARTY-NOTICES.md`, and a program built from it needs that file too.

It covers only what came from others. It does not say under which license røst itself is released.

## Under the MIT License

### pulseaudio

https://github.com/colinmarc/pulseaudio-rs, version 0.3.2

    Copyright 2023 Colin Marc <hi@colinmarc.com>

- The encoding of the PulseAudio protocol in `src/pulse/` and `src/pulse.rs`: the frame
  header, the tags of the values, the numbers of the commands and errors, and the order of the fields
  of the commands and answers that røst uses. Adapted from `src/protocol.rs`, `src/protocol/serde.rs`
  and the files under `src/protocol/command/` and `src/protocol/serde/`.
- Where to look for the server's socket and the cookie, in `socket_paths` and `cookie` in
  `src/pulse/discover.rs`, adapted from `socket_path_from_env` and `cookie_path_from_env` in `src/lib.rs`.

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
