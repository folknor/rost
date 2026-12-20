# Pure-Rust røst: research report

2026-12-20. Replaces the earlier dependency survey in this file.

Nine agents read the source of 11 projects, røst itself, and the older reports in
`research/`. This note merges their findings and re-judges them for the machine that
matters. Their full reports are in `research/`, which git ignores, so they exist only on the
machine where the research was done.

How far to trust this:

- Most findings come from **reading code**. None of the cloned projects was built or run.
- The small ONNX networks were **checked by computation**: a throwaway Python version ran on
  the installed models and `dump.wav`.
- **No speed has been measured by us.** Every timing is a project's own claim or an estimate.
- The agents mostly wrote for a Ryzen 5900X with AVX2. The target turned out to be older, so
  their speed conclusions are corrected here.

## Contents

1. Goal and target machine
2. Conclusions
3. Where the native code comes from
4. Bugs found in røst
5. The small networks: wake word and VAD
6. Whisper
7. Kernels for a CPU without AVX2
8. Audio without libasound
9. TLS and downloads
10. Project by project
11. Licenses
12. Plan
13. Open questions

## 1. Goal and target machine

**Goal:** a pure-Rust stack on native Linux. No C or C++ compiled, no native libraries
linked, no `cc`, cmake or bindgen. Assembly inside Rust is fine. WASM is not a target; it was
only mentioned to show how pure the stack should be.

**How code was judged:** by reading it. Stars, age and number of maintainers were ignored.
Depending on a crate, forking it, vendoring a few files, porting an idea and writing it
ourselves all counted as good answers.

**Two targets:** røst itself runs on a Ryzen 5900X. Its speech-to-text part becomes a library that a
second program also uses, on an old Xeon with an NVIDIA Quadro 4000 (Fermi). That program needs only
speech-to-text: no wake word, VAD or audio capture. Where this report says "the Xeon" about Whisper,
it means that second program. The wake word, VAD and audio sections concern røst on the 5900X.

| Machine | CPU | Vector instructions that matter |
|---|---|---|
| røst | Ryzen 9 5900X | AVX2, FMA. No AVX-512 or VNNI |
| **Second program** | Xeon E5-1650 at 3.2 GHz (Sandy Bridge-E, 6 cores) | AVX, SSE4.2. **No AVX2, FMA, F16C or VNNI** |
| Development | Ryzen 9 9950X3D2 | AVX-512 and VNNI |

Consequences:

- AVX1 has 256-bit float instructions but only 128-bit integer ones.
- Benchmarks count only on the two target machines. The development machine takes faster code paths.
- The Quadro is no help: 2 GB of memory and no Vulkan support. This is CPU-only.
- Never build with `target-cpu=native` on a newer machine and run the result on the Xeon.

## 2. Conclusions

1. **No project is a drop-in answer, but several have one excellent part.** We write our own
   stack and use them as sources and references.
2. **The small networks are easy.** Wake word and VAD together need about 0.3% of one Xeon
   core's theoretical peak. About 700 lines (estimate) replace `ort` entirely.
3. **One small loader keeps drop-in wake words.** 103 of the 104 installed wake words are the
   same network. `hey_jarvis` is the exception, and is easy to support.
4. **Whisper is the only part where speed is in doubt.** Nearly every fast kernel we found
   needs AVX2, so the Xeon needs kernels of its own.
5. **libasound can go**, by speaking the PulseAudio protocol from Rust. This also reaches
   PipeWire.
6. **`cc` cannot go in the short term.** It leaves only when both `whisper-rs` and `ort` are
   replaced. The earlier claim that `tls-rustls` was a quick win is wrong.
7. **røst has bugs to fix first.** Whisper is asked for twice the encoder work it needs. Today's output is not a safe reference.

| Part | Today | Replacement |
|---|---|---|
| Whisper | whisper-rs, OpenBLAS | Own implementation, own kernels |
| Mel, embedding, wake word | ort | Handwritten, weights read from the ONNX files |
| VAD | ort | Handwritten Silero, based on kjarni's version |
| Capture and playback | cpal, rodio | `pulseaudio` crate |
| Resampling | rubato | The sound server, if its quality is good enough |

## 3. Where the native code comes from

| Dependency | Native code | Leaves when |
|---|---|---|
| `whisper-rs-sys` | Compiles whisper.cpp with cmake (which uses `cc`), runs bindgen, needs OpenBLAS | whisper-rs is replaced |
| `clang-sys`, `prettyplease` | Through that bindgen step | same |
| `ort-sys` | Links a downloaded onnxruntime | ort is replaced |
| `openssl-sys` | Uses `cc`, links OpenSSL. Only for ort's build-time download | ort is replaced, or its download is turned off |
| `alsa-sys` | Links libasound, through cpal and rodio | cpal is replaced |

`cargo tree -i cc` shows exactly two paths to `cc`: whisper-rs-sys and openssl-sys. Use that
command to check progress. Searching `Cargo.lock` gives false alarms, because it also lists
packages that are never built.

### Why `tls-rustls` is not a fix

- ort-sys's `tls-rustls` enables ureq's `rustls`. In the locked ureq 3.6.0 that means aws-lc-rs,
  whose `aws-lc-sys` needs both `cc` and cmake.
- Pinning ureq to 3.5.2 gives `ring` instead, which also uses `cc`.
- No other provider can be injected into ort-sys's build script without patching it.

### If OpenSSL has to go before ort does

Turn off ort's `download-binaries`, then either:

1. point `ORT_LIB_PATH` at a directory with a static `libonnxruntime.a`, or
2. use `load-dynamic` and `ORT_DYLIB_PATH`.

Both still run the C++ library, so this is only worth doing if OpenSSL is a problem today.

## 4. Bugs found in røst

### 4.4 Smaller bugs

| Where | Problem |
|---|---|
| `src/main.rs` | Speech longer than 30 s is thrown away instead of transcribed |
| `src/audio.rs` | If the microphone disappears, `recv` blocks forever and Ctrl+C no longer works |
| `src/stt.rs` | Segments are dropped on no-speech probability alone. wavo, svod and oxinfer also require low average log-probability, which protects confident speech |
| `src/vad.rs` | `process` can fall one call behind after a transition. Harmless for small chunks |
| `src/vad.rs` | One threshold for both start and stop. Silero's own code stops 0.15 lower than it starts |
| `src/playback.rs` | Comments describe old rodio and cpal versions |
| `AGENTS.md`, `README.md` | They name the 5900X, and refer to `v1/`, which is not tracked |

## 5. The small networks: wake word and VAD

The exact networks are known, taken from the installed files. A Python version written from these
descriptions gave a hey_jarvis peak of 0.9993 on `dump.wav` with røst's old, wrong framing, matching
the 0.999 in røst's git history. The stages were not compared with onnxruntime value by value.

### Cost

Multiply-adds per second of audio, with the framing fixed:

| Part | Per second | Note |
|---|---|---|
| Mel, as the ONNX file does it | 26.3 M | about 1 M with an FFT |
| Embedding, full evaluation | 524 M | what any general ONNX engine does |
| **Embedding, streaming** | **70.2 M** | |
| Classifier, community | 0.6 M | |
| Classifier, hey_jarvis | 2.7 M | plus a little when its second network runs |
| Silero | 21.2 M | about 13 to 14 M with an FFT |

A streaming version needs about 87 M per second in total. One Xeon core peaks near 25 G, so that is
about 0.3%. Plain SSE2 code at one multiply-add per cycle would use about 3% of a core.
**These networks do not need AVX2, or threads.**

### Mel

Input is `[N, samples]` in int16 range.

1. STFT with a 512-sample frame, hop 160, no padding, 257 bins. The window is a 400-point periodic
   Hann window centred in the 512.
2. Power: `re^2 + im^2`.
3. A `[257, 32]` mel filter bank. Only 229 of its 8,224 values are nonzero. Read them from the file.
4. Clip below at 1e-10, then `10 * ln(x) / 2.302585`.
5. Clip below at `max - 80`, with the maximum taken **over the whole call**.

Step 5 makes the result depend on chunk size, so a port must also work on 1760 samples at a time.
røst then applies `x / 10 + 2`, as openWakeWord does.

### Embedding

Google's speech embedding network: 328k parameters, input `[N, 76, 32, 1]`, output 96 values.
Every convolution except the last is followed by `max(leaky_relu(x, 0.2), -0.4)`. The 1x3
convolutions pad the mel axis by 1, as does the first 3x3 layer. Nothing pads time.

| Block | Layers: channels, kernel as time x mel | Pool | Output, time x mel |
|---|---|---|---|
| 1 | 24 3x3, 24 1x3, 24 3x1 | 2, 2 | 36 x 16 |
| 2 | 48 1x3, 48 3x1, 48 1x3, 48 3x1 | 1, 2 | 32 x 8 |
| 3 | 72 1x3, 72 3x1, 72 1x3, 72 3x1 | 2, 2 | 14 x 4 |
| 4 | 96 1x3, 96 3x1, 96 1x3, 96 3x1 | 1, 2 | 10 x 2 |
| 5 | 96 1x3, 96 3x1, 96 1x3, 96 3x1 | 2, 2 | 3 x 1 |
| 6 | 96 3x1, no bias, no activation | | 1 x 1 |

**It can run as a stream.** The total time stride is 8 frames, exactly the step between
embeddings. Keep the last two rows before each 3-tall convolution and compute only new rows: 5.6 M
multiply-adds per embedding instead of 42.0 M. This matched full evaluation exactly on 12 test
windows. It relies on windows advancing by exactly 8 frames, which `src/embedding.rs` guarantees.

### Wake word classifiers

All 104 installed files take `[1, 16, 96]` and return one score.

| Files | Network |
|---|---|
| 103 | 1536-32-32-1, LayerNorm and ReLU after each hidden layer, sigmoid at the end |
| `hey_jarvis_v0.1` | 1536-128-128-1, plus a second 1536-64-64-1 network |

- **The 103 come as three different operator graphs** for the same maths. One rule reads them all:
  take the three `Gemm` nodes (respecting `transB`), then find each LayerNorm's epsilon, gain and
  bias among the constants after the first two. The result matched direct evaluation of the graphs
  to within 4e-16.
- **hey_jarvis checks itself.** When the first network scores 0.5 or more, the second one runs and
  its score is returned instead. A port that misses this would accept more false alarms.
- Read sizes from the weights, and refuse anything else with a clear error.
- `hey_mycroft` and `hey_rhasspy` would fit too. Making LayerNorm optional and the window length
  variable would add `alexa` and `weather`.
- openWakeWord's training script can also produce an LSTM variant. None is installed.

### Silero VAD

v5 and v6 share one 16 kHz network, so one implementation loads either.

1. 576 samples in: 64 of context plus 512 new. Reflect-pad 64 on the right.
2. STFT with a periodic 256-point Hann window, hop 128: 4 frames of 129 bins. Use the magnitude,
   including the square root.
3. Four convolutions, kernel 3, padding 1, each with ReLU: 129 to 128, 128 to 64 (stride 2), 64 to
   64 (stride 2), 64 to 128.
4. One LSTM cell with 128 units, gate order input, forget, cell, output. `state[0]` is h and
   `state[1]` is c.
5. ReLU, then 128 to 1, then sigmoid.

kjarni has this as one 350-line file of plain loops, with only weight loading tied to the rest of
kjarni. Weights can come from the installed ONNX file, or from the 1.24 MB safetensors file in
Silero's own repository, which may be a different release from ours. Do not port v4.

### Estimated effort

| Part | Lines | Watch out for |
|---|---|---|
| FFT and mel | 120 | the clip rule in step 5 |
| Embedding, streaming | 200 | weight layout and row bookkeeping |
| Classifiers and loader | 120 | the hey_jarvis second network |
| Silero | 150 | LSTM gate order, reflect padding |
| ONNX weight reader | 120 | |

This removes ort, OpenSSL and ndarray. Read the `.onnx` files at startup, so that new wake words
stay drop-in files.

## 6. Whisper

### What røst needs

Forced language, greedy and beam search, shortened audio context, no carried-over context,
non-speech suppression and per-segment no-speech probability. Today's model is
`nb-whisper-small-q5_0.bin`, in the **legacy GGML format, which is not GGUF**. `config.toml` uses a
beam size of 5.

### What each project offers

| | oxinfer | wavo | kjarni | svod | candle | nxrt |
|---|---|---|---|---|---|---|
| Pure Rust for CPU Whisper | yes | yes, but always compiles wgpu | no, two routes to `cc` | no, needs LLVM or clang | yes | yes |
| Reads our GGML file | no | no | no | no | no | no |
| Loads Hugging Face safetensors | yes | no, own GGUF layout | yes | yes | yes | no Whisper model |
| q5_0 kernels | yes, AVX2 | no, but fits its int8 storage | no, only conversion | no | scalar only | yes, AVX2 |
| Beam search | yes | no | not for Whisper | yes | no | no |
| Shortened audio context | no, small change | no, easy | no, small change | no, hard | yes | no |
| No-speech probability | yes | computed, not exposed | no | yes | example code | no |
| Self-attention KV cache | yes | yes | yes | yes | **no** | Whisper-aware attention only |

NbAiLab publishes nb-whisper-small as safetensors (967 MB, f32) as well as GGML, under
Apache-2.0. No loader was tested on either.

### Estimated size of the work

For whisper-small, from the tensor shapes:

| Part | Cost |
|---|---|
| Encoder, full 30 s window | about 170 G multiply-adds |
| Decoder, per token | about 139 M weights: 556 MB as f32, 148 MB as q8_0, 95 MB as q5_0 |

Six Xeon cores peak near 154 G float multiply-adds per second at 3.2 GHz. So:

- **A full 30-second window cannot take less than about 1.1 s in f32**, and real code will be
  slower than that.
- **Short clips are far cheaper** with a shortened audio context. A 5-second clip fills 250 of the
  1500 positions, plus the margin røst adds so that Whisper does not repeat itself.
- **The decoder is limited by memory as much as by arithmetic**, so small weights like q5_0 help.
- **Beams should be decoded together.** Then each step reads the weights once, not once per beam.

These are lower limits, not predictions.

### Published timings

All are the projects' own claims, on other CPUs and mostly with newer instructions.

| Project | Machine | Whisper small |
|---|---|---|
| oxinfer | Threadripper 9970X, AVX-512, 16 threads | 404 ms per 30 s window, 5.1 to 5.8 ms per token |
| kjarni | i7-13700 | 1.79 s for an 11 s clip. faster-whisper int8 took 0.88 s |
| wavo | N100, 4 cores | 13.8 s for a 30 s clip. faster-whisper int8 took 9.3 s |
| Whisper-burn | Ryzen 5 3500X | 2.1 s per 30 s window, 31 ms per token |

Nobody published a comparison with whisper.cpp q5_0 on an x86 CPU.

### Recommendation

**Write our own Whisper**, with these sources:

| Piece | Source |
|---|---|
| GGML loader | Ours, a few hundred lines. It keeps today's model file |
| q5_0 layout | nxrt and oxinfer as references, checked against our real file |
| Encoder and decoder structure | oxinfer, wavo |
| Beam search | oxinfer, plus svod's candidate and row bookkeeping |
| Timestamp rules | wavo. svod's version can end a segment early |
| Repetition stop, token picking, suppression list | kjarni |
| Non-speech token recipe | svod. It is OpenAI's list, so compare it with whisper.cpp's |
| Kernels | Ours, see section 7 |

The alternative is to vendor a trimmed oxinfer Whisper, an estimated 3,500 to 4,500 lines. It is
the quickest way to something that runs, but its x86 kernels need AVX2, so the Xeon work remains.

Traps seen in these projects, to avoid in ours:

- Starting OS threads on every parallel call: hundreds per decoded token in wavo.
- Idle workers that wake every 10 ms forever (oxinfer). Bad for an always-on program.
- Scalar `exp` in softmax and GELU. A full window needs hundreds of millions of calls.
- Unpacking the weights again for every activation row.
- Always padding to 30 seconds.
- Turning an unknown language code into some default instead of an error (svod, kjarni).

## 7. Kernels for a CPU without AVX2

Section 6's kernel praise applies to AVX2 machines. A search for x86 kernels that need only AVX or
SSE found a few small helpers in tract (max, min, scaling and depthwise convolution) and **no
matrix multiply**.

| Source | On the Xeon |
|---|---|
| `gemm` crate | **Scalar.** Its x86 f32 kernels need FMA or AVX-512 (read from its source) |
| nxrt, oxinfer, candle, wavo and kjarni kernels | Need AVX2 |
| tract | Tuned kernels need FMA, and its build uses `cc` |

Several agents recommended building on `gemm`. That holds for AVX2 machines, not for the Xeon.

### What to write

1. **f32 matrix multiply in AVX**, with separate multiply and add. Peak: 8 multiply-adds per cycle
   per core.
2. **q5_0 weights times int8 activations in SSSE3/SSE4.1.** Peak is up to 16 per cycle, on paper
   twice the f32 rate, with much smaller weights.
3. **AVX2 versions of both**, for the newer machines, chosen at run time.
4. Vector `exp`, GELU, sigmoid and tanh without FMA. The polynomials in tract, nxrt and turbonnx
   are good sources for coefficients.

Design for the q5_0 kernel:

- Store weights as unsigned 0 to 31 and correct for the offset of 16 using activation block sums.
- `pmaddubsw` pairs then peak at 2 x 31 x 127 = 7,874. Four can be added in 16 bits (31,496) before
  widening, without overflow.
- Interleave four weight rows, so each lane holds one row and no horizontal adds are needed.
- Without F16C, convert the half-precision block scales once, at load time.

**Time f32 and q5_0 on the Xeon and keep the winner for each part.** The encoder and decoder may
well end up with different ones.

## 8. Audio without libasound

Turning on cpal's `pulseaudio` feature is not enough: cpal always depends on `alsa` on Linux. Its
`pipewire` feature needs bindgen and libpipewire.

| Option | Work (estimate) | Verdict |
|---|---|---|
| **`pulseaudio` crate directly** | 200 lines | **Recommended** |
| Fork cpal and make ALSA optional | small patch | Must be carried forever |
| ALSA kernel interface directly | 300 lines, plus resampling | Fallback without a sound server |
| Native PipeWire protocol | 1,500 lines | Not worth it; PipeWire speaks PulseAudio |
| Run `parec` or `arecord` | tiny | Good stopgap, but only moves the dependency |

The `pulseaudio` crate is MIT, has no build script, and handles both capture and playback over the
sound server's socket.

- **The server can convert to 16 kHz mono float**, so rubato may go too. Compare
  `ROST_DUMP_WAV` recordings before trusting its quality.
- **Device names carry over**, so `input_device = "MXL"` should still work.
- **Gap:** it ignores the message that a stream was killed, for example by an unplugged
  microphone. røst needs a "no audio for N seconds" check.
- **Gap:** it gives up if one candidate socket path is missing, and a hung server can block it
  forever. Both are small fixes.
- It needs PulseAudio or `pipewire-pulse` on the machine. Check with
  `ls $XDG_RUNTIME_DIR/pulse/native`.

For the wake sound, rodio without `playback` and `recording` keeps its Rust decoders and drops
cpal. Our own WAV reader would be simpler, but loses MP3, OGG, FLAC and AAC.

None of this has been tried on real audio hardware.

## 9. TLS and downloads

røst downloads nothing itself, so it **needs no TLS at all**. If it ever downloads models, running
`curl` or `wget` as a program is enough. The two pure-Rust crypto options, for reference:

| | rustls-graviola | rscrypto-rustls |
|---|---|---|
| Uses `cc` | no | no |
| Runs on the Xeon | **no**: stops with a panic without AVX2, BMI1 and ADX | yes, by its source. Not run |
| Works with ureq 3.6 | yes | no, needs rustls 0.24.0-dev.3 |
| Minimum Rust | 1.89 | 1.100. røst declares 1.97 |

## 10. Project by project

### oxinfer (KarpelesLab, MIT)

A complete Whisper in pure Rust, and the closest match to røst's feature list. The whole lockfile
has no `cc`, cmake or bindgen. It compiles every model family it supports, so vendoring beats
depending on it. Its own docs say q4 decoders drift badly: 50 of 206 words changed on small. No
VAD or LSTM, and its ONNX reader lacks operators our models use.

### nxrt (justinchuby, MIT)

A real engine, despite stale "skeleton" labels. Far too big to depend on: the smallest path to
running a model is 18 crates and about 690,000 lines, built for serving LLMs. Its q5_0 integer
kernels, activation functions and LSTM are the parts worth studying. It would probably run our ONNX
models, but no test shows it.

### kjarni (MIT or Apache-2.0)

**Best VAD source.** Its Whisper effectively runs in f32, because quantization never reaches the
feed-forward layers. `cc` comes in through `onig` and `ring`, and no feature turns either off. It
has tested code that turns q5_0 into q8_0 without loss.

### wavo (vladkens, MIT with third-party notices)

GPU-first, but with a complete, readable CPU Whisper. q5_0 fits its int8 storage without loss. No
beam search. Its own VAD works on 10-second windows, so it cannot end a recording live.

### svod (npatsakula, MIT)

Compiles its kernels on the user's machine with LLVM or clang, and needs bindgen to build. Not
usable as a dependency. Its beam bookkeeping, non-speech token recipe and Silero layout are worth
porting.

### candle (Hugging Face, MIT or Apache-2.0)

The Whisper decoder has no self-attention cache, so each token redoes all earlier work. The
quantized kernels are good on AVX2 for Q4_K and Q6_K, but Q5_0 is scalar. candle-onnx needs
`protoc` and rebuilds every weight on each call.

### tract (Sonos, MIT or Apache-2.0)

Strong AVX2 float kernels, but its x86 build always calls `cc` to assemble them. Moving that
assembly into Rust is possible in a fork. It rejects Silero v4 as is, and probably the full v5
file, because it needs both branches of an `If` to have the same shape. No q5_0.

### burn-onnx (tracel-ai, MIT or Apache-2.0)

Turns ONNX files into Rust at build time, but the result calls the burn framework for everything,
and each new wake word would need a recompile. Useful at most as a reference for Silero.
`burn-flex` has no native code but relies on `gemm`; `burn-cpu` bundles LLVM. Two Whisper projects
exist on burn: `Kostyanikov/Whisper-burn` (CPU, greedy only) and `AdrianEddy/fast-whisper-burn`
(built for GPU, with good decoding logic).

### turbonnx (sundarshahi, MIT or Apache-2.0)

Cannot load Silero: no `If`, `LSTM` or `Pad`. No x86 intrinsics of its own. Its exp, sigmoid, tanh
and erf functions are worth taking.

### webgpu-runtime (Mratter, no license found)

Has every operator we need on CPU, but as a slow reference interpreter: 15.2 s for one
whisper-tiny encoder pass, by its own numbers. Without a license there is no permission to copy.

### franken_whisper (Dicklesworthstone): excluded

Its license is MIT plus a rider that grants no rights to OpenAI, Anthropic or anyone acting for
them, and forbids giving them access. It counts copying, testing and analyzing as use. røst is
developed with Claude, so nothing from it should be used. One agent analyzed it before the license
was read. Its technical findings are left out here on purpose, and none of its code is in røst.

### The older reports in `research/`

Their dependency advice is obsolete: cpal, ort, whisper-rs and OpenBLAS all link native code. The
`audio_ctx` formula in vtx-engine counts 10 ms mel frames where the unit is 20 ms positions. Still worth using:

- retrying at a higher temperature when a transcription looks bad
- per-token confidence
- hallucination phrases in a data file, with milder ones dropped only at low confidence
- splitting long speech at pauses, which would also solve the 30-second limit
- a token limit for short clips
- an injectable clock for testing VAD timing

## 11. Licenses

- **openWakeWord's pretrained models are CC BY-NC-SA 4.0**: non-commercial and share-alike. Load the
  user's downloaded files. Do not commit or embed weights taken from them.
- Silero is MIT, and nb-whisper-small is Apache-2.0.
- The community wake words' licenses were not checked.
- Keep notices with vendored code. The ggml and MLAS MIT notices apply to parts of nxrt and
  turbonnx, and wavo carries several of its own.
- The one ALSA ioctl capture example that was read is GPL-3.0. If we go that way, write it from the
  kernel header.

## 12. Plan

1. **Fix the bugs in section 4**, with today's engines still in place.
2. **Time whisper.cpp on the Xeon** at beam sizes 1 and 5. That is the
   number to beat.
3. **Record reference outputs** from onnxruntime and whisper.cpp, stage by stage.
4. **Replace audio.** Independent of the rest. Removes alsa-sys and cpal.
5. **Handwrite the small networks.** Removes ort, OpenSSL and one path to `cc`.
6. **Write Whisper:** GGML loader, kernels, encoder, decoder, then beam search. Removes whisper-rs,
   cmake, bindgen, OpenBLAS and the last of `cc`.

Compare each new part with the old engine on **identical input tensors** before removing the old
one. Comparing with røst's live output would copy its bugs.

Each step is useful alone. Whisper is now being done first, as a library for both programs. The work
items are in `notes/stt-engine.md`.

## 13. Open questions

**Needs the Xeon**

- How long does whisper.cpp take there today?
- Is f32 or q5_0 faster there, for the encoder and for the decoder?
- Does beam size 5 pay for itself on six old cores?
- Which sound server does it run?
- Does a build made on a newer machine run there at all? From memory, whisper.cpp targets the build
  machine's CPU by default, so check before copying a binary over.

**Needs a test**

- How short can the audio context be on the larger nb-whisper models, and on more speakers? røst's
  margin was chosen on the small model, one recording and a few FLEURS clips.
- Is the sound server's resampling good enough for the wake word and Whisper?
- Does the real q5_0 file match the block layout described in the projects?
- Do the handwritten networks match onnxruntime at every stage?
