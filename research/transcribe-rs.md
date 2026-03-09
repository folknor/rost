# transcribe-rs Research Notes

**Repo**: https://github.com/cjpais/transcribe-rs
**Version**: 0.3.0, MIT license
**What it is**: Multi-engine speech-to-text library for Rust. Pure transcription -- no audio capture, no VAD, no wake word, no TTS.

## What's Cool / Unique

1. **7 engines behind one trait.** Local ONNX models (Parakeet, Moonshine, SenseVoice, GigaAM), whisper.cpp via whisper-rs, Whisperfile (local server), and OpenAI API -- all behind `SpeechModel` or `RemoteTranscriptionEngine`.

2. **Feature-gated everything.** No features enabled by default. Pick only the engines you need (`onnx`, `whisper-cpp`, `whisperfile`, `openai`, `all`). Very clean conditional compilation.

3. **Pure Rust feature extraction pipeline.** Mel spectrogram, LFR frame stacking, CMVN normalization, CTC greedy decode, SentencePiece detokenization -- all implemented from scratch with `ndarray` + `rustfft`. No Python/C dependencies for the ONNX path beyond ONNX Runtime itself.

4. **Streaming Moonshine model** with a 5-session ONNX pipeline (frontend, encoder, adapter, cross_kv, decoder_kv) and manual KV cache management. This is the most architecturally interesting part.

5. **Parakeet TDT decoder** with hierarchical timestamp segmentation (token -> word -> segment). Gets ~30x realtime on M4 Max, ~20x on Zen 3 with int8 quantization.

## Architecture

### Core Trait

```rust
pub trait SpeechModel: Send {
    fn capabilities(&self) -> ModelCapabilities;
    fn transcribe(&mut self, samples: &[f32], options: &TranscribeOptions)
        -> Result<TranscriptionResult, TranscribeError>;
    fn transcribe_file(&mut self, wav_path: &Path, options: &TranscribeOptions)
        -> Result<TranscriptionResult, TranscribeError> { /* default: read wav then transcribe */ }
}
```

- All local engines are sync, take `&mut self`, consume `&[f32]` samples (16kHz mono normalized to [-1,1]).
- Remote engines get a separate async trait `RemoteTranscriptionEngine` with associated `RequestParams` type.
- `SpeechModel: Send` enables `Box<dyn SpeechModel + Send>` for multi-threaded use.

### Module Structure

```
src/
  lib.rs          - SpeechModel trait, TranscriptionResult, TranscribeOptions
  audio.rs        - WAV reading via hound (strict: 16kHz/16bit/mono only)
  error.rs        - TranscribeError enum with thiserror
  features/
    mel.rs        - Mel spectrogram (FBANK + standard mel, rustfft)
    lfr.rs        - Lower Frame Rate stacking (for SenseVoice)
    cmvn.rs       - Cepstral Mean-Variance Normalization
  decode/
    ctc.rs        - CTC greedy decode
    tokens.rs     - Vocab loading, SymbolTable with base64 decode for FunASR
    sentencepiece.rs - SentencePiece U+2581 detokenization
  onnx/
    session.rs    - ONNX session helpers (quantization path resolution, metadata reading)
    sense_voice/  - CTC model: mel -> LFR -> CMVN -> ONNX -> CTC decode
    gigaam/       - CTC model: mel spectrogram -> ONNX -> CTC -> sentencepiece
    parakeet/     - TDT model: preprocessor ONNX -> encoder ONNX -> decoder_joint ONNX (stateful)
    moonshine/
      model.rs    - Encoder-decoder with KV cache (standard, non-streaming)
      streaming.rs - 5-session streaming pipeline with manual state management
  whisper_cpp/    - whisper-rs bindings (beam search, timestamps, Metal/Vulkan)
  whisperfile.rs  - Manages whisperfile server process, HTTP multipart API
  remote/
    openai.rs     - async-openai wrapper with builder pattern
```

## Engine Details

### ONNX Models (via `ort` crate)

All use `ort` v2.0.0-rc.10. CPU-only execution provider with Level3 graph optimization and parallel execution.

**Session helper** (`onnx/session.rs`): resolves quantized model paths with fallback (e.g., tries `model.int8.onnx`, falls back to `model.onnx`). Also reads model metadata from ONNX files (vocab_size, normalization params, etc.).

**SenseVoice** pipeline (most complex feature extraction):
1. Compute 80-band FBANK features (Hamming window, pre-emphasis 0.97)
2. Apply LFR stacking (window=7, shift=6) -- reduces time resolution, increases feature dim
3. Apply CMVN with per-model neg_mean/inv_stddev from ONNX metadata
4. Single ONNX session with language + ITN control tokens as inputs
5. CTC greedy decode
6. First 4 output tokens are metadata (language, emotion, event) -- skipped for text

**GigaAM** (Russian): 64-band mel spectrogram (Hann window, no pre-emphasis) -> single ONNX session -> CTC decode -> sentencepiece detokenization.

**Parakeet** (English, NVIDIA NeMo): Uses 3 ONNX sessions (preprocessor, encoder, decoder_joint). The decoder is a stateful TDT (Token-and-Duration Transducer) that runs step-by-step with carry-forward state arrays. Produces per-token timestamps that get grouped into words and sentences.

**Moonshine** (encoder-decoder): Standard variant uses 2 sessions (encoder + merged decoder with KV cache). Greedy autoregressive decode with `use_cache_branch` flag for incremental KV cache.

**Moonshine Streaming**: The standout. 5 ONNX sessions: frontend (conv feature extraction with carry-over buffers), encoder (with left-context windowing), adapter (positional encoding), cross_kv (cross-attention projection), decoder_kv (autoregressive with self+cross attention KV caches). Audio is processed in 1280-sample chunks (~80ms at 16kHz).

Key streaming pattern:
```rust
// Process audio in chunks, accumulate features
for chunk in samples.chunks(1280) {
    self.process_audio_chunk(&mut state, chunk)?;
}
// Encode with left-context windowing
self.encode_streaming(&mut state, true)?;
// Compute cross-attention KV from accumulated memory
self.compute_cross_kv(&mut state)?;
// Greedy autoregressive decode
let mut current_token = config.bos_id;
for _ in 0..max_tokens {
    let next = self.decode_step_greedy(&mut state, current_token)?;
    if next == config.eos_id { break; }
    tokens.push(next);
    current_token = next;
}
```

### whisper-rs (whisper.cpp)

Thin wrapper around `whisper-rs` v0.13.2. Platform-specific GPU acceleration:
- macOS: Metal
- Linux/Windows: Vulkan

Uses beam search (size 3) by default. Exposes no_speech_thold, suppress_blank, initial_prompt. Dynamically reports capabilities based on whether the loaded model is multilingual or English-only.

Interesting safety pattern:
```rust
pub struct WhisperEngine {
    state: whisper_rs::WhisperState,
    #[allow(dead_code)] // context must stay alive -- it owns the C memory backing `state`
    context: whisper_rs::WhisperContext,
    is_multilingual: bool,
}
```

### Whisperfile

Spawns the Mozilla whisperfile binary as a child process server, polls for readiness, sends WAV data via HTTP multipart. Server auto-kills on Drop. Custom `MultipartForm` builder (no dependency on form libraries). Uses `ureq` for HTTP.

### OpenAI

Uses `async-openai` + `tokio`. Separate trait (`RemoteTranscriptionEngine`) with `async_trait`. Builder pattern via `derive_builder`. Handles Whisper-1 vs GPT-4o model differences (verbose_json vs json response format).

## What's NOT Here (Relevant Gaps for Rost)

- **No audio capture** -- no cpal, no microphone input. Library only takes WAV files or `&[f32]` samples.
- **No VAD** -- no voice activity detection. Expects pre-segmented audio.
- **No wake word** detection.
- **No TTS** -- purely STT.
- **No real-time streaming API** -- Moonshine streaming processes all audio then decodes, not frame-by-frame with partial results.
- **No resampling** -- strictly requires 16kHz/16bit/mono WAV. No format conversion.

## Dependencies Worth Noting

| Crate | Purpose | Notes |
|-------|---------|-------|
| `ort` 2.0.0-rc.10 | ONNX Runtime bindings | Pinned to exact RC version. CPU-only provider. |
| `whisper-rs` 0.13.2 | whisper.cpp bindings | Metal (macOS), Vulkan (Linux/Windows) |
| `ndarray` 0.16 | N-dimensional arrays | Used throughout ONNX pipeline for tensor manipulation |
| `rustfft` 6 | FFT for mel spectrogram | Pure Rust, no FFTW dependency |
| `hound` 3.5 | WAV file I/O | Read and write (for Whisperfile sample conversion) |
| `ureq` 3 | HTTP client | For Whisperfile server communication |
| `async-openai` 0.29 | OpenAI API client | For remote transcription |
| `thiserror` 2 | Error derive | Clean error hierarchy |
| `derive_builder` 0.20 | Builder pattern | Used for OpenAI request params |

## Key Takeaways for Rost

1. **The `SpeechModel` trait design is solid** -- `&mut self` + `&[f32]` + options struct is a clean API for local inference. Worth adopting or depending on directly.

2. **Parakeet int8 is the performance sweet spot** for English -- 20-30x realtime with timestamps. Better accuracy than Whisper tiny/base at similar speed.

3. **Moonshine streaming architecture** shows how to decompose an encoder-decoder model for incremental inference, but the current implementation still buffers all audio before decoding. True streaming would need a callback/channel pattern on top.

4. **Feature extraction in pure Rust** is proven here -- mel spectrogram, LFR, CMVN all work correctly without Python. Could be extracted as a standalone crate.

5. **Missing pieces for a voice assistant**: audio capture (cpal), VAD (silero-vad or webrtc-vad), wake word detection, and TTS all need separate solutions. This library is specifically and only the STT step.

6. **ONNX Runtime via `ort`** is the most flexible backend -- supports many model architectures with a single runtime. But it's CPU-only here; GPU would need CUDAExecutionProvider.
