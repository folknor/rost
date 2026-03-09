# quiet-crab Research Notes

Pure Rust Whisper implementation using the [burn](https://burn.dev/) ML framework. No C/C++ bindings anywhere -- born out of frustration getting whisper.cpp bindings to build on NixOS.

Source: https://github.com/... (cloned to `research/quiet-crab/`)

## What It Is

A library crate (`quiet_crab`) that runs OpenAI Whisper speech-to-text entirely in Rust. It loads HuggingFace safetensors weights directly, runs inference via burn's `wgpu` (GPU) or `ndarray` (CPU) backends, and handles the full pipeline: audio decode -> resample -> mel spectrogram -> encoder -> greedy decode -> text.

## Architecture

```
audio file (mp3/wav/flac)
  |  symphonia (decode)
  |  rubato (resample to 16kHz)
  v
mono f32 samples, chunked to 30s
  |  rustfft (STFT)
  |  mel filterbank (hand-rolled)
  v
log-mel spectrogram [n_mels, 3000]
  |  burn Conv1d + GELU + sinusoidal pos embed
  |  N x EncoderBlock (pre-norm transformer)
  v
encoder hidden states
  |  token embedding + learned pos embed
  |  N x DecoderBlock (causal self-attn + cross-attn + FFN)
  |  weight-tied output projection
  v
greedy argmax decode -> token IDs -> BPE decode -> text
```

Four modules: `audio`, `model`, `inference`, `tokenizer`.

## Key Design Decisions

### 1. burn as the ML framework

burn gives you:
- Backend-generic code via `B: Backend` type parameter -- same model code runs on CPU (`NdArray`) or GPU (`Wgpu`)
- `#[derive(Module)]` for automatic parameter registration, serialization
- `burn-store` crate with `SafetensorsStore` for loading HF weights with regex key remapping

The backend is chosen at the call site:
```rust
type Backend = Wgpu;  // or NdArray for CPU
let model = WhisperModel::<Backend>::from_safetensors(&params, "model.safetensors", &device)?;
```

### 2. Weight loading via key remapping (not manual assignment)

The `from_safetensors` method uses `burn_store`'s regex remapping to translate PyTorch weight names to burn module paths. This is the most interesting pattern in the codebase -- about 15 regex rules that bridge the naming gap:

```rust
.with_key_remapping("^model\\.", "")                           // strip "model." prefix
.with_key_remapping("encoder\\.layers\\.(\\d+)\\.", "encoder.blocks.$1.")  // layers -> blocks
.with_key_remapping("\\.self_attn_layer_norm\\.", ".norm1.")    // HF norm names -> numbered
.with_key_remapping("\\.fc1\\.", ".ffn.fc1.")                   // fc1/fc2 -> nested under ffn
.with_key_remapping("decoder\\.embed_tokens\\.", "decoder.token_embedding.")
```

This means burn field names must match the remapped keys exactly. Comment in `attention.rs` warns:
> "these values are the field names inside of .safetensor files and changing them will break loading"

### 3. Hand-rolled mel spectrogram

Instead of using a library, the mel spectrogram is computed from scratch:
- Hann window -> FFT (via `rustfft`) -> power spectrum -> triangular mel filterbank -> log scale -> clamp -> normalize
- Constants match Whisper paper exactly: 16kHz, 400-sample frames (25ms), 160-sample hop (10ms), 80 or 128 mel bins
- The code has unusually good comments explaining *why* each DSP step exists (Nyquist, spectral leakage, mel scale)

### 4. Audio pipeline uses symphonia + rubato

- `symphonia`: pure-Rust audio decoder (mp3, wav, pcm) -- no ffmpeg dependency
- `rubato`: FFT-based resampling to 16kHz
- Author notes the preprocessing file was Claude-generated ("I didn't want to figure this out")

### 5. Greedy-only decoding

No beam search. Autoregressive greedy decode: encode once, then loop up to `max_target_positions` (448) calling `model.decode()` with growing token sequence, argmax on last position's logits.

Timestamp logic is implemented: forces timestamps to be monotonic, paired, and respects `<|notimestamps|>`.

### 6. Encoder: sinusoidal positional embeddings (computed, not learned)

The encoder uses fixed sinusoidal positional embeddings computed at forward time, while the decoder uses learned positional embeddings (via `Embedding`). This matches the original Whisper architecture.

## Dependencies

| Crate | Purpose |
|-------|---------|
| `burn` (0.20.1, features: wgpu, ndarray) | ML framework, tensor ops, GPU/CPU backends |
| `burn-store` (0.20.1, safetensors) | Load HF safetensors weights |
| `rustfft` (6.2) | FFT for spectrogram computation |
| `symphonia` (0.5, mp3+pcm+wav) | Pure-Rust audio decoding |
| `rubato` (0.15) | Audio resampling |
| `tokenizers` (0.19) | HuggingFace BPE tokenizer |
| `hound` (3.5.1) | WAV reading (listed but may be unused given symphonia) |
| `anyhow` (1.0) | Error handling |
| `zip` (=7.2.0) | Pinned due to burn bug (#4464) |

Total: zero C/C++ dependencies in the core path. GPU via Vulkan/wgpu (not CUDA).

## Model Support

- Tested working: small, medium, large, large-v2 (both NdArray and Wgpu)
- Not working: large-v3 (different architecture, 128 mel bins -- config exists but marked unsupported)
- Untested: tiny, base
- No quantization support

## Maturity Assessment

**Early-stage but functional.** The core pipeline works end to end.

Strengths:
- Clean, well-documented code with good comments explaining DSP concepts
- Unit tests for each module (encoder, decoder, attention, FFN, positional embeddings)
- Backend-generic -- same code on CPU and GPU
- Zero C/C++ dependencies -- builds cleanly on NixOS (the original motivation)
- NixOS flake with Vulkan/NVIDIA setup included

Gaps:
- No streaming/real-time support (batch-only, 30s chunks)
- Greedy decode only (no beam search, no temperature sampling)
- No KV cache -- full sequence re-decoded every step (O(n^2) per chunk)
- Not published as a crate yet
- No benchmarks or performance numbers
- Encoder output is not cached across decoder steps within `greedy_decode` -- it clones `encoder_out` each iteration but that's just a reference count bump in burn
- The `hound` dependency appears unused (symphonia handles WAV)

## Relevance to Rost Voice Assistant

**Useful as a reference implementation, not as a drop-in solution.** For a real-time voice assistant:

1. **Missing KV cache is the biggest issue.** Each decode step re-runs attention over all previous tokens. For 448 max tokens, this is very slow.

2. **No streaming.** You'd need to add chunked/streaming inference to avoid waiting for full 30s segments.

3. **wgpu backend is interesting** -- it's cross-platform GPU via Vulkan without needing CUDA. But performance vs. whisper.cpp with CUDA is likely much worse.

4. **The audio pipeline (symphonia + rubato + hand-rolled mel) is solid** and could be reused independently.

5. **burn's weight-loading pattern** (safetensors + regex key remapping) is worth understanding -- it's much cleaner than manual weight assignment.

6. **For a production Rust voice path**, whisper-rs (whisper.cpp bindings) or candle-whisper (Hugging Face's Rust ML framework) are likely faster. quiet-crab's value is in being a readable, self-contained reference with zero native dependencies.
