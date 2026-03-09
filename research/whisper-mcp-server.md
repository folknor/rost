# whisper-mcp-server Research Notes

**Repo**: github.com/nizovtsevnv/whisper-mcp-server
**What it is**: A Rust binary that wraps whisper.cpp as an MCP (Model Context Protocol) server. Exposes a single `transcribe` tool over stdio or HTTP, letting any MCP client (Claude Desktop, etc.) send audio and get back text.

## What's cool / unique

- **MCP-native STT**: Rather than being a standalone service, it plugs directly into the Claude ecosystem via MCP. Claude can call `transcribe` as a tool, passing file paths or base64 audio.
- **Zero ffmpeg dependency**: Handles WAV (hound), OGG/Opus (opus+ogg crates), and MP3/FLAC/AAC/Vorbis (symphonia) natively in Rust. This is the right approach for a self-contained binary.
- **Dual transport**: stdio (for local MCP clients) and HTTP with Bearer auth + session management (for remote). The HTTP transport uses axum and implements MCP Streamable HTTP spec with `Mcp-Session-Id` headers.
- **Fully static musl builds**: The flake.nix has a clever trick for forcing static linkage with musl by creating linker script shims that redirect `libstdc++.so` to `libstdc++.a`.
- **Aggressive release profile**: `lto = "fat"`, `codegen-units = 1`, `opt-level = "z"`, `strip = "symbols"`, `panic = "abort"` -- maximally small binary.

## What it does NOT have

- No audio capture (no cpal) -- it's purely server-side, receives pre-recorded audio
- No VAD (voice activity detection)
- No wake word detection
- No TTS
- No streaming/real-time transcription -- batch only (full audio in, text out)

## Architecture

Five modules, very flat:

```
main.rs      -- clap CLI, loads WhisperContext into Arc, picks transport
mcp.rs       -- JSON-RPC 2.0 dispatch (hand-rolled, no framework)
http.rs      -- axum server with Bearer auth + session tracking (HashSet<String> behind Mutex)
transcribe.rs -- whisper-rs inference wrapper
audio.rs      -- format decoding + resampling
```

The WhisperContext is `Arc`-shared. For HTTP, whisper inference runs on `spawn_blocking` since it's CPU-bound. The stdio loop is synchronous.

## How it uses whisper-rs

Clean and minimal. Key pattern:

```rust
// One-time setup (main.rs)
let ctx = WhisperContext::new_with_params(&args.model, WhisperContextParameters::default());
let ctx = Arc::new(ctx);

// Per-request (transcribe.rs)
let mut state = ctx.create_state()?;  // state is per-inference, not shared
let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
params.set_language(Some(language));  // or omit for auto-detect
params.set_n_threads(threads);
params.set_print_special(false);
params.set_print_progress(false);
params.set_print_realtime(false);
params.set_print_timestamps(false);

state.full(params, &samples)?;  // blocking inference

// Extract text from segments
let n_segments = state.full_n_segments()?;
for i in 0..n_segments {
    text.push_str(&state.full_get_segment_text(i)?);
}
```

Important detail: `ctx.create_state()` creates a per-inference state, so the shared `Arc<WhisperContext>` is thread-safe for concurrent requests. The context holds the model weights; the state holds inference temporaries.

## Audio pipeline (audio.rs)

All decoders follow the same pattern: decode -> to_mono -> resample to 16kHz.

**Resampling** is linear interpolation (not sinc/polyphase). Simple but sufficient for speech:

```rust
fn resample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    let ratio = to_rate as f64 / from_rate as f64;
    let output_len = (samples.len() as f64 * ratio).ceil() as usize;
    // Linear interpolation between adjacent samples
    let sample = samples[idx] * (1.0 - frac) + samples[idx + 1] * frac;
}
```

**Opus decoding** manually parses OpusHead/OpusTags packets from the OGG container, then decodes audio packets. Opus always decodes at 48kHz, then resamples to 16kHz.

**Symphonia** handles everything else (MP3, FLAC, AAC, Vorbis) with format auto-detection via file extension hint.

**Mono conversion**: averages all channels: `frame.iter().sum::<f32>() / channels as f32`

## Dependencies (Cargo.toml)

| Crate | Version | Purpose |
|-------|---------|---------|
| whisper-rs | 0.14 | whisper.cpp bindings (optional `cuda` feature) |
| clap | 4 (derive) | CLI args |
| serde + serde_json | 1 | JSON-RPC serialization |
| base64 | 0.22 | Decoding base64 audio input |
| hound | 3.5 | WAV decoding |
| symphonia | 0.5 | MP3, FLAC, AAC, Vorbis, PCM, ADPCM, OGG |
| opus | 0.3 | Opus codec |
| ogg | 0.9 | OGG container |
| axum | 0.8 | HTTP server |
| tokio | 1 | Async runtime (rt-multi-thread) |
| uuid | 1 (v4) | Session IDs |
| tracing + tracing-subscriber | 0.1/0.3 | Logging to stderr |

Build deps (via whisper-rs): cmake, libclang (bindgen).

## Takeaways for Rost

**Reusable patterns**:
- The whisper-rs usage pattern (Arc context + per-request state) is exactly what we need
- The audio decoding approach (hound for WAV, symphonia for everything else) eliminates ffmpeg
- Linear resampling is fine for speech -- no need for a fancy resampler crate
- `SamplingStrategy::Greedy { best_of: 1 }` is the right choice for low-latency STT

**What we'd add**:
- cpal for live audio capture
- VAD (silero-vad or webrtc-vad) to detect speech boundaries
- Wake word detection (porcupine, or whisper-based keyword spotting)
- Streaming: feed audio chunks incrementally rather than batch
- TTS output (likely via a separate engine)

**What to skip from this project**:
- The MCP protocol layer -- we're building a direct voice interface, not an MCP server
- The HTTP transport -- we'll use WebSocket for real-time audio streaming
- The hand-rolled JSON-RPC dispatch -- unnecessary complexity for our use case
