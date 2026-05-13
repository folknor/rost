# Home Assistant Local Voice Journey - Lessons for Røst

Source: [My Journey to a Reliable and Enjoyable Locally-Hosted Voice Assistant](https://community.home-assistant.io/t/my-journey-to-a-reliable-and-enjoyable-locally-hosted-voice-assistant/944860)
Author: skye-harris (NickM-27)

A comprehensive write-up of building a reliable, fully local voice assistant on
Home Assistant. GPU-accelerated, multi-satellite, with custom wake word, web
search tools, camera vision, and music playback - all locally hosted.

---

## Hardware

- Beelink MiniPC + USB4 eGPU enclosure for inference
- Voice satellites: HA Voice Preview, Satellite1 Squircle, Pixel 7a (View Assist)
- GPU benchmarks (end-to-end response time):

| GPU              | VRAM | Models                    | Response |
|------------------|------|---------------------------|----------|
| RTX 3090         | 24GB | 20-30B MoE, 9B Dense     | 1-2s     |
| RX 7900XTX       | 24GB | 20-30B MoE, 9B Dense     | 1-2s     |
| RTX 5060Ti       | 16GB | 20B MoE, 9B Dense        | 1.5-3s   |
| RX 9060XT        | 16GB | 20B MoE, 9B Dense        | 1.5-4s   |
| RTX 3050         | 8GB  | 4B Dense                 | 3s       |

## Software Stack

| Component   | Choice                                      | Notes                                            |
|-------------|---------------------------------------------|--------------------------------------------------|
| LLM runner  | **llama.cpp** (not Ollama)                  | Better perf than Ollama wrapper                  |
| STT         | **Nvidia Parakeet V2** via ONNX/OpenVINO    | ~0.3s inference. Alt: Faster Whisper (CPU, slower) |
| TTS         | **Kokoro TTS** (GPU)                        | Handles currency/phone/addresses well            |
| TTS (CPU)   | Piper TTS                                   | Struggles with special text formats              |
| Wake word   | **microWakeWord** (custom-trained)          | ~30 min GPU training, low false-positive rate    |
| HA ↔ LLM    | hass_local_openai_llm                       | OpenAI-compatible API bridge                     |
| LLM tools   | llm_intents                                 | Web search, places, weather, YouTube, calculator |

## STT: Nvidia Parakeet V2

- ~0.3s inference via ONNX/OpenVINO - much faster than Whisper
- Used through Wyoming ONNX ASR integration
- CPU fallback: Rhasspy Faster Whisper with Parakeet V2 (slower)
- **Røst relevance**: We use nb-whisper for Norwegian dialect normalization, so
  can't directly swap - but worth checking if Parakeet has Norwegian support or
  fine-tunes

## TTS: Kokoro vs Piper

- Kokoro handles multiple voices/tones, correctly reads currency, phone numbers,
  addresses - Piper struggles with all of these
- **Røst relevance**: We currently use espeak-ng + ONNX (Piper-style). Kokoro
  could be a quality upgrade if ONNX models become available for Norwegian

## Wake Word: microWakeWord

Two related projects:

### OHF-Voice/micro-wake-word
- GitHub: https://github.com/OHF-Voice/micro-wake-word
- Two-stage pipeline: spectrogram preprocessing → MixConv streaming inference
- Audio: 16kHz mono → 40 spectrogram features every 10ms
- Architecture: mixed depthwise convolutions (from Google's kws_streaming)
- Output: TFLite quantized streaming models for edge/embedded
- Training: synthetic samples via Piper, SpecAugment augmentation
- Detection: consistent prediction across multiple 30ms windows
- Pre-trained models at esphome/micro-wake-word-models
- **Not ONNX** - uses TFLite. Training custom words is "advanced users only"

### TaterTotterson/microWakeWord-Trainer-Nvidia-Docker
- GitHub: https://github.com/TaterTotterson/microWakeWord-Trainer-Nvidia-Docker
- Web UI for training custom wake words (localhost:8888)
- Enter wake word → optionally record samples → click Train
- Auto-synthesizes TTS samples if no recordings provided
- Personal recordings get augmented and weighted for better real-world accuracy
- Output: `<wake_word>.tflite` + `.json` metadata
- First run downloads large training datasets (background noise, speech corpora)
- Requires NVIDIA GPU (`--gpus all`)

### Comparison with Røst's approach
- We use openWakeWord ONNX + custom DTW enrollment (no training needed)
- microWakeWord requires GPU training but likely achieves lower false-positive rates
- Their approach: full neural network per wake word vs our DTW on embeddings
- Trade-off: our enrollment is instant (record 3 samples), theirs takes ~30 min

## LLM Tool Integration: llm_intents

GitHub: https://github.com/skye-harris/llm_intents

Modular tool system that gives the LLM capabilities beyond device control:

| Tool              | Provider        | Notes                                  |
|-------------------|-----------------|----------------------------------------|
| Web Search        | Brave / SearXNG | Snippet-rich results, 2hr cache        |
| Place Search      | Google Places   | Ratings, hours, status                 |
| Wikipedia         | Public API      | Article summaries                      |
| Weather Forecast  | HA integration  | Hourly/daily from existing entities    |
| YouTube Search    | Google API      | Search + playback on TVs/receivers     |
| Calculator        | Built-in        | Math expressions, min/max/average      |
| Unit Converter    | Built-in        | Kitchen volumes (cups, ml, etc.)       |
| Calendar          | Built-in        | Day-of-week for dates                  |

Each tool is independently configurable. 2-hour caching layer reduces API usage.

**Røst relevance**: We could define a similar tool registry for Claude. Currently
we just pipe text to `claude -p` - adding structured tool definitions would let
Claude call home automation, web search, etc.

## LLM Bridge: hass_local_openai_llm

GitHub: https://github.com/skye-harris/hass_local_openai_llm

Connects HA to any OpenAI-compatible API (llama.cpp, vLLM, LM Studio, Ollama):

- Streamed responses + TTS streaming
- Auto tag stripping, emoji removal
- Parallel tool calling
- Conversation history trimming (prevents context overflow)
- Minimum 8K context recommended
- Experimental RAG via Weaviate vector DB
- Custom Jinja2 chat template args

## Trigger Scripts & Action Definitions

The most architecturally interesting part - how voice commands map to actions.

### Pattern: Sentence Triggers with Slots

```yaml
triggers:
  - trigger: conversation
    command:
      - Play {music}
    id: play
  - trigger: conversation
    command: Stop playing
    id: stop
```

Named slots (`{music}`, `{genre}`, `{device}`) are extracted from speech and
passed as variables to action sequences.

### Pattern: Satellite-to-Device Mapping

```yaml
variables:
  satellite_player_map: |
    {{
      {
        "assist_satellite.home_assistant_voice_xyz123": "media_player.my_speaker",
      }
    }}
  target_player: |
    {{ satellite_player_map.get(trigger.satellite_id, "media_player.default") }}
```

Maps which voice satellite triggered the command to the correct target device.
Enables "Play jazz" to play on the speaker nearest to whichever mic heard you.

### Pattern: LLM Summarization of Structured Data

Weather override intercepts specific phrases:

```yaml
triggers:
  - trigger: conversation
    command:
      - What is the weather
      - What's the weather
```

Fetches hourly forecast via `weather.get_forecasts`, then pipes the raw data
through `ai_task.generate_data` with prompt "summarize in one to two sentences."

### Pattern: Vision + Camera Analysis

```yaml
attachments:
  media_content_id: media-source://camera/camera.{{ camera_snake_case }}
  media_content_type: application/vnd.apple.mpegurl
```

Sends camera frame + Frigate object counts to a vision-capable LLM via
`ai_task.generate_data`. Enables "Who is at my door?" or "What's in the backyard?"

### Pattern: Slot Normalization

```yaml
playlistname: >
  {{ trigger.slots.genre | replace('jacking', 'jackin')
  | replace('old school', 'oldschool') }}
```

Maps spoken words to library-compatible search terms before querying Music Assistant.

### Key Design Elements

1. **Sentence triggers** with named slots for structured extraction
2. **Variable maps** to resolve context (which satellite → which speaker)
3. **Conditional sequences** branch on trigger ID (play vs stop)
4. **AI task bridge** - LLM summarizes raw data for TTS-friendly output
5. **Response variables** capture action outputs for chaining

## Prompt Engineering

Author's key insight: **"The prompt will make or break your voice experience."**

Prompt structure (gist: github.com/NickM-27/b83d2c8434cb7b01f27adf85638b1df1):

- Identity/purpose section
- Dedicated section per service (weather, places, search)
- Explicit tool-calling triggers ("when user asks about weather, ALWAYS call...")
- Emoji removal (required multiple prompt sections to enforce)
- Unclear request hierarchy:
  - Question → answer it
  - Statement → remain silent
  - Garbled input → ask to repeat
- Example output formats for desired responses
- Iterative refinement using ChatGPT for feedback loops

### Røst relevance
We should build a similar structured prompt for `claude -p`:
- Sections for each capability (home control, web search, dictation)
- Explicit instructions for garbled transcription handling
- Response format optimized for TTS (no emoji, no markdown, concise)

## Model Selection & Quantization

- Default Ollama models use low quantization (Q4_K) - unreliable
- Q6_K_XL or Q8_0 from HuggingFace dramatically better
- Recommended: GPT-OSS:20B MXFP4, Qwen3.5-35B-A3B, Qwen3-VL:8B (vision)
- Context window: 8K minimum, more entities = more context needed
- **Not directly relevant** to Røst (we use Claude API), but good reference if
  we ever add a local LLM fallback

## Context Window Management

Critical issue: exposing too many HA entities overflows context.

Solutions:
- Group entities (all living room lights → one group)
- Reduce exposed tools to only what's needed
- Increase context window if VRAM allows
- Optimize prompt size

**Røst relevance**: When integrating with Home Assistant, be selective about what
state we send to Claude. Group devices, summarize state rather than dumping raw
entity lists.

## Latency Breakdown

- STT (Parakeet V2 ONNX): ~0.3s
- LLM (RTX 3090, 20B MoE): 1-2s total
- Best end-to-end: ~1-2s wake-to-response
- **Our target**: comparable, with Claude API being the likely bottleneck

## Lessons for Røst

### Immediately actionable
1. **Structured prompt for Claude** - sections per capability, garbled input
   handling, TTS-friendly output format
2. **Command/action registry** - define trigger patterns with slots, map to
   actions (inspired by HA sentence triggers)
3. **Satellite→device mapping** - if we support multiple mics/speakers, map
   which mic heard the command to the nearest speaker

### Worth investigating
4. **Kokoro TTS** - quality upgrade over espeak-ng/Piper for Norwegian?
5. **Parakeet V2** - faster than Whisper, check Norwegian support
6. **Vision integration** - camera frame → Claude vision for "what do you see?"
7. **AI task bridge** - use LLM to summarize structured data before TTS

### Architecture patterns to adopt
8. **Slot extraction from transcription** - parse "{command} {argument}" patterns
   before sending to Claude (saves tokens, enables local-only commands)
9. **Response caching** - cache frequent queries (weather, device state) to
   reduce API calls
10. **Tool definitions** - give Claude structured tools (web search, HA control,
    calendar) rather than free-form text
