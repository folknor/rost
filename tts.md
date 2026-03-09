# Local Speech-to-Speech AI

Source: https://news.ycombinator.com/item?id=46731068

## Key Insights

- Pipeline approach (STT → LLM → TTS) beats end-to-end models for complex reasoning
- Fits on single 16GB+ VRAM GPU
- Mac M-series works well via MLX
- Wake-word detection runs separately on microcontrollers
- True end-to-end models still less capable than modular pipelines

## STT (Speech-to-Text)

| Project | URL | Notes |
|---------|-----|-------|
| Handy | https://github.com/cjpais/Handy | Tauri desktop app, Parakeet V3, **CPU-only**, ~5x realtime on i5, auto language detect |
| Vosk | https://www.npmjs.com/package/vosk-browser | Browser-based STT |
| Whisper | OpenAI model | Classic choice, widely supported |

## TTS (Text-to-Speech)

| Project | URL | Notes |
|---------|-----|-------|
| Pocket-TTS | https://github.com/kyutai-labs/pocket-tts | 100M params, **CPU-only (2 cores)**, ~6x realtime, voice cloning |
| KittenTTS | https://github.com/kittenml/kittentts | Tiny 25MB model |
| Piper | Home Assistant default | Works with HA voice |
| Kokoro TTS | - | Streaming TTS option |

## End-to-End Speech Models

| Project | URL | Notes |
|---------|-----|-------|
| NVIDIA Personaplex | https://research.nvidia.com/labs/adlr/personaplex/ | Dual-channel input/output |
| Kyutai Moshi | https://github.com/kyutai-labs/moshi | MLX speech-to-speech |
| Delayed Streams | https://github.com/kyutai-labs/delayed-streams-modeling | Bleeding edge low latency |

## Frameworks & Tools

| Project | URL | Notes |
|---------|-----|-------|
| MLX Audio | https://github.com/Blaizzy/mlx-audio | Apple Silicon speech models |
| Pipecat | - | Glue framework for STT/LLM/TTS |
| Home Assistant Voice | https://www.home-assistant.io/voice-pe/ | Complete local solution |

## Complete Implementations

| Project | URL | Notes |
|---------|-----|-------|
| local_voice | https://github.com/andrewgph/local_voice | Mac-only, Whisper+Llama+Piper, 500-1500ms latency, **no remote** |
| Nemotron Setup | https://github.com/nsbk/nemotron-january-2026 | Docker ASR+LLM+TTS, **Tailscale HTTPS for remote**, WebRTC, works on RTX 30xx |
| Sogni Voice | https://github.com/Sogni-AI/sogni-voice | REST API for Mac M-class |
| Hear-Say | https://github.com/caseys/hear-say | TypeScript wrapper for macOS `say`/`hear`, uses native Apple TTS |
| Sayna | https://github.com/SaynaAI/sayna | Switchable providers |
| Supertonic | https://github.com/supertone-inc/supertonic | TTS option |

## Claude Code Voice Integration

| Project | URL | Notes |
|---------|-----|-------|
| VoiceMode MCP | https://github.com/mbailey/voicemode | **Best option.** MCP server, local Whisper, has "Remote Agent" for iOS/web |
| VoiceMode Docs | https://voice-mode.readthedocs.io/en/stable/integrations/claude-code/ | Setup guide |
| Speech-to-Text Linux MCP | https://mcpmarket.com/server/speech-to-text-linux | Push-to-talk via MCP |
| mcp-voice-hooks | https://github.com/johnmatthewtennant/mcp-voice-hooks | Browser-based, can interrupt Claude |
| claude-code-tools | https://github.com/pchalasani/claude-code-tools | Session management + TTS output (not STT input) |

## Remote Voice Architecture (for phone → plantasjen → Claude Code)

### Claude Code Headless Mode (-p flag)

No tmux needed. Claude Code has native programmatic mode:

```bash
# Start session, get JSON with session_id
claude -p "initial message" --output-format json

# Resume specific session
session_id=$(claude -p "start" --output-format json | jq -r '.session_id')
claude -p --resume "$session_id" "next message" --output-format json

# Pre-approve tools
claude -p "fix the bug" --allowedTools "Bash,Read,Edit"
```

Source: https://code.claude.com/docs/en/headless

### Session Management

**Key behavior:**
- Each `claude -p` call creates a **new session** by default
- Use `--resume <session_id>` to continue a conversation with full context
- JSON response includes `session_id` to store and reuse

**CRITICAL: Sessions are per-folder (cwd)**

Sessions are stored relative to the working directory. You **cannot** resume a session from a different folder:

```bash
# Create session in /tmp
/tmp$ claude -p "test" --output-format json | jq -r '.session_id'
# Returns: abc-123-def

# Resume from SAME folder - works
/tmp$ claude -p --resume "abc-123-def" "what did I say?"
# Returns: "You said test"

# Resume from DIFFERENT folder - FAILS
/home$ claude -p --resume "abc-123-def" "what did I say?"
# Returns: "No conversation found with session ID: abc-123-def"
```

**Implication for orchestrator:** Must always invoke `claude -p` with `cwd` set to the project's folder. Each project needs its own folder and session ID pairing.

**Useful flags:**
- `--session-id <uuid>` - Use a specific session ID (must be valid UUID)
- `--fork-session` - When resuming, create new ID instead of reusing original
- `--no-session-persistence` - Don't save session to disk

**Example flow:**
```bash
# First message - get session_id from response
cd /path/to/project
resp=$(claude -p "hello" --output-format json)
session_id=$(echo "$resp" | jq -r '.session_id')

# Subsequent messages - resume same session (MUST be same cwd)
cd /path/to/project  # Same folder!
claude -p --resume "$session_id" "what did I just say?" --output-format json
# Response: "You said hello"
```

### Permission Modes

In headless mode, `default` permission mode won't work (no interactive prompt).
Use one of these:

| Mode | Behavior |
|------|----------|
| `acceptEdits` | Auto-approves file edits, still prompts for Bash |
| `dontAsk` | Denies all unless in `--allowedTools` whitelist |
| `bypassPermissions` | Skips all checks (dangerous, use in sandbox only) |
| `plan` | Read-only mode, no modifications allowed |

```bash
# Whitelist approach (recommended)
claude -p "fix the bug" \
  --permission-mode dontAsk \
  --allowedTools "Bash(git *),Read,Edit,Write"
```

### --allowedTools Patterns

Supports glob-like patterns:

```bash
# Exact command
--allowedTools "Bash(npm run build)"

# Prefix match (note: space before *)
--allowedTools "Bash(git *)"      # matches: git status, git commit -m "x"
--allowedTools "Bash(npm run *)"  # matches: npm run build, npm run test

# Multiple tools
--allowedTools "Bash(git *),Bash(npm *),Read,Edit"

# Other tools
--allowedTools "WebFetch(domain:example.com)"
--allowedTools "mcp__puppeteer__*"
```

**Critical:** Space before `*` matters!
- `Bash(ls *)` matches `ls -la` but NOT `lsof`
- `Bash(ls*)` matches both `ls -la` AND `lsof`

### Permission Hooks (for phone approval)

To approve/deny commands from phone in real-time, use `PermissionRequest` hooks:

**In `.claude/settings.json`:**
```json
{
  "hooks": {
    "PermissionRequest": [
      {
        "matcher": "Bash",
        "hooks": [{
          "type": "command",
          "command": "/path/to/permission-handler.sh"
        }]
      }
    ]
  }
}
```

**Hook receives JSON on stdin:**
```json
{
  "tool_name": "Bash",
  "tool_input": {
    "command": "rm -rf node_modules",
    "description": "Delete node_modules"
  }
}
```

**Hook responds with:**
```json
{
  "hookSpecificOutput": {
    "hookEventName": "PermissionRequest",
    "decision": {
      "behavior": "allow"  // or "deny"
    }
  }
}
```

**Flow for phone approval:**
1. Claude requests permission → hook script runs
2. Script sends command details to orchestrator via HTTP/socket
3. Orchestrator forwards to phone WebSocket
4. User approves/denies on phone
5. Hook script receives response, outputs allow/deny JSON
6. Claude proceeds or aborts

Source: https://code.claude.com/docs/en/hooks

### Proposed Architecture

```
┌─────────────┐     WebSocket      ┌──────────────────┐
│ Android App │◄──────────────────►│ Orchestrator     │
│ - Record    │                    │ (plantasjen)     │
│ - Approve   │                    │ - Session map    │
│ - View resp │                    │ - Project list   │
└─────────────┘                    └────────┬─────────┘
                                            │
                              ┌─────────────┼─────────────┐
                              ▼             ▼             ▼
                        ┌─────────┐   ┌──────────┐  ┌───────────┐
                        │ STT     │   │ Claude   │  │ (optional)│
                        │ Whisper │   │ -p mode  │  │ tmux view │
                        └─────────┘   └──────────┘  └───────────┘
```

Flow:
1. Phone sends audio → Orchestrator
2. Orchestrator → STT → text
3. Text → Phone for approval
4. Approved → `claude -p --resume $session_id "text" --output-format json`
5. Parse JSON, send response text → Phone

## Recommended Stack

For a 3080 (plantasjen):
- STT: Parakeet V3 via Handy
- LLM: whatever
- TTS: Pocket-TTS

For Mac:
- MLX Audio or local_voice

---

# Implementation Plan

## Components to Build

### 1. Orchestrator Service (plantasjen)
**Language:** Python or Go (whatever you prefer)

**Responsibilities:**
- WebSocket server accepting phone connections
- Project configuration (name → folder path mapping)
- Session state management (project → claude session_id)
- Route audio to STT service
- Route approved text to Claude
- Send responses back to phone

**Config file example:**
```yaml
projects:
  - name: "webapp"
    path: "/home/user/projects/webapp"
    allowed_tools: ["Bash", "Read", "Edit"]
  - name: "scripts"
    path: "/home/user/projects/scripts"
    allowed_tools: ["Bash", "Read", "Edit", "Write"]

stt:
  engine: "whisper"  # or "parakeet"
  model: "large-v3"
  device: "cuda"

server:
  host: "0.0.0.0"
  port: 8765
```

**Key functions:**
- `start_session(project_name) -> session_id`
- `send_message(session_id, text) -> response`
- `list_sessions() -> [{project, session_id, last_active}]`
- `transcribe(audio_bytes) -> text`

### 2. STT Service (plantasjen)
**Options (pick one):**

| Option | Pros | Cons |
|--------|------|------|
| faster-whisper | GPU acceleration, well-tested | Larger model |
| Parakeet V3 | CPU-only, fast, auto language | Less tested |
| whisper.cpp | Low resource | More setup |

**Interface:**
```python
def transcribe(audio: bytes, format: str = "webm") -> str:
    # Returns transcribed text
```

**Could be:**
- Built into orchestrator (simpler)
- Separate HTTP service (more flexible, can swap engines)

### 3. Android App
**Tech options:**
- Kotlin native
- React Native
- Flutter

**Screens:**
1. **Project List** - Shows configured projects, active sessions indicator
2. **Session View** - Chat history, record button, approve/reject STT

**Features:**
- WebSocket connection to orchestrator
- Audio recording (WebM/Opus preferred for size)
- Push-to-talk or voice activity detection
- Display STT result for approval before sending
- Show Claude responses
- Reconnection handling

**Permissions needed:**
- RECORD_AUDIO
- INTERNET

### 4. (Optional) Desktop Viewer
For watching sessions live on plantasjen desktop.

**Options:**
- tmux wrapper: orchestrator runs claude in named tmux sessions
- Simple log tail: orchestrator logs all I/O to files
- Web UI: orchestrator serves a simple web page showing session logs

---

## Open Questions

### Architecture
- [x] **Orchestrator language?** → **Python** (faster to write, good async)
- [x] **STT as subprocess or separate service?** → Built into orchestrator (simpler)
- [x] **Audio format from phone?** → WebM/Opus from browser MediaRecorder
- [ ] **Multiple concurrent sessions?** One session per project, or allow multiple?

### STT
- [x] **Which Whisper variant?** → **faster-whisper** (GPU, well-tested)
- [x] **Model size?** → **small** (75-95x realtime, near-perfect accuracy)
- [ ] **Try Parakeet V3?** Could be worth testing since it's CPU-only and reportedly fast

### Claude Integration
- [x] **Tool permissions per project?** → Yes, use `--allowedTools` with patterns per project
- [ ] **Handle long-running commands?** Claude -p will block. Timeout? Async with polling?
- [x] **Session persistence?** → Use `--resume <session_id>` from JSON response
- [x] **Working directory?** → Yes, run claude from project dir (cwd matters)
- [x] **Real-time permission approval?** → Use PermissionRequest hooks

### Android App
- [x] **Framework?** → **Web app** (works now, native app later if needed)
- [x] **Voice activation?** → Push-to-talk (hold button)
- [ ] **Offline handling?** Queue messages when disconnected?

### Security / Network
- [ ] **Auth needed?** If on home LAN/Tailscale, maybe just IP allowlist
- [x] **TLS for WebSocket?** → **wss:// via Tailscale serve** (required for phone mic)
- [x] **Tailscale only?** → Yes, using `tailscale serve` for HTTPS proxy

### Nice-to-haves (later)
- [ ] TTS response readback on phone?
- [ ] Interrupt Claude mid-response?
- [ ] Image/screenshot input from phone?
- [ ] File picker to attach context?

---

## Getting Started (suggested order)

1. ✅ **Set up STT on plantasjen**
   - faster-whisper small model (75-95x realtime)
   - Tested with sample audio files
   - ~1s transcription for 50s audio

2. ✅ **Build minimal orchestrator**
   - WebSocket server on port 8765
   - Hardcoded single project
   - Shell out to `claude -p`
   - Session persistence via --resume

3. ✅ **Build minimal Android app**
   - Web app instead (works on any phone)
   - Connect via Tailscale HTTPS
   - Record audio, send bytes
   - Show response text

4. **Iterate**
   - [x] Add STT approval step
   - [x] Add multiple projects (projects.json, CRUD via WebSocket)
   - [x] Add config file (projects.json)
   - [x] Add permission approval from phone (hooks)
   - [ ] Build & test Android app (Kotlin, native notifications)
   - [ ] Fix web UI "Transcribing..." hang (reported but not debugged)
   - [ ] Make server URL configurable in Android app (hardcoded to plantasjen)
   - [ ] Notify phone when Claude is done / ready for input
   - [ ] TTS response readback on phone
   - [ ] Image/screenshot input from phone
   - [ ] Auth (currently relies on Tailscale network only)
   - [ ] Handle long-running Claude commands (timeout/async)
   - [ ] Interrupt Claude mid-response

---

## Reference Commands

```bash
# Test claude headless mode
cd /path/to/project
claude -p "what files are here?" --output-format json | jq .

# Get session ID
claude -p "hello" --output-format json | jq -r '.session_id'

# Resume session
claude -p --resume "session-id-here" "next message" --output-format json

# Test faster-whisper (if installed)
faster-whisper audio.wav --model large-v3 --device cuda
```
