# Røst

Voice interface for Claude Code. Speak into your phone, get responses from Claude.

```
Phone → WebSocket → STT (faster-whisper) → Claude -p → Response → Phone
```

## Requirements

- Python 3.11+
- NVIDIA GPU with CUDA 12 (for faster-whisper)
- ffmpeg
- Tailscale (for phone access)

## Setup

```bash
# Install dependencies
uv sync

# Download STT models (first run)
uv run python -c "
from main import get_whisper_model
get_whisper_model()
"

# Set up Tailscale operator (one-time, enables serve without sudo)
sudo tailscale set --operator=$USER
```

## Usage

```bash
# Start the server
uv run python main.py

# Expose via Tailscale HTTPS (required for phone mic access)
tailscale serve --bg http://localhost:8765

# Access from phone
# https://<your-machine>.tail-net.ts.net
```

## How it works

1. Open the web UI on your phone
2. Hold the "Record" button and speak
3. Release to get transcription
4. Tap "Send to Claude" to approve
5. See Claude's response

## Files

```
main.py              # WebSocket server + STT + Claude integration
web/index.html       # Mobile web UI
permission-hook.sh   # Hook script for permission approval from phone
test_client.py       # CLI test client
test_stt.py          # STT model benchmarks
models/              # Symlink to model storage
```

## Permission Approval from Phone

To approve/deny Claude's tool usage from your phone in real-time:

1. Copy the hook config to your project:
   ```bash
   cp -r example-config/.claude /path/to/your/project/
   ```

2. Edit the path in `.claude/settings.json` if needed:
   ```json
   {
     "hooks": {
       "PermissionRequest": [{
         "matcher": "",
         "hooks": [{
           "type": "command",
           "command": "/home/folk/Programs/røst/permission-hook.sh"
         }]
       }]
     }
   }
   ```

3. When Claude needs permission, your phone will vibrate and show the request.
   Tap "Allow" or "Deny" to respond.

The hook communicates with Røst on port 8766 (separate from WebSocket on 8765).

## Configuration

Edit `main.py` to change:

```python
PROJECT = {
    "name": "default",
    "path": Path.home() / "Projects",  # Working directory for Claude
    "allowed_tools": ["Bash", "Read", "Edit", "Write", "Glob", "Grep"],
}
```

## Testing

```bash
# Test WebSocket connection
uv run python test_client.py ping

# Test audio transcription
uv run python test_client.py audio recording.mp3

# Test Claude integration
uv run python test_client.py text "What is 2+2?"

# Benchmark STT models
uv run python test_stt.py --whisper recording.mp3
```

## Performance

STT benchmarks on RTX 3080:

| Model | Speed | Notes |
|-------|-------|-------|
| faster-whisper/small | 75-95x realtime | Best balance |
| faster-whisper/medium | 46-52x | Slightly better quality |
| faster-whisper/large-v3 | 28-34x | Highest accuracy |
| vosk/small | 20-25x | CPU-only, misses technical terms |
| vosk/large | 6-8x | CPU-only |

## License

MIT
