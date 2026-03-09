# Røst - Voice Interface for Claude Code

Voice orchestrator: Phone → WebSocket → STT → Claude -p → Response → Phone

## Architecture

- **main.py** - Python async server (WebSocket + HTTP)
  - Port 8765: WebSocket for clients + static file serving (web/)
  - Port 8766: HTTP endpoint for permission hook callbacks
  - STT via faster-whisper (small model, GPU/CUDA)
  - Shells out to `claude -p` with `--resume` and `--output-format json`
- **web/index.html** - Mobile web UI (push-to-talk, project management)
- **android/** - Native Kotlin Android app (WIP)
- **permission-hook.sh** - Claude hook script that forwards permission requests to the server
- **start.sh / stop.sh** - Server lifecycle scripts, logs to `server.log`
- **projects.json** - Runtime project config (name → path + session_id mapping)
- **tts.md** - Research notes and implementation plan

## Key Concepts

- **Sessions are per-folder**: `claude -p --resume <id>` only works from the same cwd. The server must always set `cwd` to the project's folder.
- **Projects** are folders under `/home/folk/Programs`. Each gets a session_id on first Claude invocation.
- **Permission hooks**: Claude's `PermissionRequest` hook calls `permission-hook.sh`, which POSTs to port 8766, which forwards to connected WebSocket clients for approval.
- HTTPS via `tailscale serve --bg http://localhost:8765` (required for phone mic access via MediaDevices API).

## Running

```bash
./start.sh          # Start server (background, logs to server.log)
./stop.sh           # Stop server
tail -f server.log  # Watch logs
```

Requires: `uv`, `ffmpeg`, CUDA 12 libs, faster-whisper model downloaded to `models/`.

## Dependencies

Managed by uv. Key packages: `faster-whisper`, `websockets`, `numpy`.

## Style

- Python 3.11+, async/await throughout
- No frameworks beyond websockets library
- JSON over WebSocket for all client-server communication
- Keep it simple - no over-engineering
