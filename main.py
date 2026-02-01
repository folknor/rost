#!/usr/bin/env python3
"""
Røst - Voice orchestrator for Claude Code.

Phone → WebSocket → STT → Claude -p → Response → Phone
"""

import asyncio
import json
import subprocess
import uuid
from http import HTTPStatus
from pathlib import Path

import numpy as np
import websockets

# Config
HOST = "0.0.0.0"
WS_PORT = 8765
HOOK_PORT = 8766  # HTTP port for permission hooks
SAMPLE_RATE = 16000
WEB_DIR = Path(__file__).parent / "web"

# Models directory (symlinked to external storage)
MODELS_DIR = Path(__file__).parent / "models"

# Hardcoded project for now
PROJECT = {
    "name": "default",
    "path": Path.home() / "Projects",
    "allowed_tools": ["Bash", "Read", "Edit", "Write", "Glob", "Grep"],
}

# Session storage: project_name -> session_id
sessions: dict[str, str] = {}

# Whisper model (loaded lazily)
_whisper_model = None

# Connected WebSocket clients
connected_clients: set = set()

# Pending permission requests: request_id -> asyncio.Future
pending_permissions: dict[str, asyncio.Future] = {}


def get_whisper_model():
    """Load whisper model on first use."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        cache_dir = MODELS_DIR / "faster-whisper"
        print("Loading faster-whisper small model...")
        _whisper_model = WhisperModel(
            "small",
            device="cuda",
            compute_type="float16",
            download_root=str(cache_dir),
        )
        print("Model loaded.")
    return _whisper_model


def transcribe(audio_bytes: bytes) -> str:
    """Transcribe audio bytes to text."""
    import tempfile

    # Write to temp file since ffmpeg can't always handle pipes for seeking formats
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as f:
        f.write(audio_bytes)
        temp_path = f.name

    try:
        # Convert audio to 16kHz mono float32 using ffmpeg
        result = subprocess.run(
            [
                "ffmpeg", "-i", temp_path,
                "-ar", str(SAMPLE_RATE),
                "-ac", "1",
                "-f", "s16le",
                "-loglevel", "error",
                "pipe:1"
            ],
            capture_output=True,
        )
    finally:
        Path(temp_path).unlink(missing_ok=True)

    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg error: {result.stderr.decode()}")

    audio_int16 = np.frombuffer(result.stdout, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32767.0

    # Transcribe
    model = get_whisper_model()
    segments, _ = model.transcribe(audio_float32, beam_size=5)
    text = " ".join(seg.text for seg in segments).strip()

    return text


async def send_to_claude(text: str, project_name: str = "default") -> str:
    """Send text to Claude -p and return response."""
    project = PROJECT  # For now, ignore project_name

    cmd = ["claude", "-p", text, "--output-format", "json"]

    # Add allowed tools
    if project["allowed_tools"]:
        cmd.extend(["--allowedTools", ",".join(project["allowed_tools"])])

    # Resume session if exists
    if project_name in sessions:
        cmd.extend(["--resume", sessions[project_name]])

    # Run in project directory
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(project["path"]),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    stdout, stderr = await proc.communicate()

    if proc.returncode != 0:
        error = stderr.decode() if stderr else "Unknown error"
        return f"Error: {error}"

    try:
        response = json.loads(stdout.decode())
        # Store session ID for future messages
        if "session_id" in response:
            sessions[project_name] = response["session_id"]

        # Extract the response text
        # Claude -p JSON format has 'result' field
        return response.get("result", response.get("text", str(response)))
    except json.JSONDecodeError:
        return stdout.decode()


async def handle_client(websocket):
    """Handle a connected client."""
    client_id = websocket.remote_address
    print(f"Client connected: {client_id}")
    connected_clients.add(websocket)

    try:
        async for message in websocket:
            # Handle different message types
            if isinstance(message, bytes):
                # Audio data - transcribe it
                print(f"Received {len(message)} bytes of audio")

                try:
                    text = transcribe(message)
                    print(f"Transcribed: {text}")

                    # Send transcription for approval
                    await websocket.send(json.dumps({
                        "type": "transcription",
                        "text": text,
                    }))
                except Exception as e:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": f"Transcription failed: {e}",
                    }))

            elif isinstance(message, str):
                # JSON command
                try:
                    data = json.loads(message)
                    msg_type = data.get("type")

                    if msg_type == "approve":
                        # User approved transcription, send to Claude
                        text = data.get("text", "")
                        project = data.get("project", "default")

                        print(f"Sending to Claude: {text[:100]}...")

                        await websocket.send(json.dumps({
                            "type": "status",
                            "message": "Thinking...",
                        }))

                        response = await send_to_claude(text, project)

                        await websocket.send(json.dumps({
                            "type": "response",
                            "text": response,
                        }))

                    elif msg_type == "text":
                        # Direct text input (skip STT)
                        text = data.get("text", "")
                        project = data.get("project", "default")

                        response = await send_to_claude(text, project)

                        await websocket.send(json.dumps({
                            "type": "response",
                            "text": response,
                        }))

                    elif msg_type == "ping":
                        await websocket.send(json.dumps({"type": "pong"}))

                    elif msg_type == "permission_response":
                        # User responded to permission request
                        request_id = data.get("request_id")
                        allowed = data.get("allowed", False)

                        if request_id in pending_permissions:
                            pending_permissions[request_id].set_result(allowed)
                            print(f"Permission {request_id}: {'allowed' if allowed else 'denied'}")

                    else:
                        await websocket.send(json.dumps({
                            "type": "error",
                            "message": f"Unknown message type: {msg_type}",
                        }))

                except json.JSONDecodeError:
                    await websocket.send(json.dumps({
                        "type": "error",
                        "message": "Invalid JSON",
                    }))

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        print(f"Client disconnected: {client_id}")


async def request_permission(tool_name: str, tool_input: dict) -> bool:
    """Request permission from connected phone client. Returns True if allowed."""
    if not connected_clients:
        print("No clients connected, denying permission")
        return False

    request_id = str(uuid.uuid4())
    future: asyncio.Future = asyncio.get_event_loop().create_future()
    pending_permissions[request_id] = future

    # Send permission request to all connected clients
    message = json.dumps({
        "type": "permission_request",
        "request_id": request_id,
        "tool_name": tool_name,
        "tool_input": tool_input,
    })

    for client in connected_clients:
        try:
            await client.send(message)
        except Exception:
            pass

    try:
        # Wait for response with timeout
        allowed = await asyncio.wait_for(future, timeout=120.0)
        return allowed
    except asyncio.TimeoutError:
        print(f"Permission request {request_id} timed out")
        return False
    finally:
        pending_permissions.pop(request_id, None)


def handle_http(connection, request):
    """Handle HTTP requests for serving the web UI."""
    from websockets.http11 import Response

    # Only handle non-WebSocket requests
    if request.headers.get("Upgrade", "").lower() == "websocket":
        return None  # Let websockets handle it

    path = request.path

    # Handle permission request endpoint (POST /permission)
    # Note: websockets process_request doesn't give us the body easily,
    # so the hook script will use a different approach (file-based)
    if path == "/permission" and hasattr(request, 'body'):
        # This won't work well with websockets library, see hook script
        pass

    # Serve static files
    if path == "/" or path == "":
        path = "/index.html"

    file_path = WEB_DIR / path.lstrip("/")

    if not file_path.exists() or not file_path.is_file():
        return Response(HTTPStatus.NOT_FOUND, "Not Found", websockets.Headers())

    # Determine content type
    content_types = {
        ".html": "text/html; charset=utf-8",
        ".js": "application/javascript",
        ".css": "text/css",
        ".json": "application/json",
        ".png": "image/png",
        ".ico": "image/x-icon",
    }
    content_type = content_types.get(file_path.suffix, "application/octet-stream")

    content = file_path.read_bytes()
    headers = websockets.Headers([("Content-Type", content_type), ("Content-Length", str(len(content)))])

    return Response(HTTPStatus.OK, "OK", headers, content)


async def handle_hook_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    """Handle HTTP requests from permission hook script."""
    try:
        # Read HTTP request
        request_line = await reader.readline()
        if not request_line:
            return

        # Parse request line
        parts = request_line.decode().strip().split()
        if len(parts) < 2:
            return
        method, path = parts[0], parts[1]

        # Read headers
        headers = {}
        while True:
            line = await reader.readline()
            if line == b"\r\n" or line == b"\n" or not line:
                break
            if b":" in line:
                key, value = line.decode().split(":", 1)
                headers[key.strip().lower()] = value.strip()

        # Read body if present
        body = b""
        if "content-length" in headers:
            length = int(headers["content-length"])
            body = await reader.read(length)

        # Handle POST /permission
        if method == "POST" and path == "/permission":
            try:
                data = json.loads(body.decode())
                tool_name = data.get("tool_name", "unknown")
                tool_input = data.get("tool_input", {})

                print(f"Permission request: {tool_name} - {tool_input}")

                # Request permission from phone
                allowed = await request_permission(tool_name, tool_input)

                # Return hook response format
                response_body = json.dumps({
                    "hookSpecificOutput": {
                        "hookEventName": "PermissionRequest",
                        "decision": {
                            "behavior": "allow" if allowed else "deny"
                        }
                    }
                })

                response = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(response_body)}\r\n"
                    "\r\n"
                    f"{response_body}"
                )
            except Exception as e:
                response = f"HTTP/1.1 500 Error\r\nContent-Length: {len(str(e))}\r\n\r\n{e}"
        else:
            response = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n"

        writer.write(response.encode())
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


async def main():
    """Start the WebSocket server."""
    print(f"Starting Røst server:")
    print(f"  Web UI: http://{HOST}:{WS_PORT}")
    print(f"  WebSocket: ws://{HOST}:{WS_PORT}")
    print(f"  Hook API: http://{HOST}:{HOOK_PORT}/permission")
    print(f"Project: {PROJECT['name']} -> {PROJECT['path']}")

    # Pre-load the whisper model
    get_whisper_model()

    # Start hook HTTP server
    hook_server = await asyncio.start_server(handle_hook_request, HOST, HOOK_PORT)
    print(f"Hook server listening on port {HOOK_PORT}")

    async with websockets.serve(
        handle_client,
        HOST,
        WS_PORT,
        max_size=50 * 1024 * 1024,
        process_request=handle_http,
    ):
        print("Server ready. Waiting for connections...")
        await asyncio.Future()  # Run forever


if __name__ == "__main__":
    asyncio.run(main())
