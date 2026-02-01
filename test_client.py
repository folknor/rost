#!/usr/bin/env python3
"""Test client for Røst server."""

import asyncio
import json
import sys
from pathlib import Path

import websockets


async def test_audio(uri: str, audio_path: str):
    """Send an audio file and get transcription."""
    async with websockets.connect(uri) as ws:
        # Read audio file
        audio_bytes = Path(audio_path).read_bytes()
        print(f"Sending {len(audio_bytes)} bytes of audio...")

        # Send audio
        await ws.send(audio_bytes)

        # Wait for transcription
        response = await ws.recv()
        data = json.loads(response)
        print(f"Response: {data}")

        if data.get("type") == "transcription":
            text = data["text"]
            print(f"\nTranscription: {text}")

            # Ask user if they want to send to Claude
            confirm = input("\nSend to Claude? [y/N] ").strip().lower()
            if confirm == "y":
                await ws.send(json.dumps({
                    "type": "approve",
                    "text": text,
                }))

                # Wait for status and response
                while True:
                    response = await ws.recv()
                    data = json.loads(response)
                    print(f"Response: {data}")

                    if data.get("type") == "response":
                        print(f"\nClaude says:\n{data['text']}")
                        break
                    elif data.get("type") == "error":
                        print(f"\nError: {data['message']}")
                        break


async def test_text(uri: str, text: str):
    """Send text directly (skip STT)."""
    async with websockets.connect(uri) as ws:
        print(f"Sending text: {text}")

        await ws.send(json.dumps({
            "type": "text",
            "text": text,
        }))

        response = await ws.recv()
        data = json.loads(response)
        print(f"\nClaude says:\n{data.get('text', data)}")


async def test_ping(uri: str):
    """Test connection with ping."""
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({"type": "ping"}))
        response = await ws.recv()
        print(f"Response: {response}")


def main():
    uri = "ws://localhost:8765"

    if len(sys.argv) < 2:
        print("Usage:")
        print("  uv run python test_client.py ping")
        print("  uv run python test_client.py audio <file.mp3>")
        print("  uv run python test_client.py text 'hello world'")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "ping":
        asyncio.run(test_ping(uri))
    elif cmd == "audio" and len(sys.argv) >= 3:
        asyncio.run(test_audio(uri, sys.argv[2]))
    elif cmd == "text" and len(sys.argv) >= 3:
        asyncio.run(test_text(uri, " ".join(sys.argv[2:])))
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
