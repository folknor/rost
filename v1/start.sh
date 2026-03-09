#!/bin/bash
cd "$(dirname "$0")"
PYTHONUNBUFFERED=1 uv run python main.py >> server.log 2>&1 &
echo $! > server.pid
echo "Started (pid $(cat server.pid)), logging to server.log"
