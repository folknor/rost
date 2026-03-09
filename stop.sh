#!/bin/bash
cd "$(dirname "$0")"
if [ -f server.pid ]; then
    kill $(cat server.pid) 2>/dev/null && echo "Stopped" || echo "Not running"
    rm -f server.pid
else
    echo "No pid file"
fi
