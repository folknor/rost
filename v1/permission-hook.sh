#!/bin/bash
# Permission hook for Røst - forwards permission requests to phone for approval
# Called by Claude Code when it needs permission to run a tool

ROST_HOST="${ROST_HOST:-localhost}"
ROST_PORT="${ROST_PORT:-8766}"

# Read the permission request from stdin
input=$(cat)

# Extract tool info
tool_name=$(echo "$input" | jq -r '.tool_name // "unknown"')
tool_input=$(echo "$input" | jq -c '.tool_input // {}')

# Send to Røst orchestrator and get response
response=$(curl -s -X POST "http://${ROST_HOST}:${ROST_PORT}/permission" \
  -H "Content-Type: application/json" \
  -d "{\"tool_name\": \"$tool_name\", \"tool_input\": $tool_input}" \
  --max-time 130)

# If curl failed or empty response, deny
if [ -z "$response" ]; then
  echo '{"hookSpecificOutput":{"hookEventName":"PermissionRequest","decision":{"behavior":"deny","message":"Røst orchestrator not reachable"}}}'
  exit 0
fi

# Return the response from orchestrator
echo "$response"
