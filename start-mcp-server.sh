#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Path to the Python interpreter in your virtual environment.
# Override by setting PYTHON_EXEC.
PYTHON_EXEC="${PYTHON_EXEC:-"$ROOT_DIR/mcp_tool_env/bin/python"}"

# Path to your main MCP server script.
SCRIPT_PATH="$ROOT_DIR/mcp_speech_to_text_server/main.py"

exec "$PYTHON_EXEC" "$SCRIPT_PATH" "$@"
