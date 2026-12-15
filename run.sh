#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -x "$SCRIPT_DIR/.venv/Scripts/python.exe" ]; then
    exec "$SCRIPT_DIR/.venv/Scripts/python.exe" "$SCRIPT_DIR/cli.py"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    exec "$SCRIPT_DIR/.venv/bin/python" "$SCRIPT_DIR/cli.py"
elif command -v python3 >/dev/null 2>&1 && python3 --version >/dev/null 2>&1; then
    exec python3 "$SCRIPT_DIR/cli.py"
elif command -v py >/dev/null 2>&1; then
    exec py "$SCRIPT_DIR/cli.py"
else
    exec python "$SCRIPT_DIR/cli.py"
fi
