#!/usr/bin/env bash
# Start the OpenAI-compatible API server (uv-managed environment).
set -euo pipefail
cd "$(dirname "$0")"
export OV_DEVICE="${OV_DEVICE:-GPU}"   # GPU (Intel Arc iGPU, fastest here) or CPU
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-8000}"
exec uv run python server.py "$@"
