#!/usr/bin/env bash
# Download the pre-converted OpenVINO INT4 IR of Qwen3.5-4B (~3.4 GB).
set -euo pipefail
cd "$(dirname "$0")"
MODEL_REPO="${MODEL_REPO:-OpenVINO/Qwen3.5-4B-int4-ov}"
DEST="${1:-models/Qwen3.5-4B-int4-ov}"
mkdir -p "$(dirname "$DEST")"
uv run python - "$MODEL_REPO" "$DEST" <<'PY'
import sys, huggingface_hub as hf
repo, dest = sys.argv[1], sys.argv[2]
path = hf.snapshot_download(
    repo, local_dir=dest,
    allow_patterns=["*.xml", "*.bin", "*.json", "*.jinja", "README.md"],
)
print("downloaded to", path)
PY
