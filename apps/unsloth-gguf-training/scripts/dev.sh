#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate
fi
export UNSLOTH_GGUF_UI_PORT="${UNSLOTH_GGUF_UI_PORT:-7862}"
exec python app.py