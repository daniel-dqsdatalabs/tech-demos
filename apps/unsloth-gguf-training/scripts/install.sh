#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
# shellcheck source=/dev/null
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
echo "For GPU training: pip install -e '.[gpu,inference]' and run Unsloth install per README."