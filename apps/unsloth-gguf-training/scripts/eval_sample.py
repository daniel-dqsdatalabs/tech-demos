#!/usr/bin/env python3
"""Run bundled eval; prints only measured metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unsloth_gguf_lab.config import settings_from_env
from unsloth_gguf_lab.eval_runner import run_eval


def main() -> int:
    settings = settings_from_env()
    report = run_eval(settings)
    print(json.dumps(report, indent=2))
    if report.get("mode") == "dry_run":
        print(
            "\n(dry-run: no inference metrics — set UNSLOTH_GGUF_BASE_GGUF_PATH on GPU box)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
