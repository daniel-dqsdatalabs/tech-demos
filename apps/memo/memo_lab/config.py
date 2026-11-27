"""Runtime configuration for MeMo lab."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_CHECKPOINT_DIR = PACKAGE_ROOT / ".checkpoints" / "memory"


def demo_mode_enabled() -> bool:
    """Return True when skipping real transformer SFT (default on CPU demos)."""
    value = os.environ.get("MEMO_DEMO_MODE", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


def executive_model_name() -> str:
    """Hugging Face id for frozen Executive synthesis model."""
    return os.environ.get("MEMO_EXECUTIVE_MODEL", "google/flan-t5-small")


def memory_base_model_name() -> str:
    """Hugging Face id for Memory model initialization."""
    return os.environ.get("MEMO_MEMORY_MODEL", "distilgpt2")