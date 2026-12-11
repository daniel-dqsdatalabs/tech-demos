"""Runtime configuration for MeMo lab."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PACKAGE_ROOT / "data"
DEFAULT_CHECKPOINT_DIR = PACKAGE_ROOT / ".checkpoints"
SYNTH_WORK_DIR = DEFAULT_CHECKPOINT_DIR / "synthesis"
MEMORY_CHECKPOINT_DIR = DEFAULT_CHECKPOINT_DIR / "memory_lora"
CACHED_REFLECTION_PATH = DEFAULT_DATA_DIR / "cached" / "sample_reflection_qa.json"

DEFAULT_MEMORY_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TINY_MEMORY_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def demo_mode_enabled() -> bool:
    """Offline UI fallback only (not the default real pipeline)."""
    value = os.environ.get("MEMO_DEMO_MODE", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def tiny_mode_enabled() -> bool:
    value = os.environ.get("MEMO_TINY", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def allow_cpu_train() -> bool:
    value = os.environ.get("MEMO_ALLOW_CPU_TRAIN", "1").strip().lower()
    return value in {"1", "true", "yes", "on"}


def memory_model_name() -> str:
    if tiny_mode_enabled():
        return os.environ.get("MEMO_MEMORY_MODEL", TINY_MEMORY_MODEL)
    return os.environ.get("MEMO_MEMORY_MODEL", DEFAULT_MEMORY_MODEL)


def executive_model_name() -> str:
    return os.environ.get(
        "MEMO_EXECUTIVE_MODEL",
        os.environ.get("MEMO_SYNTH_MODEL", "gpt-4o-mini"),
    )


def local_hf_model_name() -> str | None:
    value = os.environ.get("MEMO_LOCAL_HF_MODEL", "").strip()
    return value or None


@dataclass(frozen=True)
class LlmEndpoints:
    base_url: str
    api_key: str
    model: str


def synth_endpoints() -> LlmEndpoints:
    return LlmEndpoints(
        base_url=os.environ.get("MEMO_SYNTH_BASE_URL", os.environ.get("OPENAI_BASE_URL", "")),
        api_key=os.environ.get("MEMO_SYNTH_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
        model=os.environ.get(
            "MEMO_SYNTH_MODEL", os.environ.get("OPENAI_MODEL_NAME", "gpt-4o-mini")
        ),
    )


def executive_endpoints() -> LlmEndpoints:
    return LlmEndpoints(
        base_url=os.environ.get(
            "MEMO_EXEC_BASE_URL",
            os.environ.get("MEMO_SYNTH_BASE_URL", os.environ.get("OPENAI_BASE_URL", "")),
        ),
        api_key=os.environ.get(
            "MEMO_EXEC_API_KEY",
            os.environ.get("MEMO_SYNTH_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
        ),
        model=executive_model_name(),
    )


def synthesis_configured() -> bool:
    if local_hf_model_name():
        return True
    endpoints = synth_endpoints()
    return bool(endpoints.api_key and endpoints.base_url)


def apply_synth_env() -> None:
    endpoints = synth_endpoints()
    os.environ.setdefault("MEMO_SYNTH_BASE_URL", endpoints.base_url)
    os.environ.setdefault("MEMO_SYNTH_API_KEY", endpoints.api_key)
    os.environ.setdefault("MEMO_SYNTH_MODEL", endpoints.model)
    os.environ.setdefault("OPENAI_BASE_URL", endpoints.base_url)
    os.environ.setdefault("OPENAI_API_KEY", endpoints.api_key)
    os.environ.setdefault("OPENAI_MODEL_NAME", endpoints.model)
