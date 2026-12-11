"""Training and inference configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = APP_ROOT / "data" / "sample_finetune.jsonl"
DEFAULT_EVAL = APP_ROOT / "data" / "eval_questions.jsonl"
DEFAULT_RUNS = APP_ROOT / ".runs"

# Guide + HF: smallest notebook GGUF (Qwen3.5 4B Q4_K_M).
DEFAULT_MODEL_REPO = "unsloth/Qwen3.5-4B-GGUF"
DEFAULT_GGUF_FILE = "Qwen3.5-4B-Q4_K_M.gguf"

LORA_QUANT_CHOICES = ("q8_0", "f16", "bf16", "f32")


class LabSettings(BaseSettings):
    """Env-backed defaults (UNSLOTH_GGUF_*)."""

    model_config = SettingsConfigDict(
        env_prefix="UNSLOTH_GGUF_",
        env_file=".env",
        extra="ignore",
    )

    model_name: str = Field(default=DEFAULT_MODEL_REPO)
    gguf_file: str = Field(default=DEFAULT_GGUF_FILE)
    max_seq_length: int = Field(default=1024)
    offload_layers: str = Field(default="auto")
    prefetch_depth: int = Field(default=2)
    lora_r: int = Field(default=16)
    lora_alpha: int = Field(default=16)
    lora_dropout: float = Field(default=0.0)
    train_steps: int = Field(default=40)
    per_device_train_batch_size: int = Field(default=2)
    gradient_accumulation_steps: int = Field(default=1)
    learning_rate: float = Field(default=2e-4)
    warmup_steps: int = Field(default=5)
    seed: int = Field(default=3407)
    dataset_path: Path = Field(default=DEFAULT_DATASET)
    eval_path: Path = Field(default=DEFAULT_EVAL)
    output_dir: Path = Field(default=DEFAULT_RUNS / "latest")
    export_quantization: str = Field(default="q8_0")
    dry_run: bool = Field(default=False)
    ui_port: int = Field(default=7862)

    @field_validator("export_quantization")
    @classmethod
    def _validate_quant(cls, value: str) -> str:
        v = value.lower()
        if v not in LORA_QUANT_CHOICES:
            raise ValueError(f"export_quantization must be one of {LORA_QUANT_CHOICES}")
        return v

    @field_validator("offload_layers")
    @classmethod
    def _normalize_offload(cls, value: str | int) -> str:
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            return str(int(value))
        if str(value).lower() == "auto":
            return "auto"
        raise ValueError('offload_layers must be "auto" or a non-negative integer string')


def parse_offload_for_api(offload: str) -> Union[int, str]:
    """Value passed to FastLanguageModel.from_pretrained(offload_layers=)."""
    if offload == "auto":
        return "auto"
    return int(offload)


def qwen_target_modules() -> list[str]:
    """From Unsloth GGUF guide quickstart (Qwen4 / Qwen3.5 gated-delta-net layers)."""
    return [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    ]


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_from_env() -> LabSettings:
    dry = os.environ.get("UNSLOTH_GGUF_DRY_RUN", "").lower() in {"1", "true", "yes"}
    return LabSettings(dry_run=dry)