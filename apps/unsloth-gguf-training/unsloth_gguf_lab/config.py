"""Training and inference configuration."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = APP_ROOT / "data" / "sample_finetune.jsonl"
DEFAULT_MESSAGES_DATASET = APP_ROOT / "data" / "sample_messages.jsonl"
DEFAULT_EVAL = APP_ROOT / "data" / "eval_questions.jsonl"
DEFAULT_RUNS = APP_ROOT / ".runs"

# Guide + HF: smallest notebook GGUF (Qwen3.5 4B Q4_K_M).
DEFAULT_MODEL_REPO = "unsloth/Qwen3.5-4B-GGUF"
DEFAULT_GGUF_FILE = "Qwen3.5-4B-Q4_K_M.gguf"

# Qwen4 fine-tuning guide (https://unsloth.ai/docs/models/qwen4/train):
# split GGUFs under unsloth/Qwen4-35B-A3B-GGUF, trainable from UD-IQ1_S to UD-Q4_K_XL.
QWEN4_MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_QUANT_CHOICES = ("UD-IQ1_S", "UD-IQ2_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL")
DEFAULT_QWEN4_QUANT = "UD-Q4_K_XL"

PRESET_QWEN35 = "qwen3.5-4b-gguf"
PRESET_QWEN4 = "qwen4-35b-gguf"
PRESET_CHOICES = (PRESET_QWEN35, PRESET_QWEN4)

LORA_QUANT_CHOICES = ("q8_0", "f16", "bf16", "f32")


class LabSettings(BaseSettings):
    """Env-backed defaults (UNSLOTH_GGUF_*)."""

    model_config = SettingsConfigDict(
        env_prefix="UNSLOTH_GGUF_",
        env_file=".env",
        extra="ignore",
    )

    preset: str = Field(default=PRESET_QWEN35)
    qwen4_quant: str = Field(default=DEFAULT_QWEN4_QUANT)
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

    @field_validator("preset")
    @classmethod
    def _validate_preset(cls, value: str) -> str:
        v = value.lower()
        if v not in PRESET_CHOICES:
            raise ValueError(f"preset must be one of {PRESET_CHOICES}")
        return v

    @field_validator("qwen4_quant")
    @classmethod
    def _validate_qwen4_quant(cls, value: str) -> str:
        canonical = {c.lower(): c for c in QWEN4_QUANT_CHOICES}
        v = canonical.get(value.lower())
        if v is None:
            raise ValueError(f"qwen4_quant must be one of {QWEN4_QUANT_CHOICES}")
        return v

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


def parse_offload_for_api(offload: str) -> int | str:
    """Value passed to FastLanguageModel.from_pretrained(offload_layers=)."""
    if offload == "auto":
        return "auto"
    return int(offload)


def qwen_target_modules() -> list[str]:
    """Qwen3.5 dense list from the GGUF guide quickstart (attention + MLP + gated-delta-net).

    Qwen4 uses the narrower attention + GDN list in `presets.QWEN4_TARGET_MODULES`.
    """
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
