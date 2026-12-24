"""Model presets: Qwen3.5-4B GGUF (original demo) and Qwen4-35B-A3B GGUF.

Qwen4 values come from the official fine-tuning guide
(https://unsloth.ai/docs/models/qwen4/train): train a LoRA adapter directly on a
split Qwen4 GGUF with attention + Gated DeltaNet modules only, routed experts and
engram frozen.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from unsloth_gguf_lab.config import (
    DEFAULT_DATASET,
    DEFAULT_GGUF_FILE,
    DEFAULT_MESSAGES_DATASET,
    DEFAULT_MODEL_REPO,
    DEFAULT_QWEN4_QUANT,
    PRESET_QWEN4,
    PRESET_QWEN35,
    QWEN4_MODEL_REPO,
    QWEN4_QUANT_CHOICES,
    LabSettings,
    qwen_target_modules,
)

QWEN4_GUIDE_URL = "https://unsloth.ai/docs/models/qwen4/train"
QWEN35_GUIDE_URL = "https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training"

# Guide quickstart: attention + Gated DeltaNet LoRA; experts and engram stay frozen.
QWEN4_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
)


class DatasetFormat(StrEnum):
    """How training rows reach SFTTrainer."""

    INSTRUCTION_TEXT = "instruction_text"
    CHAT_MESSAGES = "chat_messages"


class ModelPreset(BaseModel):
    """Everything the trainer needs that differs per base model."""

    key: str
    label: str
    model_name: str
    gguf_file: str
    dataset_format: DatasetFormat
    target_modules: tuple[str, ...]
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    train_steps: int
    optim: str
    weight_decay: float
    packing: bool
    default_dataset_name: str
    guide_url: str


def qwen4_gguf_first_shard(quant: str) -> str:
    """First shard of the split Qwen4 GGUF; Unsloth downloads the rest."""
    if quant not in QWEN4_QUANT_CHOICES:
        raise ValueError(f"quant must be one of {QWEN4_QUANT_CHOICES}, got {quant!r}")
    return f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"


def _qwen35_preset() -> ModelPreset:
    return ModelPreset(
        key=PRESET_QWEN35,
        label="Qwen3.5-4B GGUF (Q4_K_M)",
        model_name=DEFAULT_MODEL_REPO,
        gguf_file=DEFAULT_GGUF_FILE,
        dataset_format=DatasetFormat.INSTRUCTION_TEXT,
        target_modules=tuple(qwen_target_modules()),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        train_steps=40,
        optim="adamw_torch",
        weight_decay=0.0,
        packing=False,
        default_dataset_name=DEFAULT_DATASET.name,
        guide_url=QWEN35_GUIDE_URL,
    )


def _qwen4_preset(quant: str) -> ModelPreset:
    return ModelPreset(
        key=PRESET_QWEN4,
        label=f"Qwen4-35B-A3B GGUF ({quant})",
        model_name=QWEN4_MODEL_REPO,
        gguf_file=qwen4_gguf_first_shard(quant),
        dataset_format=DatasetFormat.CHAT_MESSAGES,
        target_modules=QWEN4_TARGET_MODULES,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        train_steps=30,
        optim="adamw_8bit",
        weight_decay=0.001,
        packing=False,
        default_dataset_name=DEFAULT_MESSAGES_DATASET.name,
        guide_url=QWEN4_GUIDE_URL,
    )


def get_preset(key: str, quant: str | None = None) -> ModelPreset:
    """Build the preset for `key`; `quant` only applies to Qwen4."""
    if key == PRESET_QWEN35:
        return _qwen35_preset()
    if key == PRESET_QWEN4:
        return _qwen4_preset(quant or DEFAULT_QWEN4_QUANT)
    raise ValueError(f"Unknown preset {key!r}; choices: {PRESET_QWEN35}, {PRESET_QWEN4}")


def resolve_preset(settings: LabSettings) -> ModelPreset:
    return get_preset(settings.preset, settings.qwen4_quant)


def apply_preset_defaults(settings: LabSettings) -> LabSettings:
    """Fill fields still at Qwen3.5 base defaults with the selected preset's values.

    Explicit CLI/env/UI overrides win because they no longer equal the base default.
    """
    preset = resolve_preset(settings)
    base = LabSettings(preset=settings.preset, qwen4_quant=settings.qwen4_quant)
    overridable = {
        "model_name": preset.model_name,
        "gguf_file": preset.gguf_file,
        "per_device_train_batch_size": preset.per_device_train_batch_size,
        "gradient_accumulation_steps": preset.gradient_accumulation_steps,
        "train_steps": preset.train_steps,
    }
    updates: dict[str, Any] = {
        field: preset_value
        for field, preset_value in overridable.items()
        if getattr(settings, field) == getattr(base, field)
    }
    if (
        settings.dataset_path == DEFAULT_DATASET
        and preset.dataset_format is DatasetFormat.CHAT_MESSAGES
    ):
        updates["dataset_path"] = DEFAULT_MESSAGES_DATASET
    if not updates:
        return settings
    return settings.model_copy(update=updates)
