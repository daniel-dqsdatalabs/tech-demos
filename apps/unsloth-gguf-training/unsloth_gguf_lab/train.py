"""Unsloth GGUF LoRA training (GPU path)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

from unsloth_gguf_lab.config import (
    LabSettings,
    ensure_output_dir,
    parse_offload_for_api,
)
from unsloth_gguf_lab.dataset import encode_chat_dataset, load_chat_dataset, load_train_dataset
from unsloth_gguf_lab.dry_run import run_dry_train
from unsloth_gguf_lab.hardware import HardwareReport, detect_hardware
from unsloth_gguf_lab.manifest import write_manifest
from unsloth_gguf_lab.presets import (
    DatasetFormat,
    ModelPreset,
    apply_preset_defaults,
    resolve_preset,
)

FP16_INIT_SCALE = "8192"


def _offload_kwargs(settings: LabSettings) -> dict[str, Any]:
    """Mirror studio/backend/core/training/trainer.py _offload_load_kwargs."""
    offload = parse_offload_for_api(settings.offload_layers)
    if not offload:
        return {}
    return {
        "offload_layers": offload,
        "device_map_planner_kwargs": {
            "prefetch_depth": settings.prefetch_depth,
        },
    }


def _bf16_supported() -> bool:
    import torch  # ty: ignore[import-not-found]  # optional [gpu] extra

    return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())


def _apply_fp16_mitigations() -> None:
    """Qwen4 guide: raise the fp16 init scale before importing unsloth on fp16-only GPUs."""
    os.environ.setdefault("UNSLOTH_FP16_INIT_SCALE", FP16_INIT_SCALE)


def load_gguf_model(settings: LabSettings) -> tuple[Any, Any]:
    """FastLanguageModel.from_pretrained per GGUF guide."""
    from unsloth import FastLanguageModel  # ty: ignore[import-not-found]  # optional [gpu] extra

    load_kwargs = {
        "model_name": settings.model_name,
        "gguf_file": settings.gguf_file,
        "gguf_packed": True,
        "max_seq_length": settings.max_seq_length,
        "load_in_4bit": False,
        **_offload_kwargs(settings),
    }
    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)
    return model, tokenizer


def apply_lora(model: Any, settings: LabSettings, preset: ModelPreset | None = None) -> Any:
    from unsloth import FastLanguageModel  # ty: ignore[import-not-found]  # optional [gpu] extra

    preset = preset or resolve_preset(settings)
    return FastLanguageModel.get_peft_model(
        model,
        r=settings.lora_r,
        target_modules=list(preset.target_modules),
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=settings.seed,
    )


def _build_dataset(settings: LabSettings, preset: ModelPreset, tokenizer: Any) -> Any:
    if preset.dataset_format is DatasetFormat.CHAT_MESSAGES:
        conversations = load_chat_dataset(settings.dataset_path)
        return encode_chat_dataset(conversations, tokenizer, settings.max_seq_length)
    return load_train_dataset(settings.dataset_path)


def _sft_config_kwargs(settings: LabSettings, preset: ModelPreset, out_dir: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "max_steps": settings.train_steps,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "learning_rate": settings.learning_rate,
        "warmup_steps": settings.warmup_steps,
        "logging_steps": 1,
        "save_steps": settings.train_steps,
        "save_total_limit": 1,
        "seed": settings.seed,
        "report_to": [],
    }
    if preset.dataset_format is DatasetFormat.CHAT_MESSAGES:
        bf16 = _bf16_supported()
        kwargs.update(
            {
                "max_length": settings.max_seq_length,
                "packing": preset.packing,
                "optim": preset.optim,
                "weight_decay": preset.weight_decay,
                "bf16": bf16,
                "fp16": not bf16,
            }
        )
    else:
        kwargs["bf16"] = True
    return kwargs


def run_training(
    settings: LabSettings,
    progress_cb: Callable[[float, str], None] | None = None,
    hw: HardwareReport | None = None,
) -> dict[str, Any]:
    settings = apply_preset_defaults(settings)
    preset = resolve_preset(settings)
    hw = hw or detect_hardware(force_dry_run=settings.dry_run)
    if hw.mode == "dry_run":
        return run_dry_train(settings, hw)

    if preset.dataset_format is DatasetFormat.CHAT_MESSAGES and not _bf16_supported():
        _apply_fp16_mitigations()

    from trl import SFTConfig, SFTTrainer  # ty: ignore[import-not-found]  # optional [gpu] extra

    out_dir = ensure_output_dir(settings.output_dir)
    loss_history: list[dict[str, float | int]] = []

    if progress_cb:
        progress_cb(0.05, f"Loading GGUF with Unsloth (gguf_packed=True, preset={preset.key})...")

    model, tokenizer = load_gguf_model(settings)
    model = apply_lora(model, settings, preset)
    dataset = _build_dataset(settings, preset, tokenizer)

    if progress_cb:
        progress_cb(0.15, "Starting SFTTrainer...")

    training_args = SFTConfig(**_sft_config_kwargs(settings, preset, out_dir))

    def _on_log(logs: dict[str, float], *_args: object, **_kwargs: object) -> None:
        if "loss" in logs:
            step = int(logs.get("step", len(loss_history)))
            loss_history.append({"step": step, "loss": float(logs["loss"])})
            if progress_cb:
                frac = min(0.95, 0.15 + 0.8 * (len(loss_history) / max(settings.train_steps, 1)))
                progress_cb(frac, f"step {step} loss={logs['loss']:.4f}")

    from transformers import (  # ty: ignore[import-not-found]  # optional [gpu] extra
        TrainerCallback,
    )

    class _LossLogger(TrainerCallback):
        def on_log(
            self,
            _args: object,
            _state: object,
            control: object,
            logs: dict[str, float] | None = None,
            **_kwargs: object,
        ) -> object:
            if logs and "loss" in logs:
                _on_log(logs)
            return control

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": dataset,
        "args": training_args,
        "callbacks": [_LossLogger()],
    }
    if preset.dataset_format is DatasetFormat.CHAT_MESSAGES:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
        trainer_kwargs["dataset_text_field"] = "text"

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()

    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if progress_cb:
        progress_cb(1.0, "Training complete.")

    payload = {
        "mode": "gpu",
        "phase": "train",
        "preset": preset.key,
        "hardware": hw.__dict__,
        "output_dir": str(out_dir),
        "adapter_dir": str(adapter_dir),
        "loss_history": loss_history,
        "load_kwargs": {
            "model_name": settings.model_name,
            "gguf_file": settings.gguf_file,
            "gguf_packed": True,
            "offload_layers": settings.offload_layers,
        },
        "target_modules": list(preset.target_modules),
    }
    write_manifest(out_dir / "train_manifest.json", payload)
    (out_dir / "loss_history.json").write_text(json.dumps(loss_history, indent=2), encoding="utf-8")
    return payload
