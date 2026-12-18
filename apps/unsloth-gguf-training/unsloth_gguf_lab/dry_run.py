"""CPU-safe pipeline steps without claiming trained-model quality."""

from __future__ import annotations

from typing import Any

from unsloth_gguf_lab.config import LabSettings, parse_offload_for_api
from unsloth_gguf_lab.dataset import load_chat_dataset, load_eval_items, load_train_dataset
from unsloth_gguf_lab.hardware import HardwareReport, detect_hardware
from unsloth_gguf_lab.manifest import write_manifest
from unsloth_gguf_lab.presets import (
    DatasetFormat,
    ModelPreset,
    apply_preset_defaults,
    resolve_preset,
)


def planned_load_kwargs(settings: LabSettings) -> dict[str, Any]:
    """Kwargs we pass on GPU per Unsloth GGUF guide + Studio trainer."""
    offload = parse_offload_for_api(settings.offload_layers)
    kwargs: dict[str, Any] = {
        "model_name": settings.model_name,
        "gguf_file": settings.gguf_file,
        "gguf_packed": True,
        "max_seq_length": settings.max_seq_length,
        "offload_layers": offload,
    }
    if offload:
        kwargs["device_map_planner_kwargs"] = {"prefetch_depth": settings.prefetch_depth}
    return kwargs


def _count_dataset_rows(settings: LabSettings, preset: ModelPreset) -> int:
    if preset.dataset_format is DatasetFormat.CHAT_MESSAGES:
        return len(load_chat_dataset(settings.dataset_path))
    return len(load_train_dataset(settings.dataset_path))


def run_dry_train(settings: LabSettings, hw: HardwareReport | None = None) -> dict[str, Any]:
    settings = apply_preset_defaults(settings)
    preset = resolve_preset(settings)
    hw = hw or detect_hardware(force_dry_run=True)
    dataset_rows = _count_dataset_rows(settings, preset)
    out_dir = settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "dry_run",
        "phase": "train",
        "preset": preset.key,
        "hardware": hw.__dict__,
        "dataset_rows": dataset_rows,
        "dataset_path": str(settings.dataset_path),
        "dataset_format": preset.dataset_format.value,
        "planned_from_pretrained": planned_load_kwargs(settings),
        "planned_get_peft_model": {
            "r": settings.lora_r,
            "target_modules": list(preset.target_modules),
            "lora_alpha": settings.lora_alpha,
            "lora_dropout": settings.lora_dropout,
            "bias": "none",
            "use_gradient_checkpointing": "unsloth",
            "random_state": settings.seed,
        },
        "planned_sft": {
            "max_steps": settings.train_steps,
            "per_device_train_batch_size": settings.per_device_train_batch_size,
            "gradient_accumulation_steps": settings.gradient_accumulation_steps,
            "optim": preset.optim,
            "weight_decay": preset.weight_decay,
            "dataset_text_field": (
                "text" if preset.dataset_format is DatasetFormat.INSTRUCTION_TEXT else None
            ),
        },
        "message": (
            "Training skipped: no GPU / dry-run. On a CUDA box, install unsloth "
            "and run without UNSLOTH_GGUF_DRY_RUN."
        ),
        "loss_history": [],
    }
    manifest_path = out_dir / "train_manifest.json"
    write_manifest(manifest_path, payload)
    return payload


def run_dry_export(settings: LabSettings) -> dict[str, Any]:
    payload = {
        "mode": "dry_run",
        "phase": "export",
        "preset": settings.preset,
        "planned_save_pretrained_gguf": {
            "save_method": "lora",
            "quantization_method": settings.export_quantization,
        },
        "message": "Export skipped in dry-run.",
    }
    path = settings.output_dir / "export_manifest.json"
    write_manifest(path, payload)
    return payload


def run_dry_eval(settings: LabSettings) -> dict[str, Any]:
    items = load_eval_items(settings.eval_path)
    payload = {
        "mode": "dry_run",
        "phase": "eval",
        "eval_items": len(items),
        "exact_match_rate": None,
        "mean_token_f1": None,
        "message": (
            "No llama.cpp inference in dry-run; metrics require GPU train + export "
            "or a local base GGUF path."
        ),
    }
    path = settings.output_dir / "eval_manifest.json"
    write_manifest(path, payload)
    return payload
