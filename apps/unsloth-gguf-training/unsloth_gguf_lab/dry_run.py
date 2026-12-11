"""CPU-safe pipeline steps without claiming trained-model quality."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unsloth_gguf_lab.config import LabSettings, parse_offload_for_api, qwen_target_modules
from unsloth_gguf_lab.dataset import load_eval_items, load_train_dataset
from unsloth_gguf_lab.hardware import HardwareReport, detect_hardware
from unsloth_gguf_lab.manifest import write_manifest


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


def run_dry_train(settings: LabSettings, hw: HardwareReport | None = None) -> dict[str, Any]:
    hw = hw or detect_hardware(force_dry_run=True)
    ds = load_train_dataset(settings.dataset_path)
    out_dir = settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "dry_run",
        "phase": "train",
        "hardware": hw.__dict__,
        "dataset_rows": len(ds),
        "dataset_path": str(settings.dataset_path),
        "planned_from_pretrained": planned_load_kwargs(settings),
        "planned_get_peft_model": {
            "r": settings.lora_r,
            "target_modules": qwen_target_modules(),
            "lora_alpha": settings.lora_alpha,
            "lora_dropout": settings.lora_dropout,
            "bias": "none",
            "use_gradient_checkpointing": "unsloth",
            "random_state": settings.seed,
        },
        "planned_sft": {
            "max_steps": settings.train_steps,
            "per_device_train_batch_size": settings.per_device_train_batch_size,
            "dataset_text_field": "text",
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