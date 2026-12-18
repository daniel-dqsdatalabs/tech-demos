"""Export LoRA to llama.cpp GGUF via save_pretrained_gguf."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unsloth_gguf_lab.config import LabSettings, ensure_output_dir
from unsloth_gguf_lab.dry_run import run_dry_export
from unsloth_gguf_lab.hardware import detect_hardware
from unsloth_gguf_lab.manifest import write_manifest
from unsloth_gguf_lab.presets import apply_preset_defaults
from unsloth_gguf_lab.train import apply_lora, load_gguf_model


def run_export(settings: LabSettings, adapter_dir: Path | None = None) -> dict[str, Any]:
    settings = apply_preset_defaults(settings)
    hw = detect_hardware(force_dry_run=settings.dry_run)
    if hw.mode == "dry_run":
        return run_dry_export(settings)

    out_dir = ensure_output_dir(settings.output_dir / "lora_gguf")
    adapter_dir = adapter_dir or (settings.output_dir / "lora_adapter")
    if adapter_dir.exists():
        from unsloth import (  # ty: ignore[import-not-found]  # optional [gpu] extra
            FastLanguageModel,
        )

        model, tokenizer = FastLanguageModel.from_pretrained(str(adapter_dir))
    else:
        model, tokenizer = load_gguf_model(settings)
        model = apply_lora(model, settings)

    written = model.save_pretrained_gguf(
        str(out_dir),
        tokenizer,
        save_method="lora",
        quantization_method=settings.export_quantization,
    )

    gguf_files = sorted(out_dir.glob("*.gguf"))
    payload = {
        "mode": "gpu",
        "phase": "export",
        "preset": settings.preset,
        "written": written,
        "gguf_files": [str(p) for p in gguf_files],
        "quantization_method": settings.export_quantization,
    }
    write_manifest(settings.output_dir / "export_manifest.json", payload)
    return payload
