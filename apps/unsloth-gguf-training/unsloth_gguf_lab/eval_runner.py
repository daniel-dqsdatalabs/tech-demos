"""Before/after eval on bundled questions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from unsloth_gguf_lab.config import LabSettings
from unsloth_gguf_lab.dataset import load_eval_items
from unsloth_gguf_lab.dry_run import run_dry_eval
from unsloth_gguf_lab.hardware import detect_hardware
from unsloth_gguf_lab.inference import ChatResult, chat_llama_cpp
from unsloth_gguf_lab.manifest import write_manifest
from unsloth_gguf_lab.metrics import summarize
from unsloth_gguf_lab.presets import apply_preset_defaults


def resolve_base_gguf(settings: LabSettings, override: Path | None = None) -> Path:
    if override:
        return override
    env_path = os.environ.get("UNSLOTH_GGUF_BASE_GGUF_PATH", "").strip()
    if env_path:
        return Path(env_path)
    local = Path(settings.gguf_file)
    if local.is_file():
        return local
    under_run = settings.output_dir / settings.gguf_file
    if under_run.is_file():
        return under_run
    return local


def resolve_lora_gguf(settings: LabSettings, override: Path | None = None) -> Path | None:
    if override:
        return override if override.is_file() else None
    gguf_dir = settings.output_dir / "lora_gguf"
    if gguf_dir.is_dir():
        loras = sorted(gguf_dir.glob("*.gguf"))
        if loras:
            return loras[0]
    return None


def run_eval(
    settings: LabSettings,
    base_gguf: Path | None = None,
    lora_gguf: Path | None = None,
) -> dict[str, Any]:
    settings = apply_preset_defaults(settings)
    hw = detect_hardware(force_dry_run=settings.dry_run)
    if hw.mode == "dry_run":
        return run_dry_eval(settings)

    items = load_eval_items(settings.eval_path)
    base = resolve_base_gguf(settings, base_gguf)
    lora = resolve_lora_gguf(settings, lora_gguf)

    before_preds: list[str] = []
    after_preds: list[str] = []
    references = [it["reference"] for it in items]
    rows: list[dict[str, str]] = []

    for item in items:
        b: ChatResult = chat_llama_cpp(base, item["prompt"], lora_gguf=None)
        if lora:
            a: ChatResult = chat_llama_cpp(base, item["prompt"], lora_gguf=lora)
        else:
            a = ChatResult(text="", mode="no_lora", note="No LoRA GGUF found under lora_gguf/")
        before_preds.append(b.text)
        after_preds.append(a.text)
        rows.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "reference": item["reference"],
                "before": b.text,
                "after": a.text,
                "before_note": b.note,
                "after_note": a.note,
            }
        )

    before_summary = summarize(
        before_preds,
        references,
        mode="inference",
        note="base GGUF only",
    )
    after_summary = summarize(
        after_preds,
        references,
        mode="inference",
        note="base + LoRA GGUF" if lora else "no lora",
    )

    payload: dict[str, Any] = {
        "mode": "gpu",
        "phase": "eval",
        "base_gguf": str(base),
        "lora_gguf": str(lora) if lora else None,
        "before": before_summary.__dict__,
        "after": after_summary.__dict__,
        "rows": rows,
    }
    write_manifest(settings.output_dir / "eval_manifest.json", payload)
    return payload


def load_eval_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
