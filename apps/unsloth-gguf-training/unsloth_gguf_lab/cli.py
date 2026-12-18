"""CLI: train, export, chat, eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from unsloth_gguf_lab.config import (
    PRESET_CHOICES,
    QWEN4_QUANT_CHOICES,
    LabSettings,
    ensure_output_dir,
    settings_from_env,
)
from unsloth_gguf_lab.eval_runner import resolve_base_gguf, resolve_lora_gguf, run_eval
from unsloth_gguf_lab.export_module import run_export
from unsloth_gguf_lab.hardware import detect_hardware
from unsloth_gguf_lab.inference import chat_llama_cpp
from unsloth_gguf_lab.train import run_training


def _settings_from_args(ns: argparse.Namespace) -> LabSettings:
    base = settings_from_env()
    data = base.model_dump()
    for key, value in vars(ns).items():
        if (
            key in data
            and value is not None
            and key not in {"command", "prompt", "base_gguf", "lora_gguf"}
        ):
            data[key] = value
    if getattr(ns, "dry_run", False):
        data["dry_run"] = True
    return LabSettings(**data)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--preset",
        dest="preset",
        choices=list(PRESET_CHOICES),
        help="Base model preset (default: qwen3.5-4b-gguf)",
    )
    p.add_argument(
        "--qwen4-quant",
        dest="qwen4_quant",
        choices=list(QWEN4_QUANT_CHOICES),
        help="Qwen4 GGUF quant (qwen4-35b-gguf preset only)",
    )
    p.add_argument("--model-name", dest="model_name")
    p.add_argument("--gguf-file", dest="gguf_file")
    p.add_argument("--offload-layers", dest="offload_layers")
    p.add_argument("--prefetch-depth", dest="prefetch_depth", type=int)
    p.add_argument("--max-seq-length", dest="max_seq_length", type=int)
    p.add_argument("--train-steps", dest="train_steps", type=int)
    p.add_argument("--output-dir", dest="output_dir", type=Path)
    p.add_argument("--dataset-path", dest="dataset_path", type=Path)
    p.add_argument("--eval-path", dest="eval_path", type=Path)
    p.add_argument("--export-quantization", dest="export_quantization")
    p.add_argument("--dry-run", action="store_true", help="Force CPU pipeline (no fake metrics)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="unsloth-gguf", description="Unsloth GGUF LoRA lab")
    sub = parser.add_subparsers(dest="command", required=True)

    hw = sub.add_parser("hardware", help="Print CUDA / dry-run detection")
    hw.add_argument("--dry-run", action="store_true")

    tr = sub.add_parser("train", help="Fine-tune LoRA on a GGUF (Unsloth)")
    _add_common(tr)

    ex = sub.add_parser("export", help="Export LoRA as llama.cpp GGUF")
    _add_common(ex)

    ev = sub.add_parser("eval", help="Before/after exact-match on bundled eval set")
    _add_common(ev)
    ev.add_argument("--base-gguf", type=Path, default=None)
    ev.add_argument("--lora-gguf", type=Path, default=None)

    ch = sub.add_parser("chat", help="Single prompt via llama.cpp")
    _add_common(ch)
    ch.add_argument("prompt")
    ch.add_argument("--base-gguf", type=Path, default=None)
    ch.add_argument("--lora-gguf", type=Path, default=None)
    ch.add_argument("--max-tokens", type=int, default=128)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)
    command = ns.command

    if command == "hardware":
        hw = detect_hardware(force_dry_run=ns.dry_run)
        print(json.dumps(hw.__dict__, indent=2))
        return 0

    settings = _settings_from_args(ns)
    ensure_output_dir(settings.output_dir)

    if command == "train":
        result = run_training(settings)
        print(json.dumps(result, indent=2))
        return 0

    if command == "export":
        result = run_export(settings)
        print(json.dumps(result, indent=2))
        return 0

    if command == "eval":
        result = run_eval(settings, base_gguf=ns.base_gguf, lora_gguf=ns.lora_gguf)
        print(json.dumps(result, indent=2))
        return 0

    if command == "chat":
        settings.dry_run = False
        base = resolve_base_gguf(settings, ns.base_gguf)
        lora = resolve_lora_gguf(settings, ns.lora_gguf)
        out = chat_llama_cpp(base, ns.prompt, lora_gguf=lora, max_tokens=ns.max_tokens)
        print(json.dumps({"text": out.text, "mode": out.mode, "note": out.note}, indent=2))
        return 0 if out.text or out.mode != "missing_model" else 1

    parser.error(f"unknown command {command}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
