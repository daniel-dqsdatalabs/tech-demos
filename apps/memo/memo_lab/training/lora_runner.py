"""Train Memory model with official sft_lora_pipeline.py (Qwen2.5-1.5B LoRA, paper §4.2)."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from memo_lab.config import (
    MEMORY_CHECKPOINT_DIR,
    allow_cpu_train,
    memory_model_name,
    tiny_mode_enabled,
)
from memo_lab.upstream import APP_ROOT, SFT_DIR, assert_vendor_present


@dataclass(frozen=True)
class TrainResult:
    output_dir: Path
    merged_dir: Path


def _build_train_command(
    data_path: Path,
    output_dir: Path,
    *,
    tiny: bool,
) -> list[str]:
    model = memory_model_name()
    # Paper smallest Memory: Qwen2.5-1.5B LoRA (run_sft_lora.sh)
    epochs = 1 if tiny else 3
    max_steps = 8 if tiny else -1
    batch = 1
    grad_accum = 1 if tiny else 4
    max_seq = 512 if tiny else 2048

    cmd = [
        sys.executable,
        str(SFT_DIR / "sft_lora_pipeline.py"),
        "--data_path",
        str(data_path),
        "--model_name",
        model,
        "--output_dir",
        str(output_dir),
        "--val_split",
        "0.0",
        "--num_train_epochs",
        str(epochs),
        "--per_device_batch_size",
        str(batch),
        "--gradient_accumulation_steps",
        str(grad_accum),
        "--learning_rate",
        "2e-4",
        "--lr_scheduler_type",
        "constant_with_warmup",
        "--warmup_ratio",
        "0.05",
        "--weight_decay",
        "0.01",
        "--max_grad_norm",
        "1.0",
        "--max_seq_length",
        str(max_seq),
        "--lora_r",
        "8",
        "--lora_alpha",
        "16",
        "--lora_dropout",
        "0.05",
        "--logging_steps",
        "5",
        "--save_only_model",
        "--report_to",
        "none",
        "--world_size",
        "1",
    ]
    if max_steps > 0:
        cmd.extend(["--max_steps", str(max_steps)])
    if not torch.cuda.is_available():
        cmd.extend(["--gradient_checkpointing"])  # reduce RAM on CPU
    return cmd


def train_memory_lora(
    reflection_json: Path,
    *,
    output_dir: Path | None = None,
    tiny: bool | None = None,
) -> TrainResult:
    assert_vendor_present()
    if not torch.cuda.is_available() and not allow_cpu_train():
        raise RuntimeError("CUDA not available. Set MEMO_ALLOW_CPU_TRAIN=1 for tiny CPU proof.")

    use_tiny = tiny_mode_enabled() if tiny is None else tiny
    output_dir = output_dir or MEMORY_CHECKPOINT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    patch = str(APP_ROOT / "vendor_patches")
    env["PYTHONPATH"] = os.pathsep.join([patch, str(SFT_DIR), env.get("PYTHONPATH", "")])
    env["WANDB_DISABLED"] = "true"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    cmd = _build_train_command(reflection_json, output_dir, tiny=use_tiny)
    result = subprocess.run(cmd, cwd=str(SFT_DIR), env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Memory LoRA training failed.\nstdout tail:\n{result.stdout[-3000:]}\n"
            f"stderr tail:\n{result.stderr[-3000:]}"
        )

    merged = output_dir / "final"
    if not merged.exists():
        candidates = sorted(output_dir.glob("**/merged"), key=lambda p: p.stat().st_mtime)
        merged = candidates[-1] if candidates else output_dir

    return TrainResult(output_dir=output_dir, merged_dir=merged)
