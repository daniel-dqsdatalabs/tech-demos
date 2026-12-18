"""CUDA / dry-run detection."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Literal

RunMode = Literal["gpu", "dry_run"]


@dataclass(frozen=True)
class HardwareReport:
    """What this machine can run."""

    cuda_available: bool
    device_name: str | None
    vram_gib: float | None
    mode: RunMode
    reason: str


def _torch_cuda_available() -> tuple[bool, str | None, float | None]:
    try:
        import torch  # ty: ignore[import-not-found]  # optional [gpu] extra, guarded by ImportError
    except ImportError:
        return False, None, None
    if not torch.cuda.is_available():
        return False, None, None
    device = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / (1024**3)
    return True, device, round(vram, 2)


def _nvidia_smi_vram() -> tuple[bool, str | None, float | None]:
    if not shutil.which("nvidia-smi"):
        return False, None, None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if not out:
            return False, None, None
        line = out.splitlines()[0]
        name, mem_mib = [p.strip() for p in line.split(",", 1)]
        return True, name, round(float(mem_mib) / 1024, 2)
    except (subprocess.SubprocessError, ValueError, OSError):
        return False, None, None


def detect_hardware(force_dry_run: bool | None = None) -> HardwareReport:
    """Pick gpu vs dry_run. Honors UNSLOTH_GGUF_DRY_RUN=1."""
    env_force = os.environ.get("UNSLOTH_GGUF_DRY_RUN", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if force_dry_run is True or env_force:
        return HardwareReport(
            cuda_available=False,
            device_name=None,
            vram_gib=None,
            mode="dry_run",
            reason="UNSLOTH_GGUF_DRY_RUN set or --dry-run passed",
        )

    cuda, name, vram = _torch_cuda_available()
    if cuda:
        return HardwareReport(
            cuda_available=True,
            device_name=name,
            vram_gib=vram,
            mode="gpu",
            reason="torch.cuda.is_available()",
        )

    smi, smi_name, smi_vram = _nvidia_smi_vram()
    if smi:
        return HardwareReport(
            cuda_available=True,
            device_name=smi_name,
            vram_gib=smi_vram,
            mode="gpu",
            reason="nvidia-smi present (install torch+unsloth for training)",
        )

    return HardwareReport(
        cuda_available=False,
        device_name=None,
        vram_gib=None,
        mode="dry_run",
        reason="No CUDA GPU detected",
    )
