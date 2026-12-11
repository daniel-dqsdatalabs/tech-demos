"""Paths into vendored arunv3rma/MeMo (MIT)."""

from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = APP_ROOT / "vendor" / "memo-upstream"
PATCH_ROOT = APP_ROOT / "vendor_patches"
UPSTREAM_COMMIT = "a679d322cf7723185f14603a67595bf0bdf98c69"

DATASYNTH_DIR = VENDOR_ROOT / "data_synthesis_pipeline"
SFT_DIR = VENDOR_ROOT / "sft_training"
EVAL_DIR = VENDOR_ROOT / "evaluation_pipeline"


def prime_upstream_import_paths() -> None:
    """Put patch + upstream modules on sys.path for official imports."""
    for entry in (str(PATCH_ROOT), str(DATASYNTH_DIR), str(EVAL_DIR), str(SFT_DIR)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def assert_vendor_present() -> None:
    if not VENDOR_ROOT.is_dir():
        raise FileNotFoundError(
            f"Missing vendored MeMo at {VENDOR_ROOT}. See vendor/THIRD_PARTY.md"
        )
