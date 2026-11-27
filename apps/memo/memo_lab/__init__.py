"""MeMo demo package — Memory as a Model on a small corpus."""

from memo_lab.config import demo_mode_enabled
from memo_lab.executive import MeMoExecutive, StageTrace
from memo_lab.memory import MemoryModel, MemoryTrainConfig
from memo_lab.synthesis import ReflectionPair, build_reflection_dataset

__all__ = [
    "MeMoExecutive",
    "MemoryModel",
    "MemoryTrainConfig",
    "ReflectionPair",
    "StageTrace",
    "build_reflection_dataset",
    "demo_mode_enabled",
]