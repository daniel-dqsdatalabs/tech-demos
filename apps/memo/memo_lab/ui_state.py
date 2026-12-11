"""In-memory Gradio wizard state (single-user demo)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from memo_lab.demo_fallback import DemoMemory
from memo_lab.documents import LoadedDocument
from memo_lab.executive.demo_adapter import DemoExecutiveAdapter
from memo_lab.memory.hf_memory import HuggingFaceMemory, MemoryOpenAIAdapter


@dataclass
class MemoUiState:
    documents: list[LoadedDocument] = field(default_factory=list)
    reflection_json: Path | None = None
    memory: DemoMemory | HuggingFaceMemory | None = None
    memory_adapter: DemoExecutiveAdapter | MemoryOpenAIAdapter | None = None


def ensure_demo_memory(state: MemoUiState) -> DemoMemory:
    if not isinstance(state.memory, DemoMemory):
        raise RuntimeError("Demo memory is not loaded")
    return state.memory


def ensure_memory_adapter(state: MemoUiState) -> DemoExecutiveAdapter | MemoryOpenAIAdapter:
    adapter = state.memory_adapter
    if adapter is None:
        raise RuntimeError("Memory adapter is not loaded")
    return adapter


__all__ = ["MemoUiState", "ensure_demo_memory", "ensure_memory_adapter"]
