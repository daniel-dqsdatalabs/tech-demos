"""Legacy heuristic synthesis (DEMO MODE only)."""

from __future__ import annotations

# Re-export from previous implementation for offline fallback.
from memo_lab import _legacy_synthesis_impl as _impl

ReflectionPair = _impl.ReflectionPair
build_reflection_dataset = _impl.build_reflection_dataset
