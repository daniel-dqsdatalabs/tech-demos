"""Stub so vendored eval modules import without DeepEval installed."""

from __future__ import annotations


def run_evaluation(*_args: object, **_kwargs: object) -> None:
    return None


def run_evaluation_multi_answer(*_args: object, **_kwargs: object) -> list:
    return []
