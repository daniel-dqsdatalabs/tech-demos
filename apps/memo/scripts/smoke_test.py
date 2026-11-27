#!/usr/bin/env python3
"""Smoke test: load samples → synthesize → train memory → executive query."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Fast, deterministic path for CI / CPU VMs
os.environ.setdefault("MEMO_DEMO_MODE", "1")

from memo_lab.config import DEFAULT_DATA_DIR
from memo_lab.documents import load_sample_corpus
from memo_lab.executive import MeMoExecutive
from memo_lab.memory import MemoryModel
from memo_lab.synthesis import build_reflection_dataset


def main() -> None:
    documents = load_sample_corpus(DEFAULT_DATA_DIR)
    pairs = build_reflection_dataset(documents)
    assert len(pairs) >= 5, f"Expected reflection pairs, got {len(pairs)}"

    memory = MemoryModel(demo_mode=True)
    memory.train(pairs)
    assert memory.trained

    executive = MeMoExecutive(memory)
    trace = executive.answer("What is forbidden in the architecture review?")
    assert trace.final_answer, "Executive must return a final answer"
    assert trace.grounding_subqueries, "Stage 1 grounding must run"

    print("OK: reflection pairs =", len(pairs))
    print("OK: final answer =", trace.final_answer[:200])
    print("OK: stages =", len(trace.grounding_subqueries), "grounding sub-queries")


if __name__ == "__main__":
    main()