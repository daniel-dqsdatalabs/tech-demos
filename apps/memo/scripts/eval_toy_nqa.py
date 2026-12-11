#!/usr/bin/env python3
"""Toy NQA-style eval: exact-match accuracy (not paper DeepEval)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memo_lab.config import CACHED_REFLECTION_PATH, MEMORY_CHECKPOINT_DIR, demo_mode_enabled
from memo_lab.demo_fallback import DemoMemory, build_demo_pairs
from memo_lab.documents import load_sample_corpus, DEFAULT_DATA_DIR
from memo_lab.executive.official import run_official_protocol_sync
from memo_lab.memory.hf_memory import HuggingFaceMemory, MemoryOpenAIAdapter


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _match(prediction: str, references: list[str]) -> bool:
    pred = _normalize(prediction)
    for ref in references:
        ref_n = _normalize(ref)
        if ref_n in pred or pred in ref_n:
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, default=ROOT / "data/eval/toy_nqa.json")
    parser.add_argument("--checkpoint", type=Path, default=MEMORY_CHECKPOINT_DIR / "final")
    parser.add_argument("--report", type=Path, default=ROOT / ".checkpoints/eval_toy_report.json")
    parser.add_argument("--use-demo", action="store_true", default=demo_mode_enabled())
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))

    if args.use_demo:
        docs = load_sample_corpus(DEFAULT_DATA_DIR)
        mem = DemoMemory()
        mem.train(build_demo_pairs(docs))

        class _Adapter:
            def __init__(self, memory: DemoMemory) -> None:
                self._memory = memory
                self.chat = self

            class _C:
                def __init__(self, outer) -> None:
                    self._outer = outer

                async def create(self, *, messages, **_k):
                    q = messages[-1]["content"].split("Answer this question:")[-1].strip()
                    ans = self._outer._memory.answer(q)

                    class M:
                        content = ans

                    class Ch:
                        message = M()

                    class R:
                        choices = [Ch()]

                    return R()

            def __init__(self, memory: DemoMemory) -> None:
                self._memory = memory
                self.chat = self._C(self)

        adapter = _Adapter(mem)
        mode = "demo-heuristic-memory"
    else:
        memory = HuggingFaceMemory(args.checkpoint)
        memory.load()
        adapter = MemoryOpenAIAdapter(memory)
        mode = "merged-qwen-memory"

    results = []
    correct = 0
    for item in questions:
        if not os.environ.get("MEMO_EXEC_API_KEY") and not os.environ.get("MEMO_SYNTH_API_KEY"):
            print("SKIP: Executive API not configured — cannot run official eval protocol.")
            sys.exit(2)
        trace = run_official_protocol_sync(item["question"], adapter)
        hit = _match(trace.final_answer, item["answers"])
        correct += int(hit)
        results.append(
            {
                "question": item["question"],
                "prediction": trace.final_answer,
                "references": item["answers"],
                "correct": hit,
            }
        )

    accuracy = correct / max(len(questions), 1)
    report = {
        "mode": mode,
        "questions": len(questions),
        "correct": correct,
        "accuracy": accuracy,
        "note": "Toy subset only — not comparable to paper NarrativeQA (~26.85% with Qwen2.5-32B EM).",
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": accuracy, "correct": correct, "total": len(questions)}, indent=2))


if __name__ == "__main__":
    main()
