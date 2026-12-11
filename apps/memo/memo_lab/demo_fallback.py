"""Offline heuristic fallback when MEMO_DEMO_MODE=1 (not paper faithful)."""

from __future__ import annotations

from difflib import SequenceMatcher

from memo_lab.synthesis import legacy as legacy_synthesis


class DemoMemory:
    def __init__(self) -> None:
        self._pairs: list[legacy_synthesis.ReflectionPair] = []

    def train(self, pairs: list[legacy_synthesis.ReflectionPair]) -> None:
        self._pairs = list(pairs)

    def answer(self, question: str) -> str:
        if not self._pairs:
            return "I don't know"
        best = self._pairs[0]
        best_score = -1.0
        for pair in self._pairs:
            score = SequenceMatcher(None, question.lower(), pair.question.lower()).ratio()
            if score > best_score:
                best_score = score
                best = pair
        return best.answer


def build_demo_pairs(documents) -> list[legacy_synthesis.ReflectionPair]:
    return legacy_synthesis.build_reflection_dataset(documents)
