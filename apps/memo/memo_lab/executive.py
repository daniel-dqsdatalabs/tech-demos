"""Frozen Executive — MeMo structured multi-turn protocol (Section 4.4)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from memo_lab.memory import FrozenSynthesizer, MemoryModel

WH_WORDS = ("who", "what", "when", "where", "why", "how", "which", "quem", "o que", "como", "onde")


@dataclass
class StageTrace:
    """Human-readable trace of the three inference stages."""

    grounding_subqueries: list[str] = field(default_factory=list)
    grounding_responses: list[str] = field(default_factory=list)
    entity_queries: list[str] = field(default_factory=list)
    entity_responses: list[str] = field(default_factory=list)
    entity_guess: str | None = None
    seek_queries: list[str] = field(default_factory=list)
    seek_responses: list[str] = field(default_factory=list)
    final_answer: str = ""

    def format_markdown(self) -> str:
        lines = ["### Stage 1 — Grounding"]
        for idx, (query, response) in enumerate(
            zip(self.grounding_subqueries, self.grounding_responses, strict=False), start=1
        ):
            lines.append(f"{idx}. **EM → MEM:** {query}")
            lines.append(f"   - **MEM:** {response}")

        lines.append("\n### Stage 2 — Entity identification")
        for idx, (query, response) in enumerate(
            zip(self.entity_queries, self.entity_responses, strict=False), start=1
        ):
            lines.append(f"{idx}. **EM → MEM:** {query}")
            lines.append(f"   - **MEM:** {response}")
        if self.entity_guess:
            lines.append(f"- **Entity:** `{self.entity_guess}`")

        lines.append("\n### Stage 3 — Answer seeking & synthesis")
        for idx, (query, response) in enumerate(
            zip(self.seek_queries, self.seek_responses, strict=False), start=1
        ):
            lines.append(f"{idx}. **EM → MEM:** {query}")
            lines.append(f"   - **MEM:** {response}")
        lines.append(f"\n**Final (frozen EM):** {self.final_answer}")
        return "\n".join(lines)


class MeMoExecutive:
    """Black-box Executive querying a trained Memory model — no corpus retrieval."""

    def __init__(self, memory: MemoryModel, synthesizer: FrozenSynthesizer | None = None) -> None:
        self.memory = memory
        self.synthesizer = synthesizer or FrozenSynthesizer()

    def _decompose_grounding(self, question: str) -> list[str]:
        """Stage 1: atomic clue-probing sub-questions."""
        clauses = re.split(r"\b(?:and|e|but|porém|entretanto)\b", question, flags=re.IGNORECASE)
        subqueries = [clause.strip(" ?.") for clause in clauses if clause.strip()]
        if not subqueries:
            subqueries = [question.strip()]

        wh_subqueries = [
            f"What detail answers: {question}?",
            f"Which fact is needed to answer: {question}?",
        ]
        for token in WH_WORDS:
            if token in question.lower():
                wh_subqueries.append(f"Focus on '{token}' for: {question}")
                break

        merged = subqueries + wh_subqueries
        unique: list[str] = []
        for item in merged:
            if item not in unique:
                unique.append(item)
        return unique[:4]

    def _entity_stage(self, question: str, grounding: list[str]) -> tuple[list[str], list[str], str | None]:
        """Stage 2: entity surfacing via Memory reflections."""
        queries = [
            f"Which named entity is described as follows (from corpus)? Context: {' '.join(grounding[:2])}",
            f"Identify the main subject related to: {question}",
        ]
        responses = [self.memory.answer(q) for q in queries]
        entity = None
        for response in responses:
            candidate = response.strip().split("\n")[0]
            if 2 < len(candidate) < 80:
                entity = candidate
                break
        return queries, responses, entity

    def _seek_stage(self, question: str, entity: str | None) -> tuple[list[str], list[str]]:
        """Stage 3: additional supporting facts from Memory."""
        focus = entity or "the topic"
        queries = [
            f"Provide fact related to document knowledge about {focus}.",
            f"According to the knowledge base, what is stated about: {question}?",
        ]
        responses = [self.memory.answer(q) for q in queries]
        return queries, responses

    def answer(self, question: str) -> StageTrace:
        if not self.memory.trained:
            raise ValueError("Train or load the Memory model before asking questions.")

        trace = StageTrace()

        trace.grounding_subqueries = self._decompose_grounding(question)
        trace.grounding_responses = [
            self.memory.answer(sub_q) for sub_q in trace.grounding_subqueries
        ]

        entity_queries, entity_responses, entity = self._entity_stage(
            question, trace.grounding_responses
        )
        trace.entity_queries = entity_queries
        trace.entity_responses = entity_responses
        trace.entity_guess = entity

        if entity:
            trace.seek_queries, trace.seek_responses = self._seek_stage(question, entity)
        else:
            trace.seek_queries = []
            trace.seek_responses = []

        evidence_lines = []
        evidence_lines.extend(f"- {r}" for r in trace.grounding_responses)
        evidence_lines.extend(f"- {r}" for r in trace.entity_responses)
        evidence_lines.extend(f"- {r}" for r in trace.seek_responses)
        evidence = "\n".join(evidence_lines)

        trace.final_answer = self.synthesizer.synthesize(question, evidence)
        return trace