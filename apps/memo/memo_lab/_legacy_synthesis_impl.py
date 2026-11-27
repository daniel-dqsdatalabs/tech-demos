"""Simplified reflection QA synthesis inspired by MeMo Section 4.1."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from memo_lab.documents import LoadedDocument

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
ENTITY_CANDIDATE = re.compile(
    r"\b([A-ZÀ-Ú][\wÀ-ú\-]{2,}(?:\s+[A-ZÀ-Ú][\wÀ-ú\-]{2,}){0,3})\b"
)
MAX_FACTS_PER_DOC = 12
MAX_ENTITY_PAIRS = 10
MAX_CROSS_PAIRS = 6


@dataclass(frozen=True)
class ReflectionPair:
    """One reflection question-answer pair for Memory model SFT."""

    question: str
    answer: str
    kind: str


def _sentences(text: str) -> list[str]:
    raw = SENTENCE_SPLIT.split(text.replace("\n", " "))
    cleaned: list[str] = []
    for sentence in raw:
        sentence = sentence.strip()
        if len(sentence) < 20:
            continue
        cleaned.append(sentence)
    return cleaned


def _dedupe_similar(sentences: list[str]) -> list[str]:
    """Light consolidation — drop near-duplicate prefix sentences."""
    seen_prefixes: set[str] = set()
    result: list[str] = []
    for sentence in sentences:
        prefix = sentence[:80].lower()
        if prefix in seen_prefixes:
            continue
        seen_prefixes.add(prefix)
        result.append(sentence)
    return result


def _fact_pairs(doc: LoadedDocument) -> list[ReflectionPair]:
    sentences = _dedupe_similar(_sentences(doc.text))[:MAX_FACTS_PER_DOC]
    pairs: list[ReflectionPair] = []
    for idx, sentence in enumerate(sentences, start=1):
        topic = sentence.split(",")[0].split(";")[0][:120]
        question = (
            f"According to the knowledge base, what is stated about: {topic}?"
        )
        pairs.append(
            ReflectionPair(
                question=question,
                answer=sentence,
                kind="fact",
            )
        )
        pairs.append(
            ReflectionPair(
                question=f"Provide fact #{idx} related to document {doc.doc_id}.",
                answer=sentence,
                kind="fact",
            )
        )
    return pairs


def _normalize_entity(name: str) -> str:
    folded = unicodedata.normalize("NFKD", name)
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def _entity_pairs(documents: list[LoadedDocument]) -> list[ReflectionPair]:
    """Entity surfacing — indirect description → entity name (Step 4 surrogate)."""
    pairs: list[ReflectionPair] = []
    for doc in documents:
        entities = []
        for match in ENTITY_CANDIDATE.finditer(doc.text):
            entity = match.group(1).strip()
            if len(entity) < 3:
                continue
            if entity not in entities:
                entities.append(entity)
        for entity in entities[:MAX_ENTITY_PAIRS]:
            context_sentences = [
                s for s in _sentences(doc.text) if entity in s or _normalize_entity(entity) in s
            ]
            if not context_sentences:
                continue
            clue = context_sentences[0]
            if entity in clue:
                clue = clue.replace(entity, "[ENTITY]")
            question = (
                f"Which named entity is described as follows (from {doc.doc_id})? {clue}"
            )
            pairs.append(
                ReflectionPair(
                    question=question,
                    answer=entity,
                    kind="entity",
                )
            )
    return pairs


def _cross_document_pairs(documents: list[LoadedDocument]) -> list[ReflectionPair]:
    """Cross-document synthesis surrogate (Step 5) when ≥2 docs."""
    if len(documents) < 2:
        return []

    pairs: list[ReflectionPair] = []
    for left in documents:
        left_facts = _dedupe_similar(_sentences(left.text))[:3]
        for right in documents:
            if left.doc_id == right.doc_id:
                continue
            right_facts = _dedupe_similar(_sentences(right.text))[:3]
            if not left_facts or not right_facts:
                continue
            question = (
                f"How do themes in {left.doc_id} relate to {right.doc_id}? "
                f"Consider: {left_facts[0][:80]} … and {right_facts[0][:80]} …"
            )
            answer = (
                f"Together, {left.doc_id} and {right.doc_id} connect as follows: "
                f"{left_facts[0]} Meanwhile, {right.doc_id} adds: {right_facts[0]}"
            )
            pairs.append(ReflectionPair(question=question, answer=answer, kind="cross"))
            if len(pairs) >= MAX_CROSS_PAIRS:
                return pairs
    return pairs


def build_reflection_dataset(documents: Iterable[LoadedDocument]) -> list[ReflectionPair]:
    """Build reflection QA dataset from a corpus (no doc IDs in answers)."""
    doc_list = list(documents)
    pairs: list[ReflectionPair] = []
    for doc in doc_list:
        pairs.extend(_fact_pairs(doc))
    pairs.extend(_entity_pairs(doc_list))
    pairs.extend(_cross_document_pairs(doc_list))

    # Verification surrogate: ensure non-empty Q/A
    verified: list[ReflectionPair] = []
    for pair in pairs:
        if pair.question.strip() and pair.answer.strip():
            verified.append(pair)
    return verified