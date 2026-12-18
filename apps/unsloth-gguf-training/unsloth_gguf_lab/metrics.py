"""Honest, lightweight eval metrics (no model quality claims without inference)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


def normalize_answer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def exact_match(prediction: str, reference: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(reference)


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = set(pred_tokens) & set(ref_tokens)
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


@dataclass
class EvalSummary:
    n: int
    exact_match_rate: float
    mean_token_f1: float
    mode: str
    note: str


def summarize(predictions: list[str], references: list[str], mode: str, note: str) -> EvalSummary:
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")
    if not predictions:
        return EvalSummary(0, 0.0, 0.0, mode, note)
    em = sum(exact_match(p, r) for p, r in zip(predictions, references, strict=True)) / len(
        predictions
    )
    f1 = sum(token_f1(p, r) for p, r in zip(predictions, references, strict=True)) / len(
        predictions
    )
    return EvalSummary(
        n=len(predictions),
        exact_match_rate=round(em, 4),
        mean_token_f1=round(f1, 4),
        mode=mode,
        note=note,
    )
