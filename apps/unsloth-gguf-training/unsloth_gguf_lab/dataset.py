"""Load bundled JSONL and format for SFTTrainer text field."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset


def _row_to_text(row: dict[str, Any]) -> str:
    if "text" in row and row["text"]:
        return str(row["text"])
    instruction = str(row.get("instruction", "")).strip()
    inp = str(row.get("input", "")).strip()
    output = str(row.get("output", "")).strip()
    if inp:
        user = f"{instruction}\n\n{inp}"
    else:
        user = instruction
    return (
        f"### Instruction:\n{user}\n\n"
        f"### Response:\n{output}"
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_train_dataset(path: Path) -> Dataset:
    """HF Dataset with a `text` column for SFTTrainer."""
    rows = load_jsonl(path)
    texts = [{"text": _row_to_text(r)} for r in rows]
    return Dataset.from_list(texts)


def load_eval_items(path: Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for row in load_jsonl(path):
        items.append(
            {
                "id": str(row.get("id", len(items))),
                "prompt": str(row.get("prompt", row.get("instruction", ""))),
                "reference": str(row.get("reference", row.get("output", ""))),
            }
        )
    return items