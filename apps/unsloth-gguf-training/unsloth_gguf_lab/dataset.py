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
    return f"### Instruction:\n{user}\n\n### Response:\n{output}"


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


def load_chat_dataset(path: Path) -> Dataset:
    """HF Dataset with a `messages` column (one conversation per JSONL line)."""
    rows = load_jsonl(path)
    conversations = []
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Each line in {path} needs a non-empty 'messages' list")
        conversations.append({"messages": messages})
    return Dataset.from_list(conversations)


def encode_chat_dataset(dataset: Dataset, tokenizer: Any, max_seq_length: int) -> Dataset:
    """Tokenize conversations per the Qwen4 guide: chat template, drop over-length rows."""

    def encode(row: dict[str, Any]) -> dict[str, list[int]]:
        tokens = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        return {"input_ids": tokens["input_ids"][0].tolist()}

    encoded = dataset.map(encode, remove_columns=dataset.column_names)
    encoded = encoded.filter(lambda row: 0 < len(row["input_ids"]) <= max_seq_length)
    if not len(encoded):
        raise ValueError("No complete conversations fit. Check max_seq_length.")
    return encoded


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
