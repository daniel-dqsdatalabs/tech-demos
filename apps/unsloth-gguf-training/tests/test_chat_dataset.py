import json
from pathlib import Path

import pytest

from unsloth_gguf_lab.config import DEFAULT_MESSAGES_DATASET
from unsloth_gguf_lab.dataset import encode_chat_dataset, load_chat_dataset


class _FakeTokens:
    """Mimics the pt tensor shape the chat template returns."""

    def __init__(self, ids: list[int]) -> None:
        self._ids = ids

    def __getitem__(self, _index: int) -> "_FakeTokens":
        return self

    def tolist(self) -> list[int]:
        return self._ids


class _FakeTokenizer:
    """One token per whitespace word across every message."""

    def apply_chat_template(self, messages, **_kwargs) -> dict[str, _FakeTokens]:
        words = " ".join(m["content"] for m in messages).split()
        return {"input_ids": _FakeTokens(list(range(len(words))))}


def test_bundled_messages_dataset_loads() -> None:
    ds = load_chat_dataset(DEFAULT_MESSAGES_DATASET)
    assert len(ds) >= 10
    first = ds[0]["messages"]
    assert first[0]["role"] == "user"
    assert first[-1]["role"] == "assistant"
    assert first[-1]["content"] in {"billing", "shipping"}


def test_load_chat_dataset_rejects_missing_messages(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"text": "not a conversation"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_chat_dataset(bad)


def test_encode_chat_dataset_filters_overlong_rows(tmp_path: Path) -> None:
    rows = [
        {"messages": [{"role": "user", "content": "short one"}]},
        {"messages": [{"role": "user", "content": "this very long row has far too many words"}]},
    ]
    path = tmp_path / "messages.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    encoded = encode_chat_dataset(load_chat_dataset(path), _FakeTokenizer(), max_seq_length=4)
    assert len(encoded) == 1
    assert encoded[0]["input_ids"] == [0, 1]


def test_encode_chat_dataset_raises_when_nothing_fits(tmp_path: Path) -> None:
    path = tmp_path / "messages.jsonl"
    row = {"messages": [{"role": "user", "content": "way too many words for the tiny limit"}]}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        encode_chat_dataset(load_chat_dataset(path), _FakeTokenizer(), max_seq_length=2)
