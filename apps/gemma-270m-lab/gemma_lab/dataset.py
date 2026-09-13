"""Load offline synthetic pt-BR document dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "pt-br-docs.json"


@dataclass(frozen=True)
class LabelDefinition:
    """Document label metadata."""

    id: str
    name: str
    keywords: list[str]


@dataclass(frozen=True)
class Sample:
    """Labeled document snippet."""

    label: str
    text: str


def load_dataset() -> tuple[list[LabelDefinition], list[Sample]]:
    """Load labels and samples from JSON."""
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    labels = [
        LabelDefinition(id=item["id"], name=item["name"], keywords=item["keywords"])
        for item in raw["labels"]
    ]
    samples = [Sample(label=item["label"], text=item["text"]) for item in raw["samples"]]
    return labels, samples


def label_name_map(labels: list[LabelDefinition]) -> dict[str, str]:
    """Map label id to display name."""
    return {label.id: label.name for label in labels}
