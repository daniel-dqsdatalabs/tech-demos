from pathlib import Path

from unsloth_gguf_lab.dataset import load_eval_items, load_train_dataset

ROOT = Path(__file__).resolve().parent.parent


def test_train_dataset_has_text_column() -> None:
    ds = load_train_dataset(ROOT / "data" / "sample_finetune.jsonl")
    assert len(ds) >= 5
    assert "text" in ds.column_names
    assert "Instruction" in ds[0]["text"]


def test_eval_items() -> None:
    items = load_eval_items(ROOT / "data" / "eval_questions.jsonl")
    assert len(items) == 4
    assert items[0]["reference"]
