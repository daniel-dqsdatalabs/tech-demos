from pathlib import Path

from memo_lab.corpus_jsonl import export_nqa_jsonl
from memo_lab.documents import LoadedDocument


def test_export_nqa_jsonl_creates_files(tmp_path: Path) -> None:
    docs = [
        LoadedDocument(doc_id="a", title="a.txt", text="word " * 50),
        LoadedDocument(doc_id="b", title="b.txt", text="other " * 40),
    ]
    corpus = tmp_path / "corpus.jsonl"
    questions = tmp_path / "questions.jsonl"
    export_nqa_jsonl(docs, corpus, questions)
    assert corpus.exists()
    assert questions.exists()
    assert corpus.read_text(encoding="utf-8").count("\n") >= 2
