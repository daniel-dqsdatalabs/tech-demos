"""Export user documents to NQA-style JSONL for official synthesis scripts."""

from __future__ import annotations

import json
from pathlib import Path

from memo_lab.documents import LoadedDocument

DEFAULT_CHUNK_WORDS = 800
DEFAULT_OVERLAP_WORDS = 80


def _chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def export_nqa_jsonl(
    documents: list[LoadedDocument],
    corpus_path: Path,
    questions_path: Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
) -> tuple[Path, Path]:
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_ids: list[str] = []

    with corpus_path.open("w", encoding="utf-8") as corpus_file:
        for doc in documents:
            for chunk_idx, chunk in enumerate(_chunk_words(doc.text, chunk_size, overlap)):
                chunk_id = f"{doc.doc_id}__chunk_{chunk_idx}"
                chunk_ids.append(chunk_id)
                row = {"docid": chunk_id, "text": chunk, "url": doc.source_path or ""}
                corpus_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    with questions_path.open("w", encoding="utf-8") as qns_file:
        evidence = [{"docid": cid} for cid in chunk_ids]
        placeholder = {
            "query_id": "custom_corpus_bridge",
            "question": "What knowledge is encoded in this corpus?",
            "answers": [],
            "document_id": documents[0].doc_id if documents else "corpus",
            "evidence_docs": evidence,
            "gold_docs": evidence[: min(3, len(evidence))],
        }
        qns_file.write(json.dumps(placeholder, ensure_ascii=False) + "\n")

    return corpus_path, questions_path
