"""Load user documents from text files and PDFs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class LoadedDocument:
    """One corpus document with stable id and plain text."""

    doc_id: str
    title: str
    text: str
    source_path: str | None = None


SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".pdf"}


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_text_file(path: Path) -> str:
    """Read a UTF-8 text or markdown file."""
    return _normalize_whitespace(path.read_text(encoding="utf-8", errors="replace"))


def read_pdf_file(path: Path) -> str:
    """Extract text layer from a PDF."""
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            parts.append(extracted.strip())
    return _normalize_whitespace("\n\n".join(parts))


def load_document(path: Path) -> LoadedDocument:
    """Load a single supported document."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        text = read_pdf_file(path)
    else:
        text = read_text_file(path)

    if not text:
        raise ValueError(f"No extractable text in {path.name}")

    doc_id = path.stem
    return LoadedDocument(
        doc_id=doc_id,
        title=path.name,
        text=text,
        source_path=str(path),
    )


def load_documents(paths: list[Path]) -> list[LoadedDocument]:
    """Load many documents, skipping invalid paths with clear errors upstream."""
    docs: list[LoadedDocument] = []
    for path in paths:
        docs.append(load_document(path))
    return docs


def load_sample_corpus(data_dir: Path) -> list[LoadedDocument]:
    """Load all bundled sample files from data/."""
    paths = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No sample documents under {data_dir}")
    return load_documents(paths)


def merge_corpus_texts(documents: list[LoadedDocument]) -> str:
    """Join documents for display only (not used at Memory inference)."""
    return "\n\n---\n\n".join(f"## {doc.title}\n{doc.text}" for doc in documents)
