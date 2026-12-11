#!/usr/bin/env python3
"""Non-GPU smoke: corpus export, vendored prompts, cached reflection schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memo_lab.config import CACHED_REFLECTION_PATH
from memo_lab.corpus_jsonl import export_nqa_jsonl
from memo_lab.config import DEFAULT_DATA_DIR
from memo_lab.documents import load_sample_corpus
from memo_lab.upstream import assert_vendor_present, prime_upstream_import_paths


def main() -> None:
    assert_vendor_present()
    prime_upstream_import_paths()
    from general_eval_prompt_utils import generate_grounding_subquestions

    docs = load_sample_corpus(DEFAULT_DATA_DIR)
    corpus = Path("/tmp/memo_smoke_corpus.jsonl")
    qns = Path("/tmp/memo_smoke_qns.jsonl")
    export_nqa_jsonl(docs, corpus, qns)
    assert corpus.exists() and qns.exists()

    prompt = generate_grounding_subquestions("What does the architecture review forbid?")
    assert "architecture review" in prompt.lower()

    data = json.loads(CACHED_REFLECTION_PATH.read_text(encoding="utf-8"))
    assert "qa_pairs_cache" in data
    pairs = sum(len(x.get("qa_pairs", [])) for x in data["qa_pairs_cache"])
    assert pairs >= 2

    print("OK smoke:", pairs, "cached pairs;", "corpus lines", corpus.read_text().count("\n") + 1)


if __name__ == "__main__":
    main()
