"""Typed entry points into vendored MeMo modules (runtime sys.path is set upstream)."""

from __future__ import annotations

from memo_lab.upstream import prime_upstream_import_paths


def generate_grounding_subquestions(question: str) -> str:
    """Call vendored prompt helper for grounding sub-questions."""
    prime_upstream_import_paths()
    from general_eval_prompt_utils import generate_grounding_subquestions as _generate

    return _generate(question)


def prepare_prompt_for_checking_mem_knowledge(content: str) -> str:
    """Format a sub-query for the Memory model (vendored MeMo SFT helper)."""
    prime_upstream_import_paths()
    from model_utils import prepare_prompt_for_checking_mem_knowledge as _prepare

    return _prepare(content)
