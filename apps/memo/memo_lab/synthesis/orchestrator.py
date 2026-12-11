"""Run official MeMo reflection QA synthesis (steps 1–5) via vendored scripts."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from memo_lab.config import SYNTH_WORK_DIR, apply_synth_env, synthesis_configured
from memo_lab.corpus_jsonl import export_nqa_jsonl
from memo_lab.documents import LoadedDocument
from memo_lab.upstream import DATASYNTH_DIR, assert_vendor_present, prime_upstream_import_paths


@dataclass
class SynthesisResult:
    final_json_path: Path
    work_dir: Path
    steps_completed: list[str]


COMMON_OPENAI_ARGS = ["--use_openai", "--ports", "8000", "--dataset", "nqa", "--test_mode"]
PYTHON = sys.executable


def _env() -> dict[str, str]:
    apply_synth_env()
    prime_upstream_import_paths()
    env = os.environ.copy()
    from memo_lab.upstream import APP_ROOT

    patch = str(APP_ROOT / "vendor_patches")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [patch, str(DATASYNTH_DIR), existing]))
    return env


def _run_step(command: list[str], step_name: str) -> None:
    result = subprocess.run(
        command,
        cwd=str(DATASYNTH_DIR),
        env=_env(),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Synthesis step {step_name} failed (exit {result.returncode}).\n"
            f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
        )


def run_official_synthesis(
    documents: list[LoadedDocument],
    *,
    work_dir: Path | None = None,
    num_epochs: int = 1,
    use_openai: bool = True,
    max_num_docs: int = 10,
) -> SynthesisResult:
    assert_vendor_present()
    if use_openai and not synthesis_configured():
        raise ValueError(
            "Generator not configured. Set MEMO_SYNTH_BASE_URL, MEMO_SYNTH_API_KEY, MEMO_SYNTH_MODEL "
            "or MEMO_LOCAL_HF_MODEL (see README)."
        )

    work_dir = work_dir or SYNTH_WORK_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = work_dir / "corpus_chunks.jsonl"
    questions_path = work_dir / "questions_bridge.jsonl"
    export_nqa_jsonl(documents, corpus_path, questions_path)

    prefix = f"custom_subset{max_num_docs}_epochs{num_epochs}"
    direct = work_dir / f"{prefix}_directfact.json"
    indirect = work_dir / f"{prefix}_indirectfact.json"
    combined = work_dir / f"{prefix}_combined.json"
    consolidation = work_dir / f"{prefix}_consolidation.json"
    verified = work_dir / f"{prefix}_verified.json"
    surface = work_dir / f"{prefix}_surface_entity.json"
    final = work_dir / f"{prefix}_crossdoc_final.json"

    llm_flags = COMMON_OPENAI_ARGS if use_openai else ["--ports", "8000"]

    steps: list[tuple[str, list[str]]] = [
        (
            "1a_direct",
            [
                PYTHON,
                "generate_directfact_qa.py",
                *llm_flags,
                "--output_file_path",
                str(direct),
                "--corpus_path",
                str(corpus_path),
                "--qns_path",
                str(questions_path),
                "--num_epochs",
                str(num_epochs),
                "--max_num_questions",
                str(max_num_docs),
                "--max_concurrent_generation",
                "8",
            ],
        ),
        (
            "1b_indirect",
            [
                PYTHON,
                "generate_indirect_fact_qa.py",
                *llm_flags,
                "--output_file_path",
                str(indirect),
                "--corpus_path",
                str(corpus_path),
                "--qns_path",
                str(questions_path),
                "--num_epochs",
                str(num_epochs),
                "--max_num_questions",
                str(max_num_docs),
                "--max_concurrent_generation",
                "8",
            ],
        ),
        (
            "1_combine",
            [
                PYTHON,
                "combine_direct_and_indirect.py",
                "--direct_json_path",
                str(direct),
                "--indirect_json_path",
                str(indirect),
                "--output_json_path",
                str(combined),
            ],
        ),
        (
            "2_consolidation",
            [
                PYTHON,
                "generate_consolidation_cache.py",
                *llm_flags,
                "--input_file_path",
                str(combined),
                "--output_file_path",
                str(consolidation),
                "--corpus_path",
                str(corpus_path),
                "--min_qa_pairs",
                "2",
                "--num_hedges",
                "2",
            ],
        ),
        (
            "3_self_containment",
            [
                PYTHON,
                "check_self_containment_post_combination.py",
                *llm_flags,
                "--input_file_path",
                str(consolidation),
                "--output_file_path",
                str(verified),
                "--corpus_path",
                str(corpus_path),
            ],
        ),
        (
            "4_surface_entity",
            [
                PYTHON,
                "generate_surface_entity_cache.py",
                *llm_flags,
                "--input_file_path",
                str(verified),
                "--output_file_path",
                str(surface),
                "--corpus_path",
                str(corpus_path),
                "--include_source_qa_pairs",
            ],
        ),
        (
            "5_crossdoc",
            [
                PYTHON,
                "generate_crossdoc_entity_combination_cache.py",
                *llm_flags,
                "--input_file_path",
                str(surface),
                "--output_file_path",
                str(final),
                "--qns_path",
                str(questions_path),
                "--max_num_questions",
                str(max_num_docs),
                "--min_docs_with_qa",
                "2",
                "--include_source_qa_pairs",
                "--max_other_qa_per_batch",
                "10",
                "--num_hedges",
                "2",
            ],
        ),
    ]

    completed: list[str] = []
    for name, cmd in steps:
        _run_step(cmd, name)
        completed.append(name)

    return SynthesisResult(final_json_path=final, work_dir=work_dir, steps_completed=completed)
