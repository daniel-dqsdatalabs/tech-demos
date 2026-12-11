"""Frozen Executive using vendored structured multi-turn protocol (§4.4)."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from dataclasses import dataclass, field
from types import ModuleType

from openai import AsyncOpenAI

from memo_lab.config import executive_endpoints, tiny_mode_enabled
from memo_lab.executive.demo_adapter import DemoExecutiveAdapter
from memo_lab.memory.hf_memory import MemoryOpenAIAdapter
from memo_lab.upstream import APP_ROOT, EVAL_DIR, prime_upstream_import_paths


@dataclass
class ExecutiveTrace:
    question: str
    final_answer: str
    justification: str = ""
    grounding_subquestions: list[str] = field(default_factory=list)
    raw_result: dict = field(default_factory=dict)

    def format_markdown(self) -> str:
        lines = [
            "### Stage 1 — Grounding",
            *[f"- {q}" for q in self.grounding_subquestions],
            "",
            "### Stage 2 — Entity identification",
            f"- Confirmed entity: `{self.raw_result.get('confirmed_entity')}`",
            "",
            "### Stage 3 — Answer seeking & synthesis",
            f"**Final (frozen EM):** {self.final_answer}",
        ]
        if self.justification:
            lines.append(f"\n_Justification:_ {self.justification}")
        return "\n".join(lines)


def _load_eval_module() -> ModuleType:
    prime_upstream_import_paths()
    for mod_name in ("deepeval_utils",):
        patch_path = APP_ROOT / "vendor_patches" / f"{mod_name}.py"
        spec = importlib.util.spec_from_file_location(mod_name, patch_path)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)

    eval_path = EVAL_DIR / "structured_multi_turn" / "eval_nqa_trng_structured_multi_step.py"
    spec = importlib.util.spec_from_file_location("memo_official_eval_nqa", eval_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official eval module at {eval_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["memo_official_eval_nqa"] = module
    spec.loader.exec_module(module)
    return module


def _build_executive_client() -> AsyncOpenAI:
    endpoints = executive_endpoints()
    if not endpoints.api_key:
        raise ValueError("Executive API not configured (MEMO_EXEC_API_KEY / MEMO_SYNTH_API_KEY).")
    return AsyncOpenAI(base_url=endpoints.base_url or None, api_key=endpoints.api_key)


async def run_official_protocol(
    question: str,
    memory_adapter: DemoExecutiveAdapter | MemoryOpenAIAdapter,
    *,
    max_entity_turns: int | None = None,
    max_answer_turns: int | None = None,
) -> ExecutiveTrace:
    eval_mod = _load_eval_module()
    process_single_question = eval_mod.process_single_question

    lm_client = _build_executive_client()
    sm_client = memory_adapter
    em_model = executive_endpoints().model
    sm_model = "memory-local"

    tiny = tiny_mode_enabled()
    entity_turns = max_entity_turns or (2 if tiny else 5)
    answer_turns = max_answer_turns or (2 if tiny else 5)

    row = {"question": question, "groundtruth": []}
    result = await process_single_question(
        lm_client=lm_client,
        sm_client=sm_client,
        row=row,
        question_idx=0,
        max_new_tokens=2048 if tiny else 4096,
        thinking_budget=-1,
        stream=False,
        lm_model_id=em_model,
        sm_model_id=sm_model,
        lm_grounding_temperature=1.1,
        sm_grounding_temperature=0.7,
        lm_entity_temperature=1.0,
        sm_entity_temperature=0.7,
        lm_answer_temperature=1.0,
        sm_answer_temperature=0.7,
        lm_final_temperature=0.3,
        max_entity_turns=entity_turns,
        max_answer_turns=answer_turns,
        dead_end_threshold=2,
        sm_max_concurrent=4,
        skip_entity_pinning=False,
    )

    return ExecutiveTrace(
        question=question,
        final_answer=result.get("model_final_response", ""),
        justification=result.get("model_final_response_justification", ""),
        grounding_subquestions=result.get("grounding_subquestions", []),
        raw_result=result,
    )


def run_official_protocol_sync(
    question: str, memory_adapter: DemoExecutiveAdapter | MemoryOpenAIAdapter
) -> ExecutiveTrace:
    return asyncio.run(run_official_protocol(question, memory_adapter))
