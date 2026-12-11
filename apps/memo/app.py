"""Gradio UI — official MeMo pipeline (synthesis → LoRA MEM → frozen EM)."""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr

from memo_lab.config import (
    CACHED_REFLECTION_PATH,
    DEFAULT_DATA_DIR,
    demo_mode_enabled,
    synthesis_configured,
    tiny_mode_enabled,
)
from memo_lab.demo_fallback import DemoMemory, build_demo_pairs
from memo_lab.documents import (
    SUPPORTED_SUFFIXES,
    LoadedDocument,
    load_document,
    load_sample_corpus,
    merge_corpus_texts,
)
from memo_lab.executive.demo_adapter import DemoExecutiveAdapter
from memo_lab.executive.official import run_official_protocol_sync
from memo_lab.memory.hf_memory import HuggingFaceMemory, MemoryOpenAIAdapter
from memo_lab.synthesis.orchestrator import run_official_synthesis
from memo_lab.training.lora_runner import train_memory_lora
from memo_lab.ui_state import MemoUiState, ensure_demo_memory, ensure_memory_adapter

STATE = MemoUiState()


def _documents_or_samples() -> list[LoadedDocument]:
    return STATE.documents or load_sample_corpus(DEFAULT_DATA_DIR)


def _banner() -> str:
    if demo_mode_enabled():
        return (
            "> **DEMO FALLBACK** (`MEMO_DEMO_MODE=1`) — heuristic memory only. "
            "Unset for the official Generator + Qwen LoRA + structured Executive path."
        )
    return (
        f"> **Official MeMo path** (vendored `arunv3rma/MeMo` @ `a679d322`). "
        f"Generator configured: **{'yes' if synthesis_configured() else 'no'}** · "
        f"Tiny: **{tiny_mode_enabled()}**"
    )


def _preview_reflection(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    cache = data.get("qa_pairs_cache", [])
    lines = ["### Reflection QA (`qa_pairs_cache`)"]
    shown = 0
    for entry in cache:
        for pair in entry.get("qa_pairs", []):
            lines.append(f"- Q: {pair.get('question', '')[:120]}")
            lines.append(f"  A: {pair.get('answer', '')[:140]}")
            shown += 1
            if shown >= 10:
                break
        if shown >= 10:
            break
    total = sum(len(e.get("qa_pairs", [])) for e in cache)
    lines.append(f"\n**{total}** pairs in file")
    return "\n".join(lines)


def load_samples() -> tuple[str, str]:
    docs = load_sample_corpus(DEFAULT_DATA_DIR)
    STATE.documents = docs
    return merge_corpus_texts(docs), "Loaded bundled samples."


def ingest_uploads(files: list[str] | None) -> tuple[str, str]:
    if not files:
        raise gr.Error("Upload at least one document.")
    docs = [load_document(Path(p)) for p in files]
    STATE.documents = docs
    return merge_corpus_texts(docs), f"Ingested {len(docs)} files."


def run_synthesis(
    use_cached: bool,
    progress: gr.Progress | None = None,  # noqa: ARG001 — Gradio injects a tracker when present
) -> tuple[str, str]:
    tracker = progress or gr.Progress()
    if demo_mode_enabled():
        docs = _documents_or_samples()
        pairs = build_demo_pairs(docs)
        demo_path = Path("/tmp/memo_demo_reflection.json")
        demo_path.write_text(
            json.dumps(
                {"qa_pairs_cache": [{"doc_id": "demo", "qa_pairs": [p.__dict__ for p in pairs]}]}
            ),
            encoding="utf-8",
        )
        STATE.reflection_json = demo_path
        return _preview_reflection(demo_path), "DEMO heuristic synthesis."

    if use_cached:
        STATE.reflection_json = CACHED_REFLECTION_PATH
        return _preview_reflection(CACHED_REFLECTION_PATH), f"Loaded {CACHED_REFLECTION_PATH.name}"

    docs = list(_documents_or_samples())
    tracker(0.1, desc="Official steps 1–5…")
    result = run_official_synthesis(docs, num_epochs=1)
    STATE.reflection_json = result.final_json_path
    return _preview_reflection(result.final_json_path), "Steps: " + ", ".join(
        result.steps_completed
    )


def run_train(
    progress: gr.Progress | None = None,  # noqa: ARG001 — Gradio injects a tracker when present
) -> str:
    tracker = progress or gr.Progress()
    reflection = STATE.reflection_json
    if reflection is None:
        raise gr.Error("Run synthesis first.")

    if demo_mode_enabled():
        mem = DemoMemory()
        mem.train(build_demo_pairs(_documents_or_samples()))
        STATE.memory = mem
        STATE.memory_adapter = DemoExecutiveAdapter(mem)
        return "DEMO memory ready."

    try:
        tracker(0.2, desc="LoRA SFT (Qwen2.5-1.5B-Instruct, paper smallest)…")
        trained = train_memory_lora(reflection)
        memory = HuggingFaceMemory(trained.merged_dir)
        memory.load()
        STATE.memory = memory
        STATE.memory_adapter = MemoryOpenAIAdapter(memory)
        return f"Merged checkpoint: {trained.merged_dir}"
    except Exception as exc:  # noqa: BLE001 — surface GPU/setup errors in UI
        return (
            f"Training failed: {exc}. "
            "Requires CUDA (~8GB+ for 1.5B LoRA) or set MEMO_TINY=1 for a CPU smoke attempt."
        )


def ask(question: str) -> tuple[str, str]:
    if not question.strip():
        raise gr.Error("Enter a question.")
    adapter = ensure_memory_adapter(STATE)

    if demo_mode_enabled():
        mem = ensure_demo_memory(STATE)
        return mem.answer(question), "### DEMO\nHeuristic answer."

    trace = run_official_protocol_sync(question.strip(), adapter)
    return trace.final_answer, trace.format_markdown()


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="MeMo Lab", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# MeMo Lab")
        gr.Markdown(_banner())

        corpus = gr.Textbox(label="Corpus (not used at Memory inference)", lines=8)
        corpus_status = gr.Textbox(label="Corpus status", interactive=False)
        uploads = gr.File(
            file_count="multiple", file_types=list(SUPPORTED_SUFFIXES), type="filepath"
        )

        with gr.Row():
            gr.Button("Load samples").click(load_samples, outputs=[corpus, corpus_status])
            gr.Button("Ingest uploads", variant="primary").click(
                ingest_uploads, inputs=uploads, outputs=[corpus, corpus_status]
            )

        use_cached = gr.Checkbox(label="Use official cached synthesis JSON", value=True)
        reflections = gr.Markdown("### Reflection QA")
        synth_status = gr.Textbox(label="Synthesis", interactive=False)
        gr.Button("Run synthesis", variant="primary").click(
            run_synthesis, inputs=use_cached, outputs=[reflections, synth_status]
        )

        train_status = gr.Textbox(label="Memory training", interactive=False)
        gr.Button("Train Memory (official LoRA)", variant="secondary").click(
            run_train, outputs=[train_status]
        )

        question = gr.Textbox(label="Question")
        answer = gr.Textbox(label="Final answer", lines=3)
        trace = gr.Markdown("### Protocol trace")
        gr.Button("Run structured inference", variant="primary").click(
            ask, inputs=question, outputs=[answer, trace]
        )

        demo.load(load_samples, outputs=[corpus, corpus_status])

    return demo


def main() -> None:
    build_ui().launch(server_name="0.0.0.0", server_port=7861, show_error=True)


if __name__ == "__main__":
    main()
