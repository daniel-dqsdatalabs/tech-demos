"""Gradio UI for MeMo lab."""

from __future__ import annotations

from pathlib import Path

import gradio as gr

from memo_lab.config import DEFAULT_CHECKPOINT_DIR, DEFAULT_DATA_DIR, demo_mode_enabled
from memo_lab.documents import (
    SUPPORTED_SUFFIXES,
    load_document,
    load_sample_corpus,
    merge_corpus_texts,
)
from memo_lab.executive import MeMoExecutive
from memo_lab.memory import MemoryModel, MemoryTrainConfig
from memo_lab.synthesis import ReflectionPair, build_reflection_dataset

STATE = {
    "documents": [],
    "reflection_pairs": [],
    "memory": MemoryModel(),
    "executive": MeMoExecutive(MemoryModel()),
}


def _mode_banner() -> str:
    if demo_mode_enabled():
        return (
            "> **DEMO MODE** (`MEMO_DEMO_MODE=1`) — Memory uses an internalized reflection table, "
            "not full `distilgpt2` SFT. Set `MEMO_DEMO_MODE=0` for real (slow) CPU transformer training."
        )
    return (
        "> **REAL SFT MODE** — Training `distilgpt2` on reflection QA (CPU, few steps). "
        "Executive (`flan-t5-small`) stays frozen."
    )


def load_samples() -> tuple[str, str, str]:
    docs = load_sample_corpus(DEFAULT_DATA_DIR)
    STATE["documents"] = docs
    pairs = build_reflection_dataset(docs)
    STATE["reflection_pairs"] = pairs
    preview = _format_pairs_preview(pairs)
    corpus = merge_corpus_texts(docs)
    status = f"Loaded {len(docs)} sample documents → {len(pairs)} reflection QA pairs."
    return corpus, preview, status


def _format_pairs_preview(pairs: list[ReflectionPair], limit: int = 12) -> str:
    lines = ["### Reflection QA preview"]
    for pair in pairs[:limit]:
        lines.append(f"- **{pair.kind}** Q: {pair.question[:140]}…")
        lines.append(f"  A: {pair.answer[:160]}…")
    if len(pairs) > limit:
        lines.append(f"\n… and {len(pairs) - limit} more pairs")
    if len(pairs) == 0:
        lines.append("Load documents to synthesize.")
    return "\n".join(lines)


def ingest_uploads(files: list[str] | None) -> tuple[str, str, str]:
    if not files:
        raise gr.Error("Upload at least one .txt, .md, or .pdf file.")

    docs = []
    for file_path in files:
        path = Path(file_path)
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise gr.Error(f"Unsupported type: {path.name}")
        docs.append(load_document(path))

    STATE["documents"] = docs
    pairs = build_reflection_dataset(docs)
    STATE["reflection_pairs"] = pairs
    corpus = merge_corpus_texts(docs)
    return corpus, _format_pairs_preview(pairs), f"Ingested {len(docs)} files → {len(pairs)} reflection pairs."


def train_memory(
    epochs: float,
    max_steps: int,
    learning_rate: float,
    batch_size: int,
    use_demo: bool,
    progress=gr.Progress(),
) -> tuple[str, str]:
    pairs = STATE["reflection_pairs"]
    if not pairs:
        raise gr.Error("Load documents or samples and synthesize reflections first.")

    progress(0.1, desc="Initializing Memory model…")
    memory = MemoryModel(demo_mode=use_demo)
    config = MemoryTrainConfig(
        epochs=float(epochs),
        max_steps=int(max_steps),
        learning_rate=float(learning_rate),
        batch_size=int(batch_size),
    )

    def callback(value: float) -> None:
        progress(0.1 + 0.8 * value, desc="Training Memory model (SFT)…")

    if use_demo:
        memory.train(pairs, config)
        callback(1.0)
    else:
        memory.train(pairs, config)
        callback(1.0)

    checkpoint = DEFAULT_CHECKPOINT_DIR
    checkpoint.mkdir(parents=True, exist_ok=True)
    if use_demo:
        memory.save(checkpoint / "demo_bundle")
    else:
        memory.save(checkpoint / "transformer_bundle")

    executive = MeMoExecutive(memory)
    STATE["memory"] = memory
    STATE["executive"] = executive

    mode = "DEMO parametric memory" if use_demo else "distilgpt2 SFT memory"
    return (
        f"Trained **{mode}** on {len(pairs)} reflection pairs.",
        f"Checkpoint saved under `{checkpoint}`.",
    )


def load_memory_checkpoint(use_demo: bool) -> str:
    checkpoint = DEFAULT_CHECKPOINT_DIR
    bundle = checkpoint / ("demo_bundle" if use_demo else "transformer_bundle")
    if use_demo:
        target = bundle / "demo_memory.json"
        if not target.exists():
            raise gr.Error(f"No demo checkpoint at {target}")
    elif not bundle.exists():
        raise gr.Error(f"No transformer checkpoint at {bundle}")

    memory = MemoryModel(demo_mode=use_demo)
    memory.load(bundle)

    STATE["memory"] = memory
    STATE["executive"] = MeMoExecutive(memory)
    return f"Loaded Memory model from `{bundle}`."


def ask_question(question: str) -> tuple[str, str]:
    if not question.strip():
        raise gr.Error("Enter a question.")
    if not STATE["memory"].trained:
        raise gr.Error("Train or load the Memory model first.")

    trace = STATE["executive"].answer(question.strip())
    return trace.final_answer, trace.format_markdown()


def build_ui() -> gr.Blocks:
    demo_flag = demo_mode_enabled()

    with gr.Blocks(title="MeMo Lab", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # MeMo Lab — Memory as a Model
            Encode documents into a **Memory model** (weights). A **frozen Executive** queries it —
            **no vector DB, no chunk retrieval** ([paper](https://arxiv.org/abs/2605.15156)).
            """
        )
        gr.Markdown(_mode_banner())

        with gr.Row():
            with gr.Column(scale=2):
                corpus_view = gr.Textbox(
                    label="Corpus (display only — not sent to Memory at inference)",
                    lines=10,
                )
                uploads = gr.File(
                    label="Upload documents",
                    file_count="multiple",
                    file_types=list(SUPPORTED_SUFFIXES),
                    type="filepath",
                )
                btn_samples = gr.Button("Load bundled samples", variant="secondary")
                btn_ingest = gr.Button("Ingest uploads", variant="primary")
                status = gr.Textbox(label="Status", interactive=False)

            with gr.Column(scale=2):
                reflections = gr.Markdown("### Reflection QA preview\nLoad documents to synthesize.")
                gr.Markdown("### Memory training (MeMo §4.2)")
                use_demo = gr.Checkbox(
                    label="Use DEMO parametric Memory (fast CPU)",
                    value=demo_flag,
                )
                epochs = gr.Slider(1, 3, value=1, step=0.5, label="Epochs")
                max_steps = gr.Slider(20, 200, value=60, step=10, label="Max steps (real SFT)")
                learning_rate = gr.Slider(1e-5, 1e-4, value=5e-5, label="Learning rate")
                batch_size = gr.Slider(1, 4, value=2, step=1, label="Batch size")
                btn_train = gr.Button("Train / refresh Memory model", variant="primary")
                btn_load = gr.Button("Load saved checkpoint")
                train_status = gr.Markdown("")

        gr.Markdown("### Ask a question (structured multi-turn inference)")
        question = gr.Textbox(
            label="User query",
            placeholder="e.g. What does the architecture review forbid?",
            lines=2,
        )
        btn_ask = gr.Button("Run MeMo inference", variant="primary")
        final_answer = gr.Textbox(label="Final answer (frozen Executive)", lines=4)
        trace = gr.Markdown("### Protocol trace\nTrain memory first.")

        btn_samples.click(load_samples, outputs=[corpus_view, reflections, status])
        btn_ingest.click(ingest_uploads, inputs=uploads, outputs=[corpus_view, reflections, status])
        btn_train.click(
            train_memory,
            inputs=[epochs, max_steps, learning_rate, batch_size, use_demo],
            outputs=[train_status, status],
        )
        btn_load.click(load_memory_checkpoint, inputs=use_demo, outputs=status)
        btn_ask.click(ask_question, inputs=question, outputs=[final_answer, trace])

        demo.load(load_samples, outputs=[corpus_view, reflections, status])

    return demo


def main() -> None:
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7861, show_error=True)


if __name__ == "__main__":
    main()