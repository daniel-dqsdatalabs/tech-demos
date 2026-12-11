"""Gradio UI for Gemma 270M Lab."""

from __future__ import annotations

import gradio as gr

from gemma_lab.classifier import DEFAULT_LORA, DemoGemmaClassifier, LoraConfig
from gemma_lab.pdf_extract import extract_text_from_pdf

classifier = DemoGemmaClassifier()
SAMPLE_MAP = {name: text for name, text in classifier.sample_choices()}


def load_sample(sample_name: str) -> str:
    """Load example text by label name."""
    return SAMPLE_MAP.get(sample_name, "")


def extract_pdf(pdf_file) -> str:
    """Extract text from uploaded PDF."""
    if pdf_file is None:
        return ""
    with open(pdf_file, "rb") as handle:
        content = handle.read()
    extracted = extract_text_from_pdf(content)
    return extracted or "Não foi possível extrair texto do PDF."


def run_classify(text: str) -> tuple[str, str, str]:
    """Classify pasted or uploaded text."""
    if not text.strip():
        raise gr.Error("Cole ou carregue um texto antes de classificar.")
    result = classifier.classify(text)
    if classifier.before_accuracy is None:
        classifier.before_accuracy = classifier.evaluate_accuracy()
    return (
        result.label_name,
        f"{result.confidence * 100:.1f}%",
        classifier.format_scores(result),
    )


def run_finetune(rank: int, epochs: int, learning_rate: float, batch_size: int, text: str):
    """Simulate LoRA fine-tune and optionally re-classify current text."""
    config = LoraConfig(
        rank=int(rank),
        epochs=int(epochs),
        learning_rate=float(learning_rate),
        batch_size=int(batch_size),
    )

    progress = gr.Progress()

    def callback(value: float) -> None:
        progress(value, desc="Simulando fine-tune LoRA…")

    classifier.simulate_finetune(config, progress_callback=callback)

    label = "—"
    confidence = "—"
    scores = "Execute *Classificar* após o fine-tune."
    if text.strip():
        result = classifier.classify(text)
        label = result.label_name
        confidence = f"{result.confidence * 100:.1f}%"
        scores = classifier.format_scores(result)

    return label, confidence, scores, classifier.format_metrics()


def reset_model() -> tuple[str, str, str, str]:
    """Reset demo classifier state."""
    classifier.reset()
    return "—", "—", "Aguardando classificação.", classifier.format_metrics()


def build_ui() -> gr.Blocks:
    """Build Gradio layout."""
    label_names = list(SAMPLE_MAP.keys())

    with gr.Blocks(title="Gemma 270M Lab", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Gemma 270M Lab
            Classificação de documentos **pt-BR** simulando fine-tune LoRA de
            [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m).
            """
        )
        gr.Markdown(
            """
            > **DEMO MODE** — Adaptador Python (scikit-learn TF-IDF + regressão logística).
            > Não executa treino real de Gemma (requer GPU e acesso ao modelo).
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                doc_text = gr.Textbox(
                    label="Texto do documento",
                    placeholder="Cole texto extraído de PDF ou escolha um exemplo…",
                    lines=14,
                )
                with gr.Row():
                    sample_dropdown = gr.Dropdown(
                        choices=label_names,
                        label="Exemplo por rótulo",
                    )
                    pdf_upload = gr.File(
                        label="Upload PDF",
                        file_types=[".pdf"],
                        type="filepath",
                    )
                classify_btn = gr.Button("Classificar", variant="primary")

            with gr.Column(scale=1):
                gr.Markdown("### Rótulos pt-BR")
                for label in classifier.labels:
                    gr.Markdown(f"- **{label.name}** ({len(label.keywords)} keywords)")

                gr.Markdown("### Config LoRA (simulada)")
                rank = gr.Slider(4, 64, value=DEFAULT_LORA.rank, step=4, label="Rank")
                epochs = gr.Slider(1, 10, value=DEFAULT_LORA.epochs, step=1, label="Épocas")
                learning_rate = gr.Slider(
                    0.01, 0.2, value=DEFAULT_LORA.learning_rate, step=0.01, label="Learning rate"
                )
                batch_size = gr.Slider(
                    1, 16, value=DEFAULT_LORA.batch_size, step=1, label="Batch size"
                )
                finetune_btn = gr.Button("Simular fine-tune", variant="secondary")
                reset_btn = gr.Button("Resetar modelo")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Classificação")
                predicted_label = gr.Textbox(label="Rótulo previsto", value="—")
                confidence = gr.Textbox(label="Confiança", value="—")
                score_table = gr.Textbox(
                    label="Scores por rótulo", lines=8, value="Aguardando classificação."
                )
            with gr.Column():
                gr.Markdown("### Métricas de fine-tune")
                metrics = gr.Markdown(classifier.format_metrics())

        sample_dropdown.change(load_sample, inputs=sample_dropdown, outputs=doc_text)
        pdf_upload.change(extract_pdf, inputs=pdf_upload, outputs=doc_text)
        classify_btn.click(
            run_classify,
            inputs=doc_text,
            outputs=[predicted_label, confidence, score_table],
        )
        finetune_btn.click(
            run_finetune,
            inputs=[rank, epochs, learning_rate, batch_size, doc_text],
            outputs=[predicted_label, confidence, score_table, metrics],
        )
        reset_btn.click(
            reset_model,
            outputs=[predicted_label, confidence, score_table, metrics],
        )

    return demo


def main() -> None:
    """Launch Gradio app."""
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, show_error=True)


if __name__ == "__main__":
    main()
