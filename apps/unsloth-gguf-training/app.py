"""Gradio UI for Unsloth GGUF training lab (port 7862)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr

from unsloth_gguf_lab.config import (
    DEFAULT_QWEN4_QUANT,
    LORA_QUANT_CHOICES,
    PRESET_CHOICES,
    PRESET_QWEN4,
    QWEN4_QUANT_CHOICES,
    LabSettings,
    settings_from_env,
)
from unsloth_gguf_lab.eval_runner import run_eval
from unsloth_gguf_lab.export_module import run_export
from unsloth_gguf_lab.hardware import detect_hardware
from unsloth_gguf_lab.presets import get_preset
from unsloth_gguf_lab.train import run_training

APP_ROOT = Path(__file__).resolve().parent


def _hw_banner() -> str:
    hw = detect_hardware()
    return json.dumps(hw.__dict__, indent=2)


def _run_train(
    preset_key: str,
    qwen4_quant: str,
    model_name: str,
    gguf_file: str,
    offload_layers: str,
    train_steps: int,
    export_quant: str,
    dry_run: bool,
) -> tuple[str, str]:
    settings = LabSettings(
        preset=preset_key,
        qwen4_quant=qwen4_quant,
        model_name=model_name,
        gguf_file=gguf_file,
        offload_layers=offload_layers,
        train_steps=train_steps,
        export_quantization=export_quant,
        dry_run=dry_run,
    )
    loss_lines: list[str] = []

    def progress(frac: float, msg: str) -> None:
        loss_lines.append(f"[{frac:.0%}] {msg}")

    result = run_training(settings, progress_cb=progress)
    history = result.get("loss_history") or []
    for point in history:
        loss_lines.append(f"step {point.get('step')}: loss={point.get('loss')}")
    status = result.get("message") or f"mode={result.get('mode')} phase={result.get('phase')}"
    loss_lines.append(status)
    return status, "\n".join(loss_lines) or "(no loss logged — dry-run or zero steps)"


def _preset_info(preset_key: str, qwen4_quant: str) -> str:
    preset = get_preset(preset_key, qwen4_quant)
    return (
        f"**{preset.label}** — dataset `data/{preset.default_dataset_name}` "
        f"({preset.dataset_format.value}), LoRA targets `{', '.join(preset.target_modules)}`, "
        f"batch {preset.per_device_train_batch_size} × accum {preset.gradient_accumulation_steps}, "
        f"optim `{preset.optim}`. [Guide]({preset.guide_url})"
    )


def _on_preset_change(preset_key: str, qwen4_quant: str) -> tuple[dict, dict, dict, dict, str]:
    preset = get_preset(preset_key, qwen4_quant)
    return (
        gr.update(value=preset.model_name),
        gr.update(value=preset.gguf_file),
        gr.update(value=preset.train_steps),
        gr.update(visible=preset_key == PRESET_QWEN4),
        _preset_info(preset_key, qwen4_quant),
    )


def _run_export(dry_run: bool) -> str:
    settings = settings_from_env()
    settings = settings.model_copy(update={"dry_run": dry_run})
    return json.dumps(run_export(settings), indent=2)


def _run_eval(dry_run: bool) -> str:
    settings = settings_from_env()
    settings = settings.model_copy(update={"dry_run": dry_run})
    report = run_eval(settings)
    if report.get("rows"):
        lines = ["| prompt | before | after | ref |", "|---|---|---|---|"]
        for row in report["rows"]:
            lines.append(
                f"| {row['prompt'][:40]}… | {row['before'][:30]} | {row['after'][:30]} | {row['reference'][:30]} |"
            )
        metrics = f"before EM={report.get('before', {}).get('exact_match_rate')} after EM={report.get('after', {}).get('exact_match_rate')}"
        return json.dumps(report, indent=2) + "\n\n" + metrics + "\n" + "\n".join(lines)
    return json.dumps(report, indent=2)


def build_ui() -> gr.Blocks:
    hw = detect_hardware()
    title = "Unsloth GGUF Training Lab"
    if hw.mode == "dry_run":
        title += " — DRY RUN (no CUDA)"

    with gr.Blocks(title=title) as demo:
        gr.Markdown(
            f"# {title}\n"
            "Fine-tune **packed GGUF** with Unsloth (`gguf_packed=True`), export LoRA GGUF, "
            "compare answers. Guides: "
            "[GGUF training](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training) · "
            "[Qwen4 fine-tuning](https://unsloth.ai/docs/models/qwen4/train) "
            "(35B-A3B on 8 GB VRAM, attention + GDN LoRA, experts frozen)."
        )
        gr.Textbox(label="Hardware", value=_hw_banner(), lines=6, interactive=False)

        with gr.Row():
            preset_dd = gr.Dropdown(
                list(PRESET_CHOICES),
                value=LabSettings().preset,
                label="Model preset",
            )
            qwen4_quant_dd = gr.Dropdown(
                list(QWEN4_QUANT_CHOICES),
                value=DEFAULT_QWEN4_QUANT,
                label="Qwen4 GGUF quant",
                visible=False,
            )
        preset_info = gr.Markdown(_preset_info(LabSettings().preset, DEFAULT_QWEN4_QUANT))
        with gr.Row():
            model_name = gr.Textbox(value=LabSettings().model_name, label="model_name (HF repo)")
            gguf_file = gr.Textbox(value=LabSettings().gguf_file, label="gguf_file")
        with gr.Row():
            offload = gr.Textbox(value="auto", label='offload_layers ("auto" or int)')
            steps = gr.Slider(1, 200, value=40, step=1, label="train_steps")
            quant = gr.Dropdown(
                list(LORA_QUANT_CHOICES), value="q8_0", label="export quantization_method"
            )
        dry = gr.Checkbox(value=hw.mode == "dry_run", label="Force dry-run")

        preset_outputs = [model_name, gguf_file, steps, qwen4_quant_dd, preset_info]
        preset_dd.change(
            _on_preset_change,
            inputs=[preset_dd, qwen4_quant_dd],
            outputs=preset_outputs,
        )
        qwen4_quant_dd.change(
            _on_preset_change,
            inputs=[preset_dd, qwen4_quant_dd],
            outputs=preset_outputs,
        )

        train_status = gr.Textbox(label="Train status", lines=2)
        loss_log = gr.Textbox(label="Training log / loss", lines=12)

        train_btn = gr.Button("Train")
        train_btn.click(
            _run_train,
            inputs=[preset_dd, qwen4_quant_dd, model_name, gguf_file, offload, steps, quant, dry],
            outputs=[train_status, loss_log],
        )

        export_out = gr.Textbox(label="Export result", lines=8)
        gr.Button("Export LoRA GGUF").click(_run_export, inputs=[dry], outputs=[export_out])

        eval_out = gr.Textbox(label="Eval / before-after", lines=16)
        gr.Button("Run eval").click(_run_eval, inputs=[dry], outputs=[eval_out])

    return demo


def main() -> None:
    port = int(os.environ.get("UNSLOTH_GGUF_UI_PORT", "7862"))
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=port, show_error=True)


if __name__ == "__main__":
    main()
