"""Gradio UI — real webxtract (Node) vs real trafilatura comparison."""

from __future__ import annotations

import json

import gradio as gr

from webxtract_lab.config import get_settings
from webxtract_lab.fixtures import fixture_choices, load_fixture
from webxtract_lab.models import (
    CompareResult,
    EngineOutcome,
    OutputFormat,
    SetupError,
    ValidationErrorPayload,
)
from webxtract_lab.node_bridge import check_node_setup
from webxtract_lab.service import compare_fixture, compare_html, compare_url, parse_formats

BANNER = (
    "**Real execution only** — this UI calls the npm `webxtract` package via Node.js "
    "and the Python `trafilatura` library on the same HTML. "
    "No simulation, no fake metrics."
)


def _setup_banner() -> str:
    setup = check_node_setup()
    if setup is None:
        return BANNER + "\n\n> Node runner: **ready**"
    return (
        BANNER
        + f"\n\n> **SETUP REQUIRED** (`{setup.code}`): {setup.message}\n>\n"
        + f"> {setup.host_instructions}"
    )


def _format_engine_markdown(outcome: EngineOutcome) -> str:
    if outcome.status.value != "ok":
        return (
            f"**Status:** `{outcome.status.value}`\n\n"
            f"**Error:** `{outcome.error_code}` — {outcome.error_message}\n\n"
            f"**Latency:** {outcome.latency_ms} ms"
        )

    if outcome.engine == "webxtract" and outcome.webxtract is not None:
        wx = outcome.webxtract
        authors = ", ".join(wx.authors) if wx.authors else "—"
        lines = [
            f"**Latency (wall):** {outcome.latency_ms} ms",
            f"**webxtract parseTime:** {wx.parse_time_ms} ms",
            f"**modelVersion:** `{wx.model_version}`",
            f"**isArticle:** `{wx.is_article}` (conf {wx.is_article_confidence})",
            f"**title:** {wx.title or '—'} (conf {wx.title_confidence})",
            f"**authors:** {authors}",
            f"**publishedAt:** {wx.published_at or '—'} (raw: {wx.published_at_raw or '—'})",
            f"**language / site:** {wx.language or '—'} / {wx.site or '—'}",
            f"**wordCount:** {wx.word_count}",
            f"**extractorType:** {wx.extractor_type or '—'}",
            f"**images:** {len(wx.images)} · **codeBlocks:** {len(wx.code_blocks)} · "
            f"**footnotes:** {len(wx.footnotes)}",
            "",
            "### Body text",
            wx.body_text or "_(empty)_",
            "",
            "### Markdown",
            wx.markdown or "_(not requested / empty)_",
        ]
        return "\n".join(lines)

    if outcome.engine == "trafilatura" and outcome.trafilatura is not None:
        tf = outcome.trafilatura
        lines = [
            f"**Latency (wall):** {outcome.latency_ms} ms",
            f"**title:** {tf.title or '—'}",
            f"**author:** {tf.author or '—'}",
            f"**date:** {tf.date or '—'}",
            f"**language / sitename:** {tf.language or '—'} / {tf.sitename or '—'}",
            f"**word_count:** {tf.word_count}",
            "",
            "### Body text",
            tf.body_text or "_(empty)_",
        ]
        return "\n".join(lines)

    return f"**Status:** `{outcome.status.value}` — no payload"


def _summary_table(result: CompareResult) -> str:
    wx = result.webxtract
    tf = result.trafilatura
    wx_title = wx.webxtract.title if wx.webxtract else "—"
    tf_title = tf.trafilatura.title if tf.trafilatura else "—"
    wx_words = wx.webxtract.word_count if wx.webxtract else "—"
    tf_words = tf.trafilatura.word_count if tf.trafilatura else "—"
    return "\n".join(
        [
            "| | webxtract | trafilatura |",
            "|---|---|---|",
            f"| status | `{wx.status.value}` | `{tf.status.value}` |",
            f"| latency_ms | **{wx.latency_ms}** | **{tf.latency_ms}** |",
            f"| title | {wx_title} | {tf_title} |",
            f"| words | {wx_words} | {tf_words} |",
            f"| source | `{result.source}` | html_bytes={result.html_bytes} |",
            f"| url | {result.url or '—'} | fixture={result.fixture_id or '—'} |",
        ]
    )


def _outcome_to_ui(
    outcome: CompareResult | SetupError | ValidationErrorPayload,
) -> tuple[str, str, str, str]:
    if isinstance(outcome, SetupError):
        msg = (
            f"### Setup error (`{outcome.code}`)\n\n"
            f"{outcome.message}\n\n{outcome.host_instructions}"
        )
        return msg, msg, msg, json.dumps(outcome.model_dump_for_tool(), indent=2)
    if isinstance(outcome, ValidationErrorPayload):
        msg = f"### Validation error\n\n{outcome.message}"
        return msg, msg, msg, json.dumps(outcome.model_dump_for_tool(), indent=2)

    return (
        _summary_table(outcome),
        _format_engine_markdown(outcome.webxtract),
        _format_engine_markdown(outcome.trafilatura),
        json.dumps(outcome.model_dump_for_tool(), indent=2, ensure_ascii=False),
    )


def load_sample(fixture_id: str) -> tuple[str, str]:
    """Load bundled sample HTML into the paste box."""
    if not fixture_id:
        raise gr.Error("Pick a sample HTML fixture first.")
    try:
        meta, html = load_fixture(fixture_id)
    except (FileNotFoundError, ValueError) as exc:
        raise gr.Error(str(exc)) from exc
    return html, f"Loaded sample HTML input: {meta.label}"


def run_extraction(
    html: str,
    url: str,
    fixture_id: str,
    formats: list[str],
    mode: str,
) -> tuple[str, str, str, str]:
    """Dispatch to real extractors based on UI mode."""
    try:
        parsed_formats = parse_formats(formats or ["text", "markdown", "html"])
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    outcome: CompareResult | SetupError | ValidationErrorPayload
    if mode == "Fetch live URL":
        if not url.strip():
            raise gr.Error("Enter a live article URL.")
        outcome = compare_url(url.strip(), formats=parsed_formats)
    elif mode == "Bundled sample HTML":
        if not fixture_id:
            raise gr.Error("Pick a bundled sample HTML fixture.")
        outcome = compare_fixture(fixture_id, formats=parsed_formats)
    else:
        if not html.strip():
            raise gr.Error("Paste HTML or load a sample fixture first.")
        outcome = compare_html(
            html,
            url=url.strip() or None,
            formats=parsed_formats,
            source="paste",
        )
    return _outcome_to_ui(outcome)


def build_ui() -> gr.Blocks:
    """Build the Gradio layout."""
    choices = fixture_choices()
    fixture_labels = [label for label, _fid in choices]
    label_to_id = {label: fid for label, fid in choices}
    default_label = fixture_labels[0] if fixture_labels else None

    with gr.Blocks(title="webxtract vs trafilatura") as demo:
        gr.Markdown("# webxtract article extractor")
        gr.Markdown(_setup_banner())
        gr.Markdown(
            "Paste messy HTML, pick a **sample HTML input** (executed live), "
            "or fetch a public URL. Both engines run on the exact same HTML."
        )

        with gr.Row():
            mode = gr.Radio(
                choices=["Paste HTML", "Bundled sample HTML", "Fetch live URL"],
                value="Bundled sample HTML",
                label="Input mode",
            )
            formats = gr.CheckboxGroup(
                choices=[fmt.value for fmt in OutputFormat],
                value=[fmt.value for fmt in OutputFormat],
                label="webxtract formats",
            )

        fixture = gr.Dropdown(
            choices=fixture_labels,
            value=default_label,
            label="Sample HTML fixture (input only — always run through real engines)",
        )
        url = gr.Textbox(
            label="Article URL (for live fetch, or as a metadata hint for pasted HTML)",
            placeholder="https://example.com/article",
        )
        html = gr.Textbox(
            label="Raw HTML",
            lines=14,
            placeholder="Paste article HTML here…",
        )
        status = gr.Markdown()

        with gr.Row():
            load_btn = gr.Button("Load sample HTML into editor")
            run_btn = gr.Button("Extract (real engines)", variant="primary")

        summary = gr.Markdown(label="Comparison summary")
        with gr.Row():
            wx_out = gr.Markdown(label="webxtract")
            tf_out = gr.Markdown(label="trafilatura")
        raw_json = gr.Code(label="Raw JSON result", language="json")

        def _resolve_fixture(label: str) -> str:
            return label_to_id.get(label, "")

        def on_load(label: str) -> tuple[str, str]:
            return load_sample(_resolve_fixture(label))

        def on_run(
            html_value: str,
            url_value: str,
            fixture_label: str,
            formats_value: list[str],
            mode_value: str,
        ) -> tuple[str, str, str, str]:
            return run_extraction(
                html_value,
                url_value,
                _resolve_fixture(fixture_label),
                formats_value,
                mode_value,
            )

        load_btn.click(on_load, inputs=[fixture], outputs=[html, status])
        run_btn.click(
            on_run,
            inputs=[html, url, fixture, formats, mode],
            outputs=[summary, wx_out, tf_out, raw_json],
        )

        # Preload first fixture HTML for immediate one-click extract.
        if default_label:
            try:
                _meta, initial_html = load_fixture(_resolve_fixture(default_label))
                html.value = initial_html
            except (FileNotFoundError, ValueError):
                pass

    return demo


def main() -> None:
    """Launch Gradio on the configured host/port."""
    settings = get_settings()
    demo = build_ui()
    demo.launch(
        server_name=settings.gradio_host,
        server_port=settings.gradio_port,
        show_error=True,
    )


if __name__ == "__main__":
    main()
