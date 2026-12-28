"""Orchestration: real webxtract + real trafilatura on the same HTML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from webxtract_lab.config import Settings, get_settings
from webxtract_lab.fetch import FetchError, fetch_html, validate_url
from webxtract_lab.fixtures import load_fixture
from webxtract_lab.models import (
    CompareRequest,
    CompareResult,
    EngineOutcome,
    EngineStatus,
    OutputFormat,
    SetupError,
    ValidationErrorPayload,
)
from webxtract_lab.node_bridge import NodeBridgeError, check_node_setup, run_webxtract
from webxtract_lab.trafilatura_extractor import run_trafilatura

SourceKind = Literal["paste", "url", "fixture", "file"]


def parse_formats(raw: list[str] | tuple[str, ...] | None) -> list[OutputFormat]:
    """Parse format names into enums; raises ValueError on unknowns."""
    if raw is None:
        return list(OutputFormat)
    if not raw:
        raise ValueError("formats must be nonempty")
    parsed: list[OutputFormat] = []
    seen: set[OutputFormat] = set()
    for item in raw:
        try:
            fmt = OutputFormat(item)
        except ValueError as exc:
            raise ValueError(f"unsupported format: {item!r}") from exc
        if fmt not in seen:
            seen.add(fmt)
            parsed.append(fmt)
    return parsed


def compare_html(
    html: str,
    *,
    url: str | None = None,
    formats: list[OutputFormat] | None = None,
    source: SourceKind = "paste",
    fixture_id: str | None = None,
    settings: Settings | None = None,
) -> CompareResult | SetupError | ValidationErrorPayload:
    """
    Run both real extractors on ``html``.

    Returns structured setup/validation payloads instead of inventing results.
    """
    cfg = settings or get_settings()
    try:
        request = CompareRequest(
            html=html,
            url=url,
            formats=formats or list(OutputFormat),
            source=source,
            fixture_id=fixture_id,
        )
    except ValidationError as exc:
        return ValidationErrorPayload(message=str(exc), field="request")

    setup = check_node_setup(cfg)
    if setup is not None:
        return setup

    try:
        webxtract_outcome = run_webxtract(
            request.html,
            url=request.url,
            formats=request.formats,
            settings=cfg,
        )
    except NodeBridgeError as exc:
        if exc.setup:
            return SetupError(
                code=exc.code,
                message=exc.message,
                host_instructions=exc.host_instructions
                or "Install Node.js 20+ and run `npm ci` in node_runner/.",
            )
        webxtract_outcome = EngineOutcome(
            engine="webxtract",
            status=EngineStatus.ERROR,
            latency_ms=exc.latency_ms,
            error_code=exc.code,
            error_message=exc.message,
        )

    trafilatura_outcome = run_trafilatura(request.html, url=request.url)

    return CompareResult(
        source=request.source,
        url=request.url,
        fixture_id=request.fixture_id,
        formats=request.formats,
        html_bytes=len(request.html.encode("utf-8")),
        webxtract=webxtract_outcome,
        trafilatura=trafilatura_outcome,
    )


def compare_fixture(
    fixture_id: str,
    *,
    formats: list[OutputFormat] | None = None,
    settings: Settings | None = None,
) -> CompareResult | SetupError | ValidationErrorPayload:
    """Load a bundled fixture and run both real extractors."""
    cfg = settings or get_settings()
    try:
        _meta, html = load_fixture(fixture_id, cfg)
    except (FileNotFoundError, ValueError) as exc:
        return ValidationErrorPayload(message=str(exc), field="fixture_id")
    return compare_html(
        html,
        formats=formats,
        source="fixture",
        fixture_id=fixture_id,
        settings=cfg,
    )


def compare_url(
    url: str,
    *,
    formats: list[OutputFormat] | None = None,
    settings: Settings | None = None,
) -> CompareResult | SetupError | ValidationErrorPayload:
    """Fetch a live URL and run both real extractors on the response HTML."""
    cfg = settings or get_settings()
    try:
        validate_url(url)
        final_url, html = fetch_html(url, cfg)
    except FetchError as exc:
        return ValidationErrorPayload(message=f"{exc.code}: {exc.message}", field="url")
    return compare_html(
        html,
        url=final_url,
        formats=formats,
        source="url",
        settings=cfg,
    )


def compare_html_file(
    path: Path,
    *,
    url: str | None = None,
    formats: list[OutputFormat] | None = None,
    settings: Settings | None = None,
) -> CompareResult | SetupError | ValidationErrorPayload:
    """Read an HTML file and run both real extractors."""
    cfg = settings or get_settings()
    try:
        html = path.read_text(encoding="utf-8")
    except OSError as exc:
        return ValidationErrorPayload(message=str(exc), field="html_file")
    return compare_html(
        html,
        url=url,
        formats=formats,
        source="file",
        settings=cfg,
    )
