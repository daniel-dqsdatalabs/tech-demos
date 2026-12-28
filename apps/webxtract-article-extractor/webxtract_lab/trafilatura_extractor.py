"""Real Python ``trafilatura`` extraction on the same HTML input."""

from __future__ import annotations

import logging
import time
from typing import Any

import trafilatura
from trafilatura import bare_extraction

from webxtract_lab.models import EngineOutcome, EngineStatus, TrafilaturaResult

logger = logging.getLogger(__name__)


def _word_count(text: str | None) -> int:
    if not text:
        return 0
    return len(text.split())


def _coerce_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _json_safe(value: object) -> Any:
    """Convert trafilatura/lxml values into JSON-serializable data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    text_method = getattr(value, "text_content", None)
    if callable(text_method):
        try:
            return str(text_method())
        except (TypeError, ValueError, AttributeError):
            return str(value)
    return str(value)


def _document_to_dict(document: object) -> dict[str, Any]:
    """Normalize trafilatura bare_extraction output to a plain dict."""
    if document is None:
        return {}
    if isinstance(document, dict):
        return {str(key): _json_safe(item) for key, item in document.items()}
    as_dict = getattr(document, "as_dict", None)
    if callable(as_dict):
        data = as_dict()
        if isinstance(data, dict):
            return {str(key): _json_safe(item) for key, item in data.items()}
    result: dict[str, Any] = {}
    for key in (
        "title",
        "author",
        "date",
        "text",
        "raw_text",
        "language",
        "sitename",
        "hostname",
        "url",
        "description",
        "categories",
        "tags",
    ):
        if hasattr(document, key):
            result[key] = _json_safe(getattr(document, key))
    return result


def run_trafilatura(html: str, *, url: str | None = None) -> EngineOutcome:
    """
    Run the real ``trafilatura`` library on ``html``.

    Measures wall-clock latency around the extraction call only.
    """
    if not html or not html.strip():
        return EngineOutcome(
            engine="trafilatura",
            status=EngineStatus.ERROR,
            latency_ms=0.0,
            error_code="invalid_html",
            error_message="html must be nonempty",
        )

    started = time.perf_counter()
    try:
        document = bare_extraction(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            include_images=False,
            include_links=False,
            favor_precision=True,
        )
        # Fallback path for older/newer trafilatura variants that prefer extract().
        if document is None:
            text = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
            )
            meta = trafilatura.extract_metadata(html, default_url=url)
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            title = _coerce_str(getattr(meta, "title", None) if meta else None)
            author = _coerce_str(getattr(meta, "author", None) if meta else None)
            date = _coerce_str(getattr(meta, "date", None) if meta else None)
            language = _coerce_str(getattr(meta, "language", None) if meta else None)
            sitename = _coerce_str(getattr(meta, "sitename", None) if meta else None)
            body = _coerce_str(text)
            meta_raw: dict[str, Any] | None = None
            if meta is not None:
                meta_raw = {
                    "title": _json_safe(getattr(meta, "title", None)),
                    "author": _json_safe(getattr(meta, "author", None)),
                    "date": _json_safe(getattr(meta, "date", None)),
                    "language": _json_safe(getattr(meta, "language", None)),
                    "sitename": _json_safe(getattr(meta, "sitename", None)),
                    "url": _json_safe(getattr(meta, "url", None)),
                }
            result = TrafilaturaResult(
                title=title,
                author=author,
                date=date,
                body_text=body,
                word_count=_word_count(body),
                language=language,
                sitename=sitename,
                raw={"text": text, "metadata": meta_raw},
            )
            return EngineOutcome(
                engine="trafilatura",
                status=EngineStatus.OK,
                latency_ms=latency_ms,
                trafilatura=result,
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        data = _document_to_dict(document)
        body = _coerce_str(data.get("text") or data.get("raw_text"))
        result = TrafilaturaResult(
            title=_coerce_str(data.get("title")),
            author=_coerce_str(data.get("author")),
            date=_coerce_str(data.get("date")),
            body_text=body,
            word_count=_word_count(body),
            language=_coerce_str(data.get("language")),
            sitename=_coerce_str(data.get("sitename") or data.get("hostname")),
            raw=data,
        )
        return EngineOutcome(
            engine="trafilatura",
            status=EngineStatus.OK,
            latency_ms=latency_ms,
            trafilatura=result,
        )
    except (TypeError, ValueError, AttributeError, RuntimeError, OSError) as exc:
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        logger.exception("trafilatura extraction failed")
        return EngineOutcome(
            engine="trafilatura",
            status=EngineStatus.ERROR,
            latency_ms=latency_ms,
            error_code="trafilatura_error",
            error_message=str(exc),
        )
