"""Unit tests for Pydantic contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from webxtract_lab.models import (
    CompareRequest,
    OutputFormat,
    SetupError,
    ValidationErrorPayload,
    WebxtractResult,
)


def test_compare_request_rejects_empty_html() -> None:
    with pytest.raises(ValidationError):
        CompareRequest(html="   ")


def test_compare_request_dedupes_formats() -> None:
    req = CompareRequest(
        html="<article>hi</article>",
        formats=[OutputFormat.TEXT, OutputFormat.TEXT, OutputFormat.MARKDOWN],
    )
    assert req.formats == [OutputFormat.TEXT, OutputFormat.MARKDOWN]


def test_setup_error_dump() -> None:
    err = SetupError(
        code="node_modules_missing",
        message="missing",
        host_instructions="run npm ci",
    )
    payload = err.model_dump_for_tool()
    assert payload["status"] == "setup_error"
    assert payload["code"] == "node_modules_missing"


def test_validation_error_dump() -> None:
    err = ValidationErrorPayload(message="bad url", field="url")
    assert err.model_dump_for_tool()["field"] == "url"


def test_webxtract_result_defaults() -> None:
    result = WebxtractResult(title="Hello")
    assert result.authors == []
    assert result.images == []
    assert result.body_text is None
