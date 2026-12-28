"""Service-layer validation and orchestration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from webxtract_lab.config import Settings
from webxtract_lab.models import OutputFormat, SetupError, ValidationErrorPayload
from webxtract_lab.service import compare_html, parse_formats


def test_parse_formats_default() -> None:
    assert parse_formats(None) == list(OutputFormat)


def test_parse_formats_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unsupported format"):
        parse_formats(["text", "pdf"])


def test_compare_html_empty_returns_validation() -> None:
    outcome = compare_html("   ")
    assert isinstance(outcome, ValidationErrorPayload)


def test_compare_html_setup_error_when_modules_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = tmp_path / "node_runner"
    runner.mkdir()
    (runner / "extract.mjs").write_text("// stub\n", encoding="utf-8")
    settings = Settings(node_runner_dir=runner)
    outcome = compare_html("<html><body><p>hi</p></body></html>", settings=settings)
    assert isinstance(outcome, SetupError)
    assert outcome.code == "node_modules_missing"
