"""End-to-end tests that invoke real webxtract (Node) and trafilatura."""

from __future__ import annotations

import json

import pytest

from webxtract_lab.cli import main
from webxtract_lab.config import APP_ROOT, get_settings
from webxtract_lab.fixtures import load_fixture
from webxtract_lab.models import CompareResult, EngineStatus, SetupError, ValidationErrorPayload
from webxtract_lab.node_bridge import check_node_setup, run_webxtract
from webxtract_lab.service import compare_fixture, compare_html


def _require_compare(
    outcome: CompareResult | SetupError | ValidationErrorPayload,
) -> CompareResult:
    assert isinstance(outcome, CompareResult), outcome
    return outcome


@pytest.fixture(scope="module", autouse=True)
def _require_webxtract_install() -> None:
    get_settings.cache_clear()
    err = check_node_setup()
    if err is not None:
        pytest.fail(
            f"Real webxtract setup incomplete ({err.code}): {err.message}. {err.host_instructions}"
        )


def test_real_webxtract_on_messy_blog() -> None:
    _meta, html = load_fixture("messy-blog")
    outcome = run_webxtract(html, url="https://example.org/blog/batched-writes")
    assert outcome.status == EngineStatus.OK
    assert outcome.latency_ms is not None
    assert outcome.webxtract is not None
    assert outcome.webxtract.title or outcome.webxtract.body_text
    assert outcome.webxtract.is_article is not None


def test_real_compare_fixture_side_by_side() -> None:
    result = _require_compare(compare_fixture("news-with-chrome"))
    assert result.webxtract.status == EngineStatus.OK
    assert result.trafilatura.status == EngineStatus.OK
    assert result.webxtract.latency_ms is not None
    assert result.trafilatura.latency_ms is not None
    assert result.webxtract.webxtract is not None
    assert result.trafilatura.trafilatura is not None
    assert result.html_bytes > 500


def test_real_compare_docs_fixture_formats() -> None:
    _meta, html = load_fixture("docs-with-sidebar")
    result = _require_compare(compare_html(html, source="fixture", fixture_id="docs-with-sidebar"))
    wx = result.webxtract.webxtract
    assert wx is not None
    assert wx.body_text or wx.markdown or wx.html


def test_cli_fixture_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--fixture", "messy-blog", "--formats", "text,markdown,html"])
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert code in {0, 1}
    assert payload["webxtract"]["status"] == "ok"
    assert payload["trafilatura"]["status"] == "ok"
    assert isinstance(payload["webxtract"]["latency_ms"], (int, float))
    assert isinstance(payload["trafilatura"]["latency_ms"], (int, float))


def test_node_runner_package_lock_present() -> None:
    lock = APP_ROOT / "node_runner" / "package-lock.json"
    assert lock.is_file(), "Commit package-lock.json after npm install in node_runner/"
