"""Smoke tests for demo mode (no Playwright browser required)."""

import pytest

from legalone import demo as demo_data
from legalone.config import get_settings


@pytest.fixture(autouse=True)
def _demo_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGALONE_DEMO", "1")
    get_settings.cache_clear()


def test_demo_status() -> None:
    status = demo_data.demo_status()
    assert status.demo_mode is True
    assert status.state.value == "demo"


def test_demo_search() -> None:
    result = demo_data.demo_search("contract")
    assert len(result.hits) >= 1
    assert "contract" in result.hits[0].title.lower()


def test_demo_open() -> None:
    result = demo_data.demo_open("MAT-99")
    assert result.success
    url = result.current_url
    assert (url is not None and "MAT-99" in url) or result.matter_id == "MAT-99"
