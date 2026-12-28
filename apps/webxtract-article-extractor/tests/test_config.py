"""Settings and env override tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from webxtract_lab.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _clear_settings_cache() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_default_gradio_port() -> None:
    settings = Settings()
    assert settings.gradio_port == 7863


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEBXTRACT_GRADIO_PORT", "7870")
    monkeypatch.setenv("WEBXTRACT_FETCH_MAX_BYTES", "12345")
    settings = get_settings()
    assert settings.gradio_port == 7870
    assert settings.fetch_max_bytes == 12345
