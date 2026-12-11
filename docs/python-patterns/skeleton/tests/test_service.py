"""Unit tests without network."""

import pytest

from pattern_skeleton.config import Settings, get_settings
from pattern_skeleton.models import GreetResult, NeedsApiKey
from pattern_skeleton.service import greet


@pytest.fixture(autouse=True)
def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKELETON_API_KEY", raising=False)
    get_settings.cache_clear()


def test_dry_run_greet() -> None:
    settings = Settings(dry_run=True)
    outcome = greet("Ada", settings=settings)
    assert isinstance(outcome, GreetResult)
    assert outcome.demo_mode is True
    assert "Ada" in outcome.message


def test_missing_api_key_returns_structured_prompt() -> None:
    settings = Settings(dry_run=False, api_key=None)
    outcome = greet("Ada", settings=settings)
    assert isinstance(outcome, NeedsApiKey)
    assert outcome.status == "needs_credentials"
