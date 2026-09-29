"""Credential prompting behavior."""

import asyncio

import pytest

from legalone.config import get_settings
from legalone.models import NeedsCredentials
from legalone import flows


@pytest.fixture(autouse=True)
def _clear_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEGALONE_DEMO", raising=False)
    monkeypatch.delenv("LEGALONE_USER", raising=False)
    monkeypatch.delenv("LEGALONE_PASSWORD", raising=False)
    get_settings.cache_clear()


def test_login_without_credentials_returns_prompt() -> None:
    outcome = asyncio.run(flows.perform_login(username=None, password=None))
    assert isinstance(outcome, NeedsCredentials)
    assert outcome.status == "needs_credentials"
    assert "legalone_login" in outcome.host_instructions
