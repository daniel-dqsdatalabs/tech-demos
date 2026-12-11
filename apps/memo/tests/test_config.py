import os

from memo_lab import config


def test_demo_mode_default_real_path(monkeypatch) -> None:
    monkeypatch.delenv("MEMO_DEMO_MODE", raising=False)
    assert config.demo_mode_enabled() is False


def test_tiny_mode_env(monkeypatch) -> None:
    monkeypatch.setenv("MEMO_TINY", "1")
    assert config.tiny_mode_enabled() is True
