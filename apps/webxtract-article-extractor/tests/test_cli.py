"""CLI argument and exit-code tests."""

from __future__ import annotations

import json

import pytest

from webxtract_lab.cli import main


def test_list_fixtures(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--list-fixtures"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    ids = {item["id"] for item in payload["fixtures"]}
    assert "messy-blog" in ids


def test_cli_requires_source() -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
