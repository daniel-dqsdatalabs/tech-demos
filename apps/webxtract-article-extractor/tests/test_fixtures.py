"""Bundled fixture catalog tests."""

from __future__ import annotations

import pytest

from webxtract_lab.fixtures import fixture_choices, list_fixtures, load_fixture


def test_list_fixtures_has_three() -> None:
    fixtures = list_fixtures()
    ids = {item.fixture_id for item in fixtures}
    assert ids == {"messy-blog", "news-with-chrome", "docs-with-sidebar"}


def test_load_fixture_content() -> None:
    meta, html = load_fixture("messy-blog")
    assert meta.fixture_id == "messy-blog"
    assert "<article>" in html
    assert "batching" in html.lower()


def test_unknown_fixture() -> None:
    with pytest.raises(ValueError):
        load_fixture("does-not-exist")


def test_fixture_choices_labels() -> None:
    choices = fixture_choices()
    assert all(isinstance(label, str) and isinstance(fid, str) for label, fid in choices)
    assert len(choices) == 3
