"""Bundled messy HTML fixtures used as real extractor inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from webxtract_lab.config import Settings, get_settings


@dataclass(frozen=True)
class FixtureInfo:
    """Metadata for a bundled HTML sample."""

    fixture_id: str
    title: str
    description: str
    path: Path

    @property
    def label(self) -> str:
        """UI dropdown label."""
        return f"{self.title} — {self.description}"


FIXTURE_CATALOG: tuple[tuple[str, str, str], ...] = (
    (
        "messy-blog",
        "Messy blog post",
        "nav, ads, related widgets around a real article body",
    ),
    (
        "news-with-chrome",
        "News page chrome",
        "header, subscribe modal, sidebar, and comments chrome",
    ),
    (
        "docs-with-sidebar",
        "Docs with sidebar",
        "documentation shell with TOC, code, and footnotes",
    ),
)


def list_fixtures(settings: Settings | None = None) -> list[FixtureInfo]:
    """Return fixture metadata for existing HTML files."""
    cfg = settings or get_settings()
    fixtures: list[FixtureInfo] = []
    for fixture_id, title, description in FIXTURE_CATALOG:
        path = cfg.fixtures_dir / f"{fixture_id}.html"
        if path.is_file():
            fixtures.append(
                FixtureInfo(
                    fixture_id=fixture_id,
                    title=title,
                    description=description,
                    path=path,
                )
            )
    return fixtures


def load_fixture(fixture_id: str, settings: Settings | None = None) -> tuple[FixtureInfo, str]:
    """Load a fixture by id. Raises FileNotFoundError or ValueError."""
    cfg = settings or get_settings()
    known = {item[0] for item in FIXTURE_CATALOG}
    if fixture_id not in known:
        raise ValueError(f"unknown fixture id: {fixture_id}")
    path = cfg.fixtures_dir / f"{fixture_id}.html"
    if not path.is_file():
        raise FileNotFoundError(f"fixture file missing: {path}")
    meta = next(info for info in list_fixtures(cfg) if info.fixture_id == fixture_id)
    return meta, path.read_text(encoding="utf-8")


def fixture_choices(settings: Settings | None = None) -> list[tuple[str, str]]:
    """Gradio choices as (label, fixture_id)."""
    return [(info.label, info.fixture_id) for info in list_fixtures(settings)]
