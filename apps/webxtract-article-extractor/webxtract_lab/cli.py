"""CLI entry point for real webxtract vs trafilatura comparison."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from webxtract_lab.config import get_settings
from webxtract_lab.fixtures import list_fixtures
from webxtract_lab.models import CompareResult, SetupError, ValidationErrorPayload
from webxtract_lab.service import (
    compare_fixture,
    compare_html,
    compare_html_file,
    compare_url,
    parse_formats,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI."""
    parser = argparse.ArgumentParser(
        prog="webxtract-demo",
        description=(
            "Run the real npm webxtract extractor and Python trafilatura "
            "on the same HTML. Never simulates extraction."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--url", help="Fetch a live article URL over HTTP(S).")
    source.add_argument("--html-file", type=Path, help="Path to a local HTML file.")
    source.add_argument(
        "--fixture",
        help="Bundled fixture id (messy-blog, news-with-chrome, docs-with-sidebar).",
    )
    source.add_argument(
        "--html",
        help="Raw HTML string (prefer --html-file for large inputs).",
    )
    parser.add_argument(
        "--formats",
        default="text,markdown,html",
        help="Comma-separated webxtract formats: text,markdown,html (default: all).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=True,
        help="Always compare webxtract with trafilatura (default: on).",
    )
    parser.add_argument(
        "--list-fixtures",
        action="store_true",
        help="List bundled HTML fixtures and exit.",
    )
    parser.add_argument(
        "--source-url",
        help="Optional canonical URL hint for local HTML / fixtures.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def _emit(payload: CompareResult | SetupError | ValidationErrorPayload | dict[str, object]) -> None:
    if isinstance(payload, (CompareResult, SetupError, ValidationErrorPayload)):
        print(json.dumps(payload.model_dump_for_tool(), indent=2, ensure_ascii=False))
        return
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    """CLI main. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    settings = get_settings()

    if args.list_fixtures:
        fixtures = list_fixtures(settings)
        _emit(
            {
                "fixtures": [
                    {
                        "id": item.fixture_id,
                        "title": item.title,
                        "description": item.description,
                        "path": str(item.path),
                    }
                    for item in fixtures
                ]
            }
        )
        return 0

    source_count = sum(bool(value) for value in (args.url, args.html_file, args.fixture, args.html))
    if source_count != 1:
        parser.error("exactly one of --url, --html-file, --fixture, or --html is required")

    try:
        formats = parse_formats([part.strip() for part in args.formats.split(",") if part.strip()])
    except ValueError as exc:
        _emit(ValidationErrorPayload(message=str(exc), field="formats"))
        return 2

    outcome: CompareResult | SetupError | ValidationErrorPayload
    if args.url:
        outcome = compare_url(args.url, formats=formats, settings=settings)
    elif args.fixture:
        outcome = compare_fixture(args.fixture, formats=formats, settings=settings)
    elif args.html_file is not None:
        outcome = compare_html_file(
            args.html_file,
            url=args.source_url,
            formats=formats,
            settings=settings,
        )
    else:
        outcome = compare_html(
            args.html,
            url=args.source_url,
            formats=formats,
            source="paste",
            settings=settings,
        )

    _emit(outcome)
    if isinstance(outcome, SetupError):
        return 3
    if isinstance(outcome, ValidationErrorPayload):
        return 2
    if outcome.webxtract.status.value != "ok" or outcome.trafilatura.status.value != "ok":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
