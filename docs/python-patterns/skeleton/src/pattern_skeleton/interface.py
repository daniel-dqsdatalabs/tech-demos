"""Thin CLI adapter."""

from __future__ import annotations

import argparse
import json
import sys

from pattern_skeleton.config import get_settings
from pattern_skeleton.models import NeedsApiKey
from pattern_skeleton.service import greet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pattern-skeleton")
    sub = parser.add_subparsers(dest="command", required=True)
    greet_cmd = sub.add_parser("greet", help="Greet by name")
    greet_cmd.add_argument("name")
    greet_cmd.add_argument("--api-key", dest="api_key", default=None)
    greet_cmd.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    ns = parser.parse_args(argv)

    if ns.command == "greet":
        if ns.dry_run:
            get_settings.cache_clear()
        from pattern_skeleton.config import Settings

        settings = Settings(dry_run=bool(ns.dry_run))
        outcome = greet(ns.name, api_key=ns.api_key, settings=settings)
        if isinstance(outcome, NeedsApiKey):
            print(json.dumps(outcome.model_dump_for_tool(), indent=2))
            return 2
        print(json.dumps(outcome.model_dump(), indent=2))
        return 0

    parser.error("unknown command")
    return 1


if __name__ == "__main__":
    sys.exit(main())
