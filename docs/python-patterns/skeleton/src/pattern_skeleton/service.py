"""Domain logic — no argparse or FastMCP here."""

from __future__ import annotations

from pattern_skeleton.config import Settings, get_settings
from pattern_skeleton.models import GreetResult, NeedsApiKey


def demo_greet(name: str) -> GreetResult:
    return GreetResult(message=f"Hello, {name} (dry-run).", demo_mode=True)


def greet(
    name: str, api_key: str | None = None, settings: Settings | None = None
) -> GreetResult | NeedsApiKey:
    cfg = settings or get_settings()
    if cfg.dry_run:
        return demo_greet(name)

    key = api_key or cfg.api_key
    if not key:
        return NeedsApiKey(
            message="API key was not provided.",
            host_instructions=(
                "Ask the user for an API key, then call greet again with api_key=..."
            ),
        )

    # Real integration would call an HTTP client here; stub for the skeleton.
    return GreetResult(message=f"Hello, {name}!")
