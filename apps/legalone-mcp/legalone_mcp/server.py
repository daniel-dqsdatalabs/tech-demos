"""
Legal One FastMCP server (stdio).

Tools drive the Legal One web UI via Playwright unless LEGALONE_DEMO=1.
"""

from __future__ import annotations

import logging
from typing import Any

from fastmcp import FastMCP

from legalone.config import get_settings
from legalone import demo as demo_data
from legalone import flows
from legalone.models import NeedsCredentials

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("legalone_mcp")

mcp = FastMCP(
    name="legalone-mcp",
    instructions=(
        "Interact with Thomson Reuters Legal One through the web UI. "
        "When legalone_login returns needs_credentials, prompt the user for "
        "username and password and call legalone_login again with those parameters."
    ),
)


def _is_demo() -> bool:
    return get_settings().demo


@mcp.tool()
async def legalone_status() -> dict[str, Any]:
    """Report browser session state: logged in, needs login, current URL, or demo mode."""

    if _is_demo():
        return demo_data.demo_status().model_dump()
    result = await flows.get_status()
    return result.model_dump()


@mcp.tool()
async def legalone_login(
    username: str | None = None,
    password: str | None = None,
) -> dict[str, Any]:
    """
    Open the Legal One login page and sign in.

    Uses LEGALONE_USER / LEGALONE_PASSWORD when tool arguments are omitted.
    If credentials are missing, returns structured instructions for the MCP host
    to prompt the user (passwords are never logged).
    """

    if _is_demo():
        return demo_data.demo_login().model_dump()

    outcome = await flows.perform_login(username=username, password=password)
    if isinstance(outcome, NeedsCredentials):
        return outcome.model_dump_for_tool()
    return outcome.model_dump()


@mcp.tool()
async def legalone_search(query: str) -> dict[str, Any]:
    """Search matters, cases, or clients by query string (best-effort UI automation)."""

    if _is_demo():
        return demo_data.demo_search(query).model_dump()
    result = await flows.perform_search(query)
    return result.model_dump()


@mcp.tool()
async def legalone_open(matter_id: str) -> dict[str, Any]:
    """Open a matter or case by identifier (URL navigation + title read)."""

    if _is_demo():
        return demo_data.demo_open(matter_id).model_dump()
    result = await flows.perform_open(matter_id)
    return result.model_dump()


def main() -> None:
    """Run MCP server on stdio."""

    settings = get_settings()
    if settings.demo:
        logger.info("LEGALONE_DEMO enabled — browser tools return synthetic data.")
    else:
        logger.info(
            "Legal One MCP starting (base_url=%s, headless=%s)",
            settings.base_url,
            settings.headless,
        )
    mcp.run()


if __name__ == "__main__":
    main()
