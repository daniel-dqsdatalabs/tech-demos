#!/usr/bin/env python3
"""Print demo tool outputs for local smoke / PR recordings."""

import asyncio
import json
import os

os.environ.setdefault("LEGALONE_DEMO", "1")

from legalone_mcp.server import (  # noqa: E402
    legalone_login,
    legalone_open,
    legalone_search,
    legalone_status,
)


async def run() -> None:
    for name, coro in [
        ("legalone_status", legalone_status()),
        ("legalone_login", legalone_login()),
        ("legalone_search", legalone_search("acme")),
        ("legalone_open", legalone_open("MAT-2024-001")),
    ]:
        data = await coro
        print(f"=== {name} ===")
        print(json.dumps(data, indent=2))
        print()


if __name__ == "__main__":
    asyncio.run(run())
