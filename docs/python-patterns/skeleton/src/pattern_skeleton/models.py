"""Pydantic contracts for CLI / future MCP tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GreetResult(BaseModel):
    message: str
    demo_mode: bool = False


class NeedsApiKey(BaseModel):
    """Structured prompt when secrets are missing (no exception for agents)."""

    status: str = "needs_credentials"
    message: str
    host_instructions: str
    env_alternative: str = "Set SKELETON_API_KEY in the environment."
    fields: list[dict[str, Any]] = Field(
        default_factory=lambda: [
            {"name": "api_key", "label": "API key", "secret": True},
        ]
    )

    def model_dump_for_tool(self) -> dict[str, Any]:
        return self.model_dump()
