"""Pydantic models for MCP tool responses."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SessionState(StrEnum):
    LOGGED_IN = "logged_in"
    NEEDS_LOGIN = "needs_login"
    UNKNOWN = "unknown"
    DEMO = "demo"


class StatusResponse(BaseModel):
    state: SessionState
    current_url: str | None = None
    message: str | None = None
    demo_mode: bool = False


class CredentialAction(StrEnum):
    PROMPT_USER = "prompt_user"
    USE_ENV = "use_env"
    PROVIDED = "provided"


class LoginResponse(BaseModel):
    success: bool
    state: SessionState
    current_url: str | None = None
    message: str
    credential_action: CredentialAction | None = None
    host_instructions: str | None = Field(
        default=None,
        description="Structured guidance for the MCP host to collect credentials from the user.",
    )


class SearchHit(BaseModel):
    id: str
    title: str
    kind: str = "matter"
    url: str | None = None
    snippet: str | None = None


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]
    message: str | None = None
    demo_mode: bool = False


class OpenResponse(BaseModel):
    success: bool
    matter_id: str
    title: str | None = None
    current_url: str | None = None
    message: str | None = None
    demo_mode: bool = False


class NeedsCredentials(BaseModel):
    """Returned when login cannot proceed without user-supplied secrets."""

    status: str = "needs_credentials"
    message: str
    host_instructions: str
    env_alternative: str = (
        "Alternatively set LEGALONE_USER and LEGALONE_PASSWORD in the MCP server environment."
    )
    fields: list[dict[str, str | bool]] = Field(
        default_factory=lambda: [
            {"name": "username", "label": "Legal One username / email", "secret": False},
            {"name": "password", "label": "Legal One password", "secret": True},
        ]
    )

    def model_dump_for_tool(self) -> dict[str, Any]:
        return self.model_dump()
