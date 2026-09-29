"""Deterministic fake responses when LEGALONE_DEMO=1."""

from legalone.models import (
    LoginResponse,
    OpenResponse,
    SearchHit,
    SearchResponse,
    SessionState,
    StatusResponse,
)


def demo_status() -> StatusResponse:
    return StatusResponse(
        state=SessionState.DEMO,
        current_url="https://demo.legalone.example/app",
        message="Demo mode: no browser session.",
        demo_mode=True,
    )


def demo_login() -> LoginResponse:
    return LoginResponse(
        success=True,
        state=SessionState.DEMO,
        current_url="https://demo.legalone.example/app",
        message="Demo mode: simulated login success.",
        credential_action=None,
    )


def demo_search(query: str) -> SearchResponse:
    hits = [
        SearchHit(
            id="MAT-2024-001",
            title=f"Demo Matter — {query}",
            kind="matter",
            url="https://demo.legalone.example/matters/MAT-2024-001",
            snippet="Demo client / contract review",
        ),
        SearchHit(
            id="CLI-8842",
            title=f"Demo Client — {query}",
            kind="client",
            url="https://demo.legalone.example/clients/CLI-8842",
            snippet="Corporate client record",
        ),
    ]
    return SearchResponse(
        query=query,
        hits=hits,
        message="Demo mode: synthetic search results.",
        demo_mode=True,
    )


def demo_open(matter_id: str) -> OpenResponse:
    return OpenResponse(
        success=True,
        matter_id=matter_id,
        title=f"Demo Matter {matter_id}",
        current_url=f"https://demo.legalone.example/matters/{matter_id}",
        message="Demo mode: simulated navigation.",
        demo_mode=True,
    )
