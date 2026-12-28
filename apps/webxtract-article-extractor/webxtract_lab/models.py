"""Pydantic contracts for CLI and Gradio boundaries."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class OutputFormat(StrEnum):
    """webxtract output format names."""

    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"


DEFAULT_FORMATS: tuple[OutputFormat, ...] = (
    OutputFormat.TEXT,
    OutputFormat.MARKDOWN,
    OutputFormat.HTML,
)


class EngineStatus(StrEnum):
    """Per-engine outcome for comparison payloads."""

    OK = "ok"
    ERROR = "error"
    SETUP_ERROR = "setup_error"


class WebxtractImage(BaseModel):
    """Image entry returned by rich webxtract extraction."""

    src: str
    alt: str = ""


class WebxtractCodeBlock(BaseModel):
    """Code block entry from rich webxtract extraction."""

    language: str = ""
    code: str = ""


class WebxtractFootnote(BaseModel):
    """Footnote entry from rich webxtract extraction."""

    number: int
    text: str = ""
    markdown: str = ""


class WebxtractResult(BaseModel):
    """Structured subset of the real webxtract ExtractionResult / RichResult."""

    model_version: str | None = None
    is_article: bool | None = None
    is_article_confidence: float | None = None
    title: str | None = None
    title_confidence: float | None = None
    authors: list[str] = Field(default_factory=list)
    author_confidences: list[float] = Field(default_factory=list)
    published_at: str | None = None
    published_at_raw: str | None = None
    published_at_confidence: float | None = None
    body_text: str | None = None
    body_confidence: float | None = None
    markdown: str | None = None
    html: str | None = None
    word_count: int | None = None
    language: str | None = None
    site: str | None = None
    domain: str | None = None
    description: str | None = None
    extractor_type: str | None = None
    parse_time_ms: float | None = None
    images: list[WebxtractImage] = Field(default_factory=list)
    code_blocks: list[WebxtractCodeBlock] = Field(default_factory=list)
    footnotes: list[WebxtractFootnote] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class TrafilaturaResult(BaseModel):
    """Structured output from the real trafilatura library."""

    title: str | None = None
    author: str | None = None
    date: str | None = None
    body_text: str | None = None
    word_count: int = 0
    language: str | None = None
    sitename: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class EngineOutcome(BaseModel):
    """One engine's measured result or honest error."""

    engine: Literal["webxtract", "trafilatura"]
    status: EngineStatus
    latency_ms: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    webxtract: WebxtractResult | None = None
    trafilatura: TrafilaturaResult | None = None


class CompareRequest(BaseModel):
    """Normalized extraction request after validation."""

    html: str
    url: str | None = None
    formats: list[OutputFormat] = Field(default_factory=lambda: list(DEFAULT_FORMATS))
    source: Literal["paste", "url", "fixture", "file"] = "paste"
    fixture_id: str | None = None

    @field_validator("html")
    @classmethod
    def _html_nonempty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("html must be nonempty")
        return value

    @field_validator("formats")
    @classmethod
    def _formats_nonempty(cls, value: list[OutputFormat]) -> list[OutputFormat]:
        if not value:
            raise ValueError("formats must be nonempty")
        # Preserve order, drop duplicates.
        seen: set[OutputFormat] = set()
        ordered: list[OutputFormat] = []
        for item in value:
            if item not in seen:
                seen.add(item)
                ordered.append(item)
        return ordered


class CompareResult(BaseModel):
    """Side-by-side comparison of real extractors."""

    source: Literal["paste", "url", "fixture", "file"]
    url: str | None = None
    fixture_id: str | None = None
    formats: list[OutputFormat]
    html_bytes: int
    webxtract: EngineOutcome
    trafilatura: EngineOutcome

    def model_dump_for_tool(self) -> dict[str, Any]:
        """Serialize for CLI JSON output."""
        return self.model_dump(mode="json")


class SetupError(BaseModel):
    """Actionable setup failure (missing Node, npm install, etc.)."""

    status: str = "setup_error"
    code: str
    message: str
    host_instructions: str

    def model_dump_for_tool(self) -> dict[str, Any]:
        return self.model_dump()


class ValidationErrorPayload(BaseModel):
    """Structured validation failure for CLI/UI."""

    status: str = "validation_error"
    message: str
    field: str | None = None

    def model_dump_for_tool(self) -> dict[str, Any]:
        return self.model_dump()
