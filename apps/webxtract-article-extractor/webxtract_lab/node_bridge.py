"""Subprocess bridge to the real npm ``webxtract`` package."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from webxtract_lab.config import Settings, get_settings
from webxtract_lab.models import (
    EngineOutcome,
    EngineStatus,
    OutputFormat,
    SetupError,
    WebxtractCodeBlock,
    WebxtractFootnote,
    WebxtractImage,
    WebxtractResult,
)

logger = logging.getLogger(__name__)


class NodeBridgeError(Exception):
    """Raised when the Node runner cannot be invoked or returns an error."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        latency_ms: float | None = None,
        setup: bool = False,
        host_instructions: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.latency_ms = latency_ms
        self.setup = setup
        self.host_instructions = host_instructions


def node_runner_paths(settings: Settings | None = None) -> tuple[Path, Path, Path]:
    """Return ``(runner_dir, script_path, modules_dir)``."""
    cfg = settings or get_settings()
    runner_dir = cfg.node_runner_dir.resolve()
    return runner_dir, runner_dir / "extract.mjs", runner_dir / "node_modules"


def check_node_setup(settings: Settings | None = None) -> SetupError | None:
    """
    Verify Node.js and installed ``webxtract`` modules.

    Returns a :class:`SetupError` when the environment cannot run real extraction.
    """
    cfg = settings or get_settings()
    runner_dir, script_path, modules_dir = node_runner_paths(cfg)

    node_path = shutil.which(cfg.node_bin)
    if node_path is None:
        return SetupError(
            code="node_not_found",
            message=f"Node.js executable {cfg.node_bin!r} was not found on PATH.",
            host_instructions=(
                "Install Node.js 20+ (https://nodejs.org/), ensure `node` is on PATH, "
                f"then run `cd {runner_dir} && npm ci` and retry. "
                "This demo never simulates webxtract."
            ),
        )

    try:
        version_proc = subprocess.run(
            [node_path, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError as exc:
        return SetupError(
            code="node_not_runnable",
            message=f"Failed to run Node.js: {exc}",
            host_instructions="Install a working Node.js 20+ binary and retry.",
        )
    except subprocess.TimeoutExpired:
        return SetupError(
            code="node_version_timeout",
            message="Timed out while checking Node.js version.",
            host_instructions="Ensure `node --version` responds quickly, then retry.",
        )

    version_text = (version_proc.stdout or version_proc.stderr or "").strip()
    major = _parse_node_major(version_text)
    if major is not None and major < 20:
        return SetupError(
            code="node_too_old",
            message=f"Node.js {version_text} is too old; webxtract requires Node 20+.",
            host_instructions="Upgrade to Node.js 20 or newer, then retry.",
        )

    if not script_path.is_file():
        return SetupError(
            code="runner_missing",
            message=f"Node runner script missing at {script_path}.",
            host_instructions="Restore apps/webxtract-article-extractor/node_runner/extract.mjs.",
        )

    webxtract_pkg = modules_dir / "webxtract"
    if not modules_dir.is_dir() or not webxtract_pkg.is_dir():
        return SetupError(
            code="node_modules_missing",
            message=f"webxtract is not installed under {modules_dir}.",
            host_instructions=(
                f"From the app directory run: `cd {runner_dir} && npm ci` "
                "(or `npm install`). Do not use a fake/mock extractor."
            ),
        )

    return None


def _parse_node_major(version_text: str) -> int | None:
    cleaned = version_text.lstrip("vV").split(".")[0]
    if cleaned.isdigit():
        return int(cleaned)
    return None


def _map_webxtract_payload(payload: dict[str, Any], model_version: str | None) -> WebxtractResult:
    images_raw = payload.get("images") or []
    code_raw = payload.get("codeBlocks") or []
    footnotes_raw = payload.get("footnotes") or []
    images = [
        WebxtractImage(src=str(item.get("src", "")), alt=str(item.get("alt", "")))
        for item in images_raw
        if isinstance(item, dict)
    ]
    code_blocks = [
        WebxtractCodeBlock(
            language=str(item.get("language", "")),
            code=str(item.get("code", "")),
        )
        for item in code_raw
        if isinstance(item, dict)
    ]
    footnotes = [
        WebxtractFootnote(
            number=int(item.get("number", 0)),
            text=str(item.get("text", "")),
            markdown=str(item.get("markdown", "")),
        )
        for item in footnotes_raw
        if isinstance(item, dict)
    ]
    return WebxtractResult(
        model_version=model_version or payload.get("modelVersion"),
        is_article=payload.get("isArticle"),
        is_article_confidence=_as_float(payload.get("isArticleConfidence")),
        title=payload.get("title"),
        title_confidence=_as_float(payload.get("titleConfidence")),
        authors=list(payload.get("authors") or []),
        author_confidences=[
            float(value) for value in (payload.get("authorConfidences") or []) if value is not None
        ],
        published_at=payload.get("publishedAt"),
        published_at_raw=payload.get("publishedAtRaw"),
        published_at_confidence=_as_float(payload.get("publishedAtConfidence")),
        body_text=payload.get("bodyText"),
        body_confidence=_as_float(payload.get("bodyConfidence")),
        markdown=payload.get("markdown"),
        html=payload.get("html"),
        word_count=_as_int(payload.get("wordCount")),
        language=payload.get("language"),
        site=payload.get("site"),
        domain=payload.get("domain"),
        description=payload.get("description"),
        extractor_type=payload.get("extractorType"),
        parse_time_ms=_as_float(payload.get("parseTime")),
        images=images,
        code_blocks=code_blocks,
        footnotes=footnotes,
        raw=payload,
    )


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _as_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def run_webxtract(
    html: str,
    *,
    url: str | None = None,
    formats: list[OutputFormat] | None = None,
    settings: Settings | None = None,
) -> EngineOutcome:
    """
    Invoke the real Node ``webxtract`` runner.

    Never fabricates extraction results. Setup failures raise :class:`NodeBridgeError`
    with ``setup=True`` or return an error outcome when the process runs but fails.
    """
    cfg = settings or get_settings()
    setup = check_node_setup(cfg)
    if setup is not None:
        raise NodeBridgeError(
            setup.code,
            setup.message,
            setup=True,
            host_instructions=setup.host_instructions,
        )

    runner_dir, script_path, _modules = node_runner_paths(cfg)
    node_path = shutil.which(cfg.node_bin)
    assert node_path is not None  # guarded by check_node_setup

    format_values = [item.value for item in (formats or list(OutputFormat))]
    request = {
        "html": html,
        "url": url,
        "formats": format_values,
    }
    try:
        completed = subprocess.run(
            [node_path, str(script_path)],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            cwd=str(runner_dir),
            timeout=cfg.node_timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise NodeBridgeError(
            "node_timeout",
            f"webxtract runner timed out after {cfg.node_timeout_seconds}s.",
        ) from exc
    except OSError as exc:
        raise NodeBridgeError("node_spawn_failed", f"Failed to spawn Node runner: {exc}") from exc

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if not stdout:
        raise NodeBridgeError(
            "empty_runner_output",
            "Node runner returned empty stdout. "
            + (f"stderr: {stderr}" if stderr else "Check npm install and Node version."),
            setup=True,
            host_instructions=(
                f"Run `cd {runner_dir} && npm ci` with Node 20+, then retry. stderr={stderr!r}"
            ),
        )

    try:
        payload = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise NodeBridgeError(
            "invalid_runner_json",
            f"Node runner returned non-JSON output: {stdout[:400]}",
        ) from exc

    if not isinstance(payload, dict):
        raise NodeBridgeError("invalid_runner_payload", "Node runner JSON must be an object.")

    latency = _as_float(payload.get("latency_ms"))
    if payload.get("ok") is True:
        result_obj = payload.get("result")
        if not isinstance(result_obj, dict):
            raise NodeBridgeError("missing_result", "Node runner ok response lacked result object.")
        mapped = _map_webxtract_payload(result_obj, payload.get("model_version"))
        return EngineOutcome(
            engine="webxtract",
            status=EngineStatus.OK,
            latency_ms=latency,
            webxtract=mapped,
        )

    error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
    code = str(error.get("code") or "extract_error")
    message = str(error.get("message") or stderr or "webxtract extraction failed")
    logger.warning("webxtract runner error code=%s message=%s", code, message)
    return EngineOutcome(
        engine="webxtract",
        status=EngineStatus.ERROR,
        latency_ms=latency,
        error_code=code,
        error_message=message,
    )
