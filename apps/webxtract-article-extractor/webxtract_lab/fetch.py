"""Live HTTP fetch of article HTML with size and timeout guards."""

from __future__ import annotations

from urllib.parse import urlparse

import httpx

from webxtract_lab.config import Settings, get_settings

ALLOWED_SCHEMES = frozenset({"http", "https"})


class FetchError(Exception):
    """Raised when a live URL cannot be fetched safely."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def validate_url(url: str) -> str:
    """Validate and normalize an HTTP(S) article URL."""
    cleaned = url.strip()
    if not cleaned:
        raise FetchError("invalid_url", "URL is empty.")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise FetchError(
            "invalid_url",
            f"URL scheme must be http or https (got {parsed.scheme!r}).",
        )
    if not parsed.netloc:
        raise FetchError("invalid_url", "URL must include a host.")
    return cleaned


def fetch_html(url: str, settings: Settings | None = None) -> tuple[str, str]:
    """
    Fetch HTML for ``url``.

    Returns ``(final_url, html)``. Raises :class:`FetchError` on failure.
    """
    cfg = settings or get_settings()
    target = validate_url(url)
    headers = {
        "User-Agent": cfg.user_agent,
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.8",
    }
    try:
        with httpx.Client(
            headers=headers,
            follow_redirects=True,
            timeout=cfg.fetch_timeout_seconds,
        ) as client:
            with client.stream("GET", target) as response:
                if response.status_code >= 400:
                    raise FetchError(
                        "http_error",
                        f"HTTP {response.status_code} fetching {target}. "
                        "The site may block automated clients or require login.",
                    )
                content_type = response.headers.get("content-type", "")
                if (
                    content_type
                    and "html" not in content_type.lower()
                    and "xml" not in content_type.lower()
                ):
                    raise FetchError(
                        "unsupported_content_type",
                        f"Expected HTML but got Content-Type: {content_type!r}.",
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > cfg.fetch_max_bytes:
                        raise FetchError(
                            "payload_too_large",
                            f"Response exceeded max size of {cfg.fetch_max_bytes} bytes.",
                        )
                    chunks.append(chunk)
                body = b"".join(chunks)
                encoding = response.encoding or "utf-8"
                try:
                    html = body.decode(encoding, errors="replace")
                except LookupError:
                    html = body.decode("utf-8", errors="replace")
                if not html.strip():
                    raise FetchError("empty_body", "Fetched page body was empty.")
                return str(response.url), html
    except FetchError:
        raise
    except httpx.TimeoutException as exc:
        raise FetchError(
            "timeout",
            f"Timed out after {cfg.fetch_timeout_seconds}s fetching {target}.",
        ) from exc
    except httpx.HTTPError as exc:
        raise FetchError(
            "network_error",
            f"Network error fetching {target}: {exc}",
        ) from exc
