"""URL validation and fetch error handling."""

from __future__ import annotations

import httpx
import pytest

from webxtract_lab.config import Settings
from webxtract_lab.fetch import FetchError, fetch_html, validate_url


def test_validate_url_accepts_https() -> None:
    assert validate_url(" https://example.com/a ") == "https://example.com/a"


def test_validate_url_rejects_ftp() -> None:
    with pytest.raises(FetchError) as exc:
        validate_url("ftp://example.com/a")
    assert exc.value.code == "invalid_url"


def test_validate_url_rejects_empty() -> None:
    with pytest.raises(FetchError) as exc:
        validate_url("  ")
    assert exc.value.code == "invalid_url"


def test_fetch_html_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        status_code = 403
        headers: dict[str, str] = {"content-type": "text/html"}
        encoding = "utf-8"
        url = "https://example.com/blocked"

        def iter_bytes(self):  # noqa: ANN201
            yield b"forbidden"

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> FakeResponse:
            assert method == "GET"
            assert url.startswith("https://")
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    with pytest.raises(FetchError) as exc:
        fetch_html("https://example.com/blocked", Settings())
    assert exc.value.code == "http_error"


def test_fetch_html_success(monkeypatch: pytest.MonkeyPatch) -> None:
    html = "<html><body><article><h1>Ok</h1><p>Body text here.</p></article></body></html>"

    class FakeResponse:
        status_code = 200
        headers = {"content-type": "text/html; charset=utf-8"}
        encoding = "utf-8"
        url = "https://example.com/ok"

        def iter_bytes(self):  # noqa: ANN201
            yield html.encode("utf-8")

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> FakeResponse:
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)
    final_url, body = fetch_html("https://example.com/ok", Settings())
    assert final_url == "https://example.com/ok"
    assert "Body text here" in body
