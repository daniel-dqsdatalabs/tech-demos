"""Playwright browser session manager."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from legalone.config import Settings, get_settings

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class BrowserSession:
    """Single shared browser context for the MCP server process."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._lock = asyncio.Lock()

    async def get_page(self) -> Page:
        """Return the active page, launching browser on first use."""

        async with self._lock:
            if self._page and not self._page.is_closed():
                return self._page
            await self._ensure_browser()
            assert self._page is not None
            return self._page

    async def _ensure_browser(self) -> None:
        if self._browser is not None:
            return

        self.settings.storage_state.parent.mkdir(parents=True, exist_ok=True)
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.settings.headless,
        )
        context_kwargs: dict = {
            "viewport": {"width": 1280, "height": 720},
        }
        if self.settings.storage_state.is_file():
            context_kwargs["storage_state"] = str(self.settings.storage_state)

        self._context = await self._browser.new_context(**context_kwargs)
        self._page = await self._context.new_page()
        self._page.set_default_timeout(float(self.settings.navigation_timeout_ms))

    async def save_storage_state(self) -> None:
        """Persist cookies/localStorage for session reuse."""

        if not self._context:
            return
        path = self.settings.storage_state
        path.parent.mkdir(parents=True, exist_ok=True)
        await self._context.storage_state(path=str(path))
        logger.info("Saved session storage state to %s", path)

    async def close(self) -> None:
        """Tear down browser resources."""

        async with self._lock:
            if self._context:
                try:
                    await self.save_storage_state()
                except Exception:  # noqa: BLE001 — best-effort on shutdown
                    logger.exception("Failed to save storage state on close")
            if self._page:
                await self._page.close()
            if self._context:
                await self._context.close()
            if self._browser:
                await self._browser.close()
            if self._playwright:
                await self._playwright.stop()
            self._page = None
            self._context = None
            self._browser = None
            self._playwright = None


_session: BrowserSession | None = None


def get_browser_session() -> BrowserSession:
    """Process-wide browser session."""

    global _session
    if _session is None:
        _session = BrowserSession()
    return _session
