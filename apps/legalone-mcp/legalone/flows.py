"""Legal One UI flows: login, search, open matter."""

from __future__ import annotations

import logging
import re

from legalone import selectors as sel
from legalone.browser import BrowserSession, get_browser_session
from legalone.config import Settings, get_settings
from legalone.models import (
    CredentialAction,
    LoginResponse,
    NeedsCredentials,
    OpenResponse,
    SearchHit,
    SearchResponse,
    SessionState,
    StatusResponse,
)

logger = logging.getLogger(__name__)


def _login_url(settings: Settings) -> str:
    base = settings.base_url.rstrip("/")
    path = settings.login_path if settings.login_path.startswith("/") else f"/{settings.login_path}"
    return f"{base}{path}"


async def detect_session_state(page_url: str, page_content_marker: bool) -> SessionState:
    if page_content_marker:
        return SessionState.LOGGED_IN
    lowered = page_url.lower()
    if "login" in lowered or "signin" in lowered or "sign-in" in lowered:
        return SessionState.NEEDS_LOGIN
    return SessionState.UNKNOWN


async def get_status(session: BrowserSession | None = None) -> StatusResponse:
    settings = get_settings()
    browser = session or get_browser_session()
    page = await browser.get_page()
    if page.url in ("about:blank", ""):
        await page.goto(settings.base_url, wait_until="domcontentloaded")
    markers = sel.SEL_LOGGED_IN_MARKERS
    logged_in = False
    for selector in markers:
        selector = selector.strip()
        if not selector:
            continue
        try:
            if await page.locator(selector).first.count() > 0:
                logged_in = True
                break
        except Exception:  # noqa: BLE001 — selector may be invalid for tenant
            continue
    state = await detect_session_state(page.url, logged_in)
    return StatusResponse(
        state=state,
        current_url=page.url,
        message=None
        if state != SessionState.UNKNOWN
        else "Could not confirm login; try legalone_login.",
    )


async def perform_login(
    username: str | None,
    password: str | None,
    session: BrowserSession | None = None,
) -> LoginResponse | NeedsCredentials:
    settings = get_settings()
    user = username or settings.user
    pwd = password or settings.password

    if not user or not pwd:
        return NeedsCredentials(
            message="Legal One credentials were not provided.",
            host_instructions=(
                "Ask the user for their Legal One username and password, then call "
                "legalone_login again with username and password parameters. "
                "Do not store passwords in chat logs longer than necessary."
            ),
        )

    browser = session or get_browser_session()
    page = await browser.get_page()
    login_url = _login_url(settings)
    logger.info("Opening Legal One login page (credentials supplied via tool/env, not logged).")
    await page.goto(login_url, wait_until="domcontentloaded")

    # TODO: Some tenants use multi-step or SSO — add branch here when documented.
    await page.locator(sel.SEL_LOGIN_USERNAME).first.fill(user)
    await page.locator(sel.SEL_LOGIN_PASSWORD).first.fill(pwd)
    await page.locator(sel.SEL_LOGIN_SUBMIT).first.click()

    await page.wait_for_load_state("domcontentloaded")
    await browser.save_storage_state()

    status = await get_status(browser)
    success = status.state == SessionState.LOGGED_IN
    action = CredentialAction.PROVIDED if username and password else CredentialAction.USE_ENV
    return LoginResponse(
        success=success,
        state=status.state,
        current_url=status.current_url,
        message="Login flow completed."
        if success
        else "Login submitted; session state unclear — check selectors/SSO.",
        credential_action=action,
    )


async def perform_search(query: str, session: BrowserSession | None = None) -> SearchResponse:
    settings = get_settings()
    browser = session or get_browser_session()
    page = await browser.get_page()
    status = await get_status(browser)
    if status.state == SessionState.NEEDS_LOGIN:
        return SearchResponse(
            query=query,
            hits=[],
            message="Not logged in. Call legalone_login first.",
        )

    # TODO: Tenant may use a dedicated search route instead of global search bar.
    search = page.locator(sel.SEL_SEARCH_INPUT).first
    if await search.count() == 0:
        await page.goto(settings.base_url, wait_until="domcontentloaded")

    if await search.count() == 0:
        return SearchResponse(
            query=query,
            hits=[],
            message="Search input not found — set LEGALONE_SEL_SEARCH for your tenant.",
        )

    await search.fill(query)
    submit = page.locator(sel.SEL_SEARCH_SUBMIT).first
    if await submit.count() > 0:
        await submit.click()
    else:
        await search.press("Enter")

    await page.wait_for_load_state("domcontentloaded")

    hits: list[SearchHit] = []
    rows = page.locator(sel.SEL_SEARCH_RESULTS)
    count = min(await rows.count(), 20)
    for i in range(count):
        row = rows.nth(i)
        text = (await row.inner_text()).strip()
        href = await row.get_attribute("href")
        if not href:
            link = row.locator("a").first
            if await link.count() > 0:
                href = await link.get_attribute("href")
        matter_id = _extract_id(text, href)
        hits.append(
            SearchHit(
                id=matter_id,
                title=text.split("\n")[0][:200] if text else matter_id,
                kind="matter",
                url=href,
                snippet=text[:300] if text else None,
            )
        )

    return SearchResponse(
        query=query, hits=hits, message=None if hits else "No results matched selectors."
    )


async def perform_open(matter_id: str, session: BrowserSession | None = None) -> OpenResponse:
    settings = get_settings()
    browser = session or get_browser_session()
    page = await browser.get_page()
    status = await get_status(browser)
    if status.state == SessionState.NEEDS_LOGIN:
        return OpenResponse(
            success=False,
            matter_id=matter_id,
            message="Not logged in. Call legalone_login first.",
        )

    # TODO: Replace path pattern when tenant URL scheme is known.
    base = settings.base_url.rstrip("/")
    target = f"{base}/matters/{matter_id}"
    await page.goto(target, wait_until="domcontentloaded")

    title = None
    title_loc = page.locator(sel.SEL_MATTER_TITLE).first
    if await title_loc.count() > 0:
        title = (await title_loc.inner_text()).strip()

    return OpenResponse(
        success=True,
        matter_id=matter_id,
        title=title,
        current_url=page.url,
        message=None,
    )


def _extract_id(text: str, href: str | None) -> str:
    if href:
        match = re.search(r"/(?:matters|cases|clients)/([^/?#]+)", href, re.I)
        if match:
            return match.group(1)
    token = text.split()[0] if text else "unknown"
    return token[:64]
