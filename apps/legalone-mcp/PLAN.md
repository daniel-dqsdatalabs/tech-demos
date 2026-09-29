# LegalOne MCP — MVP Plan

## Goal

Ship a self-contained Python FastMCP server that drives Thomson Reuters Legal One through the web UI (Playwright), exposing tools agents can call for status, login, search, and open matter/case.

## Single-user MVP

- One browser session per MCP server process, session persisted via Playwright `storage_state`.
- Configurable tenant base URL and DOM selectors (defaults + env overrides); TODO markers where UIs diverge.
- Credential flow: env vars or tool arguments; otherwise structured `needs_credentials` response for the host to prompt the user (no secrets in logs).

## Explicitly out of scope

- Legal One REST API, full SSO flows, multi-tenant routing, TypeScript client.

## Tasks (vertical slices)

1. **Project shell** — `pyproject.toml`, package layout, stdio entrypoint, `.gitignore`.
2. **Config + models** — Pydantic tool responses, env-based settings (base URL, headless, storage path, demo flag).
3. **Demo mode** — `LEGALONE_DEMO=1` returns deterministic fake data (CI/smoke).
4. **Browser layer** — Playwright lifecycle, storage state load/save, status detection (best-effort).
5. **UI flows** — login, search, open in `legalone/` with documented selectors.
6. **MCP tools** — `legalone_status`, `legalone_login`, `legalone_search`, `legalone_open`.
7. **Docs + validation** — README (install, playwright, Cursor MCP config, credential prompting), smoke script, screenshot + video for PR.

## Stack

| Piece | Choice | Rationale |
|-------|--------|-----------|
| MCP | FastMCP | Minimal stdio server + tool decorators |
| Browser | Playwright | Required for UI-only Legal One |
| Config/types | Pydantic + pydantic-settings | Structured tool outputs |
| Packaging | setuptools + `pip install -e .` | Matches sibling Python demo in monorepo |

## Deferred

- Selector auto-discovery, captcha/2FA handling, concurrent sessions, matter detail scraping beyond open/navigate.
