# AGENTS.md — FastMCP + Playwright UI automation pattern

This document describes the **rules, architecture, and conventions** embodied by `apps/legalone-mcp/`. Use it as the reference when building **similar Python FastMCP servers** that automate a SaaS **web UI** (Playwright) because **no usable public API** exists for the target flows.

Concrete identifiers below match this repo’s modules, env vars, and tool names unless you are adapting the skeleton for another product (see [How to adapt for a new target system](#how-to-adapt-for-a-new-target-system)).

---

## Purpose and when to use this pattern

**Use this pattern when:**

- The MCP host (Cursor, Claude Desktop, Grok, etc.) needs **agent-callable tools** against a system that only exposes a **browser UI** (or API is unavailable, undocumented, or out of scope).
- You can accept **best-effort DOM automation** with tenant-specific selector tuning.
- You want **stdio FastMCP** (`legalone-mcp` entrypoint → `legalone_mcp.server:main`) with **structured JSON tool outputs** (Pydantic → `.model_dump()`).

**What Legal One MCP does (reference implementation):**

- `legalone_mcp/server.py` — thin FastMCP surface: `legalone_status`, `legalone_login`, `legalone_search`, `legalone_open`.
- `legalone/flows.py` — UI orchestration (login, search, open matter).
- `legalone/browser.py` — one Playwright session per process, `storage_state` persistence.
- `legalone/demo.py` — deterministic fakes when `LEGALONE_DEMO=1` (CI, pytest, smoke).

**Do not use this pattern when:** a stable official API covers the same operations with acceptable auth (see [Out of scope / anti-patterns](#out-of-scope--anti-patterns)).

---

## Non-negotiable rules (agent checklist)

Copy this checklist for every new `apps/<slug>/` FastMCP + UI automation demo.

- [ ] **Self-contained under `apps/<slug>/` only** — no new repo; respect monorepo scope in root `AGENTS.md`.
- [ ] **`PLAN.md` before implementation** — goal, MVP boundary, explicit outs, vertical-slice tasks (see `apps/legalone-mcp/PLAN.md`).
- [ ] **Python 3.11+**, **`pyproject.toml`**, **`pip install -e ".[dev]"`** — setuptools backend; console script for stdio MCP (e.g. `legalone-mcp = "legalone_mcp.server:main"`).
- [ ] **FastMCP + Pydantic structured outputs** — every tool returns `dict[str, Any]` from a model’s `.model_dump()` (or `NeedsCredentials.model_dump_for_tool()`).
- [ ] **Never log passwords or secret values** — log actions only (see `flows.perform_login`: “credentials supplied via tool/env, not logged”).
- [ ] **Missing credentials → structured prompt contract** — return `NeedsCredentials` (`status: needs_credentials`, `host_instructions`, `fields` with `secret` flags), **not** exceptions that might leak context. Server maps this in `legalone_login` via `isinstance(outcome, NeedsCredentials)`.
- [ ] **Optional secrets via env** — document `LEGALONE_USER` / `LEGALONE_PASSWORD`; never commit; prefer host re-prompt over MCP config files for passwords.
- [ ] **Document host re-prompt in FastMCP `instructions=`** — see `FastMCP(..., instructions=...)` in `legalone_mcp/server.py`.
- [ ] **`LEGALONE_DEMO=1` (or `<PREFIX>_DEMO=1`)** — skip browser; return deterministic data from a parallel `demo.py` module; log demo mode at startup in `main()`.
- [ ] **Configurable base URL + selector overrides** — tenant UIs diverge; defaults are placeholders (`LEGALONE_BASE_URL`, `LEGALONE_SEL_*`).
- [ ] **Session reuse** — Playwright `storage_state` path (`LEGALONE_STORAGE_STATE`, default `.legalone/storage_state.json`); load on context create, save after login and on close (`BrowserSession.save_storage_state`).
- [ ] **`TODO` markers** where DOM/routes are tenant-specific — see `legalone/flows.py`, `legalone/selectors.py`, `legalone/config.py` (`login_path`).
- [ ] **Tests** — demo mode (`tests/test_demo_mode.py`); credential prompt path without browser (`tests/test_credentials.py` calling `flows.perform_login`); **`get_settings.cache_clear()`** in fixtures after env changes.
- [ ] **Smoke script** — `scripts/smoke_demo.py` sets demo env and invokes the **same tool coroutines** as MCP (`legalone_status`, etc. from `legalone_mcp.server`).
- [ ] **`README.md`** — install, `playwright install chromium`, MCP host JSON, credential flow, env table.
- [ ] **PR validation (monorepo)** — demo PRs normally require screenshot + video; **docs-only PRs** may note exemption in the PR body (root `AGENTS.md`).

---

## Recommended layout

Mirror `apps/legalone-mcp/`:

```text
apps/<slug>/
  PLAN.md
  README.md
  AGENTS.md                 # this file (pattern reference)
  pyproject.toml
  .gitignore
  <domain>/                 # e.g. legalone/
    __init__.py
    config.py               # pydantic-settings, env_prefix
    models.py               # tool response + NeedsCredentials
    browser.py              # Playwright lifecycle
    selectors.py            # CSS/locators + LEGALONE_SEL_* overrides
    flows.py                # login, search, open, get_status
    demo.py                 # fake parallel of real outcomes
  <slug_mcp>/               # e.g. legalone_mcp/
    __init__.py
    server.py               # FastMCP tools only — thin adapters
  scripts/
    smoke_demo.py
  tests/
    test_demo_mode.py
    test_credentials.py
```

### Layering (dependency direction)

| Layer | Module(s) | Responsibility |
|-------|-----------|----------------|
| MCP surface | `legalone_mcp/server.py` | `@mcp.tool()` async functions; branch demo vs real; `.model_dump()` only |
| UI orchestration | `legalone/flows.py` | Sequences: status, login, search, open; returns models or `NeedsCredentials` |
| Locators | `legalone/selectors.py` | Central selectors; `os.getenv("LEGALONE_SEL_*", default)` |
| Browser | `legalone/browser.py` | Single `BrowserSession`, lock, launch Chromium, page timeout from settings |
| Contracts | `legalone/models.py` | `StatusResponse`, `LoginResponse`, `SearchResponse`, `OpenResponse`, `NeedsCredentials`, enums |
| Demo | `legalone/demo.py` | Same shapes as real flows, `demo_mode=True` where applicable |
| Config | `legalone/config.py` | `Settings(BaseSettings)`, `env_prefix="LEGALONE_"`, `@lru_cache get_settings()` |

**Rule:** Playwright calls live in `flows.py` (and `browser.py`), **not** duplicated inside every tool in `server.py`.

---

## Tool design conventions

### Few, high-value tools

Legal One exposes four tools — enough for an agent loop: **status → login (if needed) → search → open**. Avoid dozens of thin wrappers.

### Async tools; dict returns

All tools in `server.py` are `async def` and return `dict[str, Any]` for JSON serialization by FastMCP.

### Demo branch at tool entry

Pattern (repeat per tool):

```python
if _is_demo():
    return demo_data.demo_<action>(...).model_dump()
result = await flows.perform_<action>(...)
return result.model_dump()
```

Login additionally handles `NeedsCredentials` before success model dump.

### `legalone_login` signature

- Parameters: `username: str | None = None`, `password: str | None = None`.
- Resolution order in `flows.perform_login`: tool args → `settings.user` / `settings.password` (`LEGALONE_USER`, `LEGALONE_PASSWORD`).
- If still missing → `NeedsCredentials` (no browser launch required for that path — safe for unit tests).

### FastMCP server metadata

- `name="legalone-mcp"` (match package slug).
- `instructions=` must tell the host: when `legalone_login` returns `needs_credentials`, prompt the user and call again with parameters (mirror text in `NeedsCredentials.host_instructions`).

### Tool docstrings

One-line purpose for the host model; keep security notes in docstring body for login (env fallback, no password logging).

---

## Credential and security contract

### `NeedsCredentials` shape (`legalone/models.py`)

| Field | Purpose |
|-------|---------|
| `status` | Always `"needs_credentials"` |
| `message` | Short human-readable reason |
| `host_instructions` | Exact agent behavior (mention tool name `legalone_login`) |
| `env_alternative` | Points to `LEGALONE_USER` / `LEGALONE_PASSWORD` |
| `fields` | List of `{name, label, secret}` — `secret: true` for password |

Serialization: `model_dump_for_tool()` → same as `model_dump()` (explicit hook for clarity in server).

### Host prompt loop

1. Agent calls `legalone_login()` with no args and no env creds.
2. Tool returns JSON with `status: "needs_credentials"`.
3. Host asks user for username/password (respect `secret` on fields).
4. Host calls `legalone_login(username=..., password=...)`.
5. Server runs Playwright login; saves `storage_state`; returns `LoginResponse`.

### Logging and git hygiene

- **Do not** log `password`, raw `storage_state`, or `.env` contents.
- **`.gitignore`** must include: `.venv/`, `.env`, `.legalone/` (session dir), `__pycache__/`, `.pytest_cache/`, Playwright cache paths (see `apps/legalone-mcp/.gitignore`).
- MCP host config JSON: OK for `LEGALONE_BASE_URL`, `LEGALONE_HEADLESS`; **avoid** embedding passwords (README warns prefer prompting).

### Login response metadata

`LoginResponse` includes `credential_action`: `CredentialAction.PROVIDED` vs `USE_ENV` when login proceeds — helps agents audit how secrets were supplied without exposing values.

---

## Config contract

Implementation: `legalone/config.py` — `Settings` with `model_config = SettingsConfigDict(env_prefix="LEGALONE_", extra="ignore")`.

| Env variable | Settings field | Default / notes |
|--------------|----------------|-----------------|
| `LEGALONE_BASE_URL` | `base_url` | `https://br.legalone.thomsonreuters.com` — **placeholder; tenant must override** |
| `LEGALONE_HEADLESS` | `headless` | `true` |
| `LEGALONE_STORAGE_STATE` | `storage_state` | `.legalone/storage_state.json` |
| `LEGALONE_DEMO` | `demo` | `false`; set `1` for demo mode |
| `LEGALONE_USER` | `user` | optional |
| `LEGALONE_PASSWORD` | `password` | optional |
| `LEGALONE_LOGIN_PATH` | `login_path` | `/login` — TODO per tenant |
| `LEGALONE_NAVIGATION_TIMEOUT_MS` | `navigation_timeout_ms` | `60000` (field name inferred from `navigation_timeout_ms`; pydantic-settings maps env) |

**Singleton:** `get_settings()` is `@lru_cache` — tests **must** call `get_settings.cache_clear()` after `monkeypatch.setenv` / `delenv`.

**Selector env vars:** documented in README; defined in `legalone/selectors.py`:

- `LEGALONE_SEL_LOGIN_USER`, `LEGALONE_SEL_LOGIN_PASSWORD`, `LEGALONE_SEL_LOGIN_SUBMIT`
- `LEGALONE_SEL_LOGGED_IN` (comma-separated list → split in code)
- `LEGALONE_SEL_SEARCH`, `LEGALONE_SEL_SEARCH_SUBMIT`, `LEGALONE_SEL_SEARCH_RESULTS`
- `LEGALONE_SEL_MATTER_TITLE`

---

## Selector and tenant resilience

### Central module

All DOM strings live in `legalone/selectors.py` with comments: *Tenant builds differ — override via env or edit defaults.*

### Best-effort flows

- **Status:** try each logged-in marker selector; swallow invalid-selector errors per marker (`flows.get_status`).
- **Search:** if input missing, navigate to `base_url` and retry; return `SearchResponse` with `message` explaining missing selector or empty hits.
- **Open:** construct URL `{base_url}/matters/{matter_id}` — **TODO replace path** when tenant scheme known (`flows.perform_open`).

### First real login expectation

Document in README and PLAN: **first successful login against a real tenant usually requires selector and/or `login_path` tuning.** Keep `TODO` comments at SSO/multi-step branches (`perform_login`).

### Session detection

`detect_session_state(page_url, page_content_marker)` — URL heuristics (`login`, `signin`) plus marker presence → `SessionState` enum (`logged_in`, `needs_login`, `unknown`).

---

## Demo, test, and smoke

### What `LEGALONE_DEMO=1` must cover

Every MCP tool path in `server.py` must have a demo branch:

| Tool | Demo function | Notes |
|------|---------------|--------|
| `legalone_status` | `demo_status()` | `SessionState.DEMO`, `demo_mode=True` |
| `legalone_login` | `demo_login()` | simulated success |
| `legalone_search` | `demo_search(query)` | synthetic hits including query in title |
| `legalone_open` | `demo_open(matter_id)` | URL contains matter id |

Demo data uses fake host `demo.legalone.example` — never real tenant URLs.

### Pytest expectations

- **`tests/test_demo_mode.py`:** `LEGALONE_DEMO=1`; assert demo helpers (can test `demo.py` directly without MCP).
- **`tests/test_credentials.py`:** **no** `LEGALONE_DEMO`; unset user/password; `asyncio.run(flows.perform_login(...))` → `NeedsCredentials`, `host_instructions` mentions `legalone_login`.

Optional: import tool functions with demo env to integration-test server wiring (smoke script covers this).

### Smoke script

`scripts/smoke_demo.py`:

1. `os.environ.setdefault("LEGALONE_DEMO", "1")` before importing server tools.
2. `asyncio.run` loop over tool coroutines; print JSON — same code path as MCP.

Run: `LEGALONE_DEMO=1 python scripts/smoke_demo.py` (also documented in README).

### Playwright in CI

Default tests do **not** require Chromium. Real-browser E2E is manual or separate gated job unless you add opt-in markers.

---

## Implementation checklist (new SaaS UI integration)

Ordered steps for a **new** `apps/<slug>/` sibling of legalone-mcp:

1. **Write `PLAN.md`** — one-sentence goal, single-user MVP, explicit outs (no REST API fantasy, no TypeScript client if Python pattern applies), vertical slices mirroring legalone tasks.
2. **Scaffold `pyproject.toml`** — `fastmcp`, `playwright`, `pydantic`, `pydantic-settings`; `requires-python = ">=3.11"`; `[project.scripts]` → `<slug>-mcp = "<slug>_mcp.server:main"`.
3. **Add `.gitignore`** — venv, `.env`, storage dir, pytest/playwright caches.
4. **Implement `config.py`** — choose `env_prefix` (e.g. `ACME_`); placeholder `base_url`; `demo`, `storage_state`, credentials, timeouts.
5. **Implement `models.py`** — response models + `NeedsCredentials` (adapt field labels); enums for session state.
6. **Implement `selectors.py`** — defaults + `PREFIX_SEL_*` env overrides; TODO comments.
7. **Implement `browser.py`** — `BrowserSession` with lock, storage load/save, `get_browser_session()` singleton.
8. **Implement `demo.py`** — deterministic parallels for each tool outcome.
9. **Implement `flows.py`** — `get_status`, `perform_login`, core actions; return `NeedsCredentials` when creds missing; never log secrets.
10. **Implement `<slug>_mcp/server.py`** — FastMCP `instructions`, demo gate, tools calling flows/demo; `main()` → `mcp.run()`.
11. **Write `tests/`** — demo mode + credentials prompt; cache_clear fixtures.
12. **Write `scripts/smoke_demo.py`** — import tools from server module.
13. **Write `README.md`** — install, playwright chromium, env table, MCP JSON example, credential JSON example.
14. **Write `AGENTS.md`** — copy/adapt this file for the new slug.
15. **Manual tenant pass** — real login, tune selectors/env, record screenshot + video for feature PR (not necessarily for pure docs).

---

## Out of scope / anti-patterns

| Anti-pattern | Why |
|--------------|-----|
| Inventing REST endpoints the product does not ship | Legal One plan explicitly excludes REST; flows must match real UI |
| Hardcoding credentials in repo or MCP config | Use env or host prompt loop |
| Giant unstructured string tool returns | Breaks agent parsing; use Pydantic models |
| Playwright in every `@mcp.tool` without `flows` layer | Untestable, duplicated, hard to tune selectors |
| Skipping `PLAN.md` | Violates monorepo planning rule |
| TypeScript MCP client for this monorepo pattern | Sibling demos use Python FastMCP + editable install |
| Raising unhandled exceptions for missing passwords | Use `NeedsCredentials` structured response |
| Committing `storage_state.json` | Session cookies are secrets — `.legalone/` gitignored |
| Logging filled form values | Log URLs and steps only |

**Explicitly deferred** (from PLAN): selector auto-discovery, captcha/2FA, concurrent sessions, deep scraping beyond open/navigate.

---

## How to adapt for a new target system

Keep the **skeleton**; swap **domain-specific** pieces:

| Keep | Change |
|------|--------|
| `server.py` thin tool pattern + demo gate | Tool names and docstrings (`<prefix>_status`, etc.) |
| `browser.py` session manager | Optional: browser channel, viewport |
| `models.py` structure | Field names, enums, `NeedsCredentials` labels |
| `demo.py` pattern | Fake URLs and sample IDs for target domain |
| `tests/` structure | Env prefix in fixtures |
| `scripts/smoke_demo.py` pattern | Import path for new server module |

**Rename env prefix** — e.g. `LEGALONE_` → `ACME_` in `Settings.model_config.env_prefix` and all selector env vars.

**Replace URLs and routes** — `base_url`, `login_path`, matter URL template in `perform_open`, search UX in `perform_search`.

**Replace selectors** — new defaults in `selectors.py`; document overrides in README.

**Replace `FastMCP` name and `instructions`** — product-specific wording; keep credential loop semantics.

**Entrypoint** — new console script in `pyproject.toml`; MCP host JSON uses absolute path to `.venv/bin/<slug>-mcp`.

Reference files to diff against when cloning the pattern:

- `legalone_mcp/server.py` — tool list and demo branching
- `legalone/flows.py` — orchestration and TODO hooks
- `legalone/selectors.py` — env override idiom
- `legalone/models.py` — `NeedsCredentials` and response contracts
- `legalone/config.py` — pydantic-settings pattern
- `legalone/browser.py` — `storage_state` persistence
- `legalone/demo.py` — CI-safe fakes
- `scripts/smoke_demo.py` — smoke wiring
- `tests/test_credentials.py`, `tests/test_demo_mode.py` — minimal test bar

---

## Stack reference (legalone-mcp)

| Piece | Choice |
|-------|--------|
| MCP | `fastmcp>=2.0.0` |
| Browser | `playwright>=1.49.0`, Chromium |
| Types / config | `pydantic>=2.0.0`, `pydantic-settings>=2.0.0` |
| Packaging | setuptools, `pip install -e ".[dev]"` |
| Test | `pytest>=8.0.0`, `testpaths = ["tests"]` |

Run server: `legalone-mcp` or `python -m legalone_mcp.server` (stdio).

---

## Monorepo context

- Root `AGENTS.md`: Bun demos use `bun install && bun run dev`; Python MCP apps like this one are **self-contained under `apps/<slug>/`** with their own install/run docs in `README.md`.
- New **app** work: read `skills/project-planning/SKILL.md` for planning discipline; Python UI-automation demos still require `PLAN.md` at app root.
- Tracking bookmarks: update `tracking/seen-bookmarks.json` when scout workflow applies (not for this pattern doc alone).
