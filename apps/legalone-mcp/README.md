# LegalOne MCP

Python [FastMCP](https://github.com/jlowin/fastmcp) server that automates **Thomson Reuters Legal One** through the **web UI** (Playwright). There is no public Legal One API for these flows.

## Requirements

- Python 3.11+
- Chromium via Playwright

## Install

```bash
cd apps/legalone-mcp
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
playwright install chromium
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LEGALONE_BASE_URL` | `https://br.legalone.thomsonreuters.com` | **Set this to your tenant URL** (Brazil default is a placeholder). |
| `LEGALONE_HEADLESS` | `true` | Run browser headless. |
| `LEGALONE_STORAGE_STATE` | `.legalone/storage_state.json` | Session cookies for reuse. |
| `LEGALONE_USER` / `LEGALONE_PASSWORD` | — | Optional env credentials (never commit). |
| `LEGALONE_DEMO` | `0` | `1` = no browser; tools return fake structured data. |
| `LEGALONE_SEL_*` | see `legalone/selectors.py` | Override DOM selectors per tenant. |

Login path default: `/login` (`LEGALONE_LOGIN_PATH` via settings `login_path` — set in env as `LEGALONE_LOGIN_PATH`).

## Run MCP server (stdio)

```bash
export LEGALONE_DEMO=1   # optional smoke without browser
legalone-mcp
```

Or:

```bash
python -m legalone_mcp.server
```

### Cursor / Grok MCP config

Add a custom MCP server pointing at the installed command:

```json
{
  "mcpServers": {
    "legalone": {
      "command": "/absolute/path/to/apps/legalone-mcp/.venv/bin/legalone-mcp",
      "env": {
        "LEGALONE_BASE_URL": "https://YOUR-TENANT.legalone.thomsonreuters.com",
        "LEGALONE_HEADLESS": "true"
      }
    }
  }
}
```

Do **not** put passwords in the config file unless you use a secrets manager. Prefer prompting.

## Credential prompting

When `legalone_login` is called without username/password and env vars are unset, the tool returns:

```json
{
  "status": "needs_credentials",
  "host_instructions": "Ask the user for ...",
  "fields": [
    {"name": "username", "secret": false},
    {"name": "password", "secret": true}
  ]
}
```

The MCP host (Cursor, Grok, etc.) should ask the user, then call `legalone_login` again with `username` and `password` arguments. The server does **not** log password values.

## Tools

| Tool | Purpose |
|------|---------|
| `legalone_status` | Session state and current URL |
| `legalone_login` | Sign in via UI |
| `legalone_search` | Search matters/clients (selector-dependent) |
| `legalone_open` | Navigate to matter/case by id |

## Demo / smoke

```bash
LEGALONE_DEMO=1 python scripts/smoke_demo.py
pytest
```

## Tenant UI differences

Selectors and routes live in `legalone/selectors.py` and `legalone/flows.py` with **TODO** comments. After first login against your tenant, adjust env overrides or defaults.

## Out of scope

REST API integration, full enterprise SSO, TypeScript client.
