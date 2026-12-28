# webxtract article extractor

Side-by-side demo of the **real** npm [`webxtract`](https://github.com/taehnkim/webxtract) package (Node.js 20+) and the **real** Python [`trafilatura`](https://github.com/adbar/trafilatura) library on the same HTML.

**No simulation.** If Node.js or `node_runner/node_modules` is missing, the app fails with actionable setup instructions instead of inventing extraction results or timings.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Node.js **20+** and npm

## Setup

From this directory (`apps/webxtract-article-extractor/`):

```bash
# Python deps (includes trafilatura, Gradio, httpx, pydantic)
uv sync

# Real webxtract Node bridge
cd node_runner && npm ci && cd ..
```

Verify Node setup:

```bash
node --version   # v20+
test -d node_runner/node_modules/webxtract && echo webxtract installed
```

## CLI

```bash
# Bundled messy HTML sample (executed live)
uv run webxtract-demo --fixture messy-blog --compare

# Local HTML file
uv run webxtract-demo --html-file ./data/fixtures/news-with-chrome.html

# Live URL fetch
uv run webxtract-demo --url 'https://example.com/article'

# Formats: text, markdown, html
uv run webxtract-demo --fixture docs-with-sidebar --formats text,markdown

uv run webxtract-demo --list-fixtures
```

JSON is printed to stdout. Exit codes: `0` ok, `1` extractor error, `2` validation, `3` setup.

## Gradio UI

Default port **7863** (`WEBXTRACT_GRADIO_PORT`):

```bash
uv run webxtract-ui
# or: uv run python app.py   # thin wrapper around webxtract_lab.ui
```

Open `http://127.0.0.1:7863`. Paste HTML, pick a sample HTML fixture, or fetch a URL. Inspect real `webxtract` metadata/confidence/body/markdown next to `trafilatura`, with measured latencies.

## Environment

| Variable | Default | Meaning |
|----------|---------|---------|
| `WEBXTRACT_GRADIO_PORT` | `7863` | Gradio port |
| `WEBXTRACT_GRADIO_HOST` | `127.0.0.1` | Gradio bind host |
| `WEBXTRACT_NODE_BIN` | `node` | Node executable |
| `WEBXTRACT_NODE_RUNNER_DIR` | `./node_runner` | Bridge package dir |
| `WEBXTRACT_FIXTURES_DIR` | `./data/fixtures` | Sample HTML inputs |
| `WEBXTRACT_FETCH_TIMEOUT_SECONDS` | `20` | Live URL timeout |
| `WEBXTRACT_FETCH_MAX_BYTES` | `5000000` | Max download size |
| `WEBXTRACT_USER_AGENT` | project UA | HTTP User-Agent |
| `WEBXTRACT_NODE_TIMEOUT_SECONDS` | `60` | Node runner timeout |

## Sample HTML fixtures

Bundled under `data/fixtures/` as **inputs only** — always executed through the real engines:

| Id | Description |
|----|-------------|
| `messy-blog` | Blog post with nav, ads, related widgets |
| `news-with-chrome` | News page with cookie banner, modal, comments |
| `docs-with-sidebar` | Docs shell with TOC, code, footnotes |

## Fidelity

| Piece | Behavior |
|-------|----------|
| `webxtract` | Official npm package via `node_runner/extract.mjs` (`extract(html, { url, formats })`) |
| `trafilatura` | Official PyPI library (`bare_extraction` / `extract`) on the same HTML |
| Latency | Wall-clock ms measured around each real call (plus webxtract `parseTime` when present) |
| Demo/dry-run extractor | **Not implemented** — would violate the product requirement |

## Quality gate

```bash
uv run pytest -n auto -x -vv
uv run ruff format --check
uv run ruff check
uv run ty check
```

## Layout

```text
apps/webxtract-article-extractor/
  PLAN.md
  README.md
  app.py                 # thin Gradio launcher
  webxtract_lab/         # config, models, service, CLI, Gradio UI, bridges
  node_runner/           # package.json + extract.mjs (real webxtract)
  data/fixtures/         # messy HTML samples
  tests/
```
