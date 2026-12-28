# PLAN — webxtract-article-extractor

## Goal

Ship a single-user demo that runs the **real** npm `webxtract` (Node.js ES module) and the **real** Python `trafilatura` library on the same HTML, with measured wall-clock latency, via CLI and Gradio. No simulation, no fake extractor fallback, no fabricated metrics.

## Single-user MVP

- Paste raw HTML or fetch a live URL (`httpx`).
- One-click bundled messy HTML fixtures (inputs only — always executed live).
- Node bridge: `subprocess` → `node_runner/extract.mjs` → `webxtract.extract(html, { url, formats })`.
- Side-by-side `trafilatura` on identical HTML.
- CLI (`webxtract-demo`) + Gradio UI (default port **7863**).
- Real measured ms for both engines; honest setup errors if Node/`node_modules` missing.

## Explicitly out of scope

- Reimplementing or simulating `webxtract` in Python.
- Fake/demo dry-run extraction paths that invent text or timings.
- Batch crawling, auth-walled sites, headless browser rendering.
- Publishing a Python binding for `webxtract`.

## Vertical slices

1. **Contracts + config** — Pydantic models, `WEBXTRACT_*` settings, URL/HTML validation.
2. **Node bridge** — `node_runner/` with locked `webxtract`, JSON stdin/stdout, real latency.
3. **Trafilatura path** — same HTML → metadata + body + real latency.
4. **Fetch + fixtures** — `httpx` guards; 3 messy HTML samples under `data/fixtures/`.
5. **Orchestration** — service compares both engines; CLI + Gradio surfaces.
6. **Tests + quality gate** — unit + real e2e; pytest / ruff / ty 100% green.

## Stack

| Choice | Rationale |
|--------|-----------|
| uv + setuptools Python 3.11+ | Monorepo python-patterns |
| pydantic v2 + pydantic-settings | Typed contracts + env config |
| Node 20+ + npm `webxtract` ≥0.0.6 | Official package (Python unreleased) |
| trafilatura | Real HTML→article baseline |
| httpx | Bounded live URL fetch |
| Gradio 5 | Thin interactive UI |
| pytest + ruff + ty | Mandatory quality gate |

## Deferred

- Worker-pool batch API (`webxtract/batch`).
- YAML frontmatter toggle beyond CLI/UI formats.
- Persistent history / multi-user hosting.
