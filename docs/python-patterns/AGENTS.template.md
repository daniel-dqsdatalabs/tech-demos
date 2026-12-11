> **pt-BR:** Cole este arquivo na raiz do seu repositório Python independente; o corpo abaixo deve ser seguido pelo agente de código em inglês.

# AGENTS.md — Python project conventions

Follow these rules when adding or changing code in this repository.

**Monorepo note:** Cursor agents also use the **python-quality-gate** skill (`.cursor/skills/python-quality-gate/SKILL.md`), whose Phase 1 standards are kept in sync with this file via `scripts/sync-python-patterns-ref.sh`.

## Project shell

- Python **3.11+**, **`pyproject.toml`** with setuptools (`build-backend = "setuptools.build_meta"`).
- Use **uv** for dev workflow: `[dependency-groups] dev`, `[tool.uv] default-groups = ["dev"]`, and `uv.lock` committed when applicable.
- Install: `uv sync` (or `pip install -e ".[dev]"` in minimal environments).
- Console scripts in `[project.scripts]` pointing at thin entrypoints (`interface.py` or `*_mcp/server.py:main`).
- Write **`PLAN.md`** before substantial features: goal, MVP boundary, explicit outs, vertical-slice tasks.
- Write **`README.md`**: install, env table, run commands, credential/demo flags.

## Layout and layering

Dependency direction is **inward**:

| Layer | Responsibility |
|-------|----------------|
| `interface` / `*_mcp/server.py` | CLI, Gradio, or FastMCP — parse input, branch demo/dry-run, call service/flows, `.model_dump()` only |
| `service` / `flows.py` | Orchestration, business rules, return Pydantic models |
| `models.py` | Pydantic response contracts, enums, `NeedsCredentials`-style prompts |
| `config.py` | `pydantic-settings` + `env_prefix`, `@lru_cache get_settings()` |
| I/O modules | `browser.py`, `dataset.py`, HTTP clients — no tool decorators here |

**Do not** put Playwright, GPU training, or HTTP in every tool handler.

## Configuration

- Use `BaseSettings` with `SettingsConfigDict(env_prefix="<PREFIX>_", extra="ignore")`.
- Document every env var in README (table).
- Support **demo / dry-run** (`<PREFIX>_DEMO=1` or `<PREFIX>_DRY_RUN=1`) that skips expensive I/O and returns **labeled** synthetic or empty metrics — never fake loss or eval scores.
- After env changes in tests: `get_settings.cache_clear()`.

## Types and tool contracts

- Tool/CLI outputs: **Pydantic `BaseModel`**, serialized with `.model_dump()` (or `model_dump_for_tool()` for prompt contracts).
- Missing secrets: return a **`NeedsCredentials`** (or equivalent) model with `status`, `host_instructions`, `fields` (`secret: true` on passwords), **not** an unhandled exception.
- Use `str, Enum` for session/state fields when agents must branch.

## Security

- **Never log** passwords, API keys, or session storage files.
- Gitignore: `.venv/`, `.env`, session dirs, `.runs/`, checkpoints.
- Prefer host re-prompt over secrets in MCP config JSON.

## FastMCP (if applicable)

- `FastMCP(..., instructions=...)` must document the credential re-prompt loop.
- Each `@mcp.tool()`: `async def` → `dict[str, Any]`; demo gate at top; `isinstance(outcome, NeedsCredentials)` before success dump.
- Few, high-value tools (status → login → act).

## CLI (if applicable)

- `argparse` subcommands; merge CLI flags into `LabSettings` via `model_dump()` + override.
- JSON to stdout for machine-readable results; exit code `2` for structured credential prompts (optional).

## UI (Gradio, if applicable)

- Module-level `STATE: dict` for wizard steps; banner when demo mode is on.
- `raise gr.Error(...)` for user mistakes; delegate training/inference to `memo_lab`-style modules.

## GPU / hardware (if applicable)

- `detect_hardware()` → `gpu` vs `dry_run`; honor env force flag.
- Heavy imports (`torch`, `unsloth`) **inside** GPU functions, not at package import time.
- Optional extras: `[project.optional-dependencies].gpu`, `.inference`.

## Tests

- **pytest** under `tests/`; `testpaths = ["tests"]` in pyproject.
- Test demo/dry-run paths without browser/GPU.
- Test credential prompt path by calling **flows/service** directly (no MCP).
- Prefer **fakes** (`demo.py`, `DemoMemory`) over mocks for parallel code paths.
- Smoke script under `scripts/` that sets demo env **before** importing server tools.

## Logging

- `logging.getLogger(__name__)` in library code; basicConfig only in server entrypoint.
- Log URLs and steps, not secret field values.

## Docs fidelity

- When wrapping upstream guides or papers, include a **fidelity table** in README: what matches, what is shrunk, what is demo-only.

## Quality gate (mandatory before commit/PR)

From each Python **project root** (directory with its own `pyproject.toml`), run until **all four pass 100%**:

1. `uv run pytest -n auto -x -vv`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`

**Loop:** run all four → fix root causes → re-run all four from the start → repeat until green.

**Dev dependencies** (in `[dependency-groups] dev` and `[project.optional-dependencies] dev`):

- `pytest>=8.0.0`, `pytest-xdist>=3.6.0`, `ruff>=0.9.0`, `ty>=0.0.1a25`

**Minimum `pyproject.toml` tooling** (adjust `known-first-party` / excludes):

```toml
[dependency-groups]
dev = [
    "pytest>=8.0.0",
    "pytest-xdist>=3.6.0",
    "ruff>=0.9.0",
    "ty>=0.0.1a25",
]

[tool.uv]
default-groups = ["dev"]

[tool.ruff]
target-version = "py311"
line-length = 100
exclude = [".venv", "build", "dist"]

[tool.ruff.lint]
select = ["E4", "E7", "E9", "F", "I", "UP", "B"]

[tool.ruff.lint.isort]
known-first-party = ["your_package"]
```

Add `[tool.ty.src] exclude = [...]` for vendored trees when needed.

**No-weakening rules:** no skipping/deleting tests, no `xfail`, no blanket `# noqa` / `# type: ignore`, no loosening ruff/ty config or excluding app code to greenwash. Suppressions only for confirmed false positives or vendored code, with a one-line why comment.

## Checklist for a new feature

1. Update `PLAN.md` if scope changes.
2. Extend `models.py` contracts before wiring UI/MCP.
3. Implement service/flows; add demo/dry-run twin.
4. Wire interface layer last.
5. Tests + smoke script.
6. README env table and run instructions.
7. Run the **four quality-gate commands** until 100% pass.