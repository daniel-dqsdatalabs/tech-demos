---
name: python-quality-gate
description: Two-phase Python workflow — Phase 1 implementation standards (layout, layering, Pydantic contracts, secrets, demo/dry-run honesty) from references/python-patterns.md; Phase 2 quality gate (uv pytest, ruff format/check, ty check) until 100% pass. Use before commits/PRs and after any Python code change.
---

# python-quality-gate

Work in **two phases**. Phase 1 is not optional when writing or reviewing Python. Phase 2 must reach **100%** on all four checks before a commit or PR.

**Phase 1 canonical source:** `docs/python-patterns/AGENTS.template.md` (synced copy: [references/python-patterns.md](references/python-patterns.md) — refresh with `scripts/sync-python-patterns-ref.sh` if the template changed).

For narrative depth, see `docs/python-patterns/GUIDE.md`.

---

## Phase 1 — Standards (before, during, and after code)

### When to apply

- Before scaffolding or editing Python under any app directory (`apps/<slug>/`) or `docs/python-patterns/skeleton/`.
- While implementing features (not only at the end).
- **After** the code change: review the **diff** against the checklist below and fix deviations before starting Phase 2.

### Read first

Open [references/python-patterns.md](references/python-patterns.md) (same content as `docs/python-patterns/AGENTS.template.md`).

### Diff-review checklist (abbreviated)

| Area | Verify in the diff |
|------|-------------------|
| Layout | Thin interface (`*_mcp/server.py`, `cli.py`, `app.py`); logic in `flows` / `service`; models in `models.py` |
| Config | `pydantic-settings` or documented env helpers; `get_settings.cache_clear()` in tests when env changes |
| Contracts | Pydantic `.model_dump()` at boundaries; `NeedsCredentials`-style for missing secrets |
| Security | No password/API key logging; session dirs gitignored |
| Demo / dry-run | Labeled payloads; **no fake** loss or eval metrics in dry-run |
| Tests | Offline paths; fakes over heavy mocks; smoke sets demo env before server imports |
| Docs | README env table; `PLAN.md` if scope changed; fidelity table when wrapping upstream |

If Phase 1 fails, fix the code and re-review the diff. Then proceed to Phase 2.

---

## Phase 2 — Quality gate (fix-and-loop)

The work is not done until all four checks pass with zero failures, errors, or diagnostics.

### Where to run

From each touched Python **project root** (directory containing that app’s `pyproject.toml`), e.g. `apps/legalone-mcp/`, `apps/memo/`, `apps/gemma-270m-lab/`, `docs/python-patterns/skeleton/`.

### Checks

1. `uv run pytest -n auto -x -vv`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`

### Loop

1. Run all four checks and record which passed and which failed, with counts.
2. Report the failures briefly (check, file, rule or test, cause).
3. Fix them at the root cause:
   - Formatting: `uv run ruff format`.
   - Lint: `uv run ruff check --fix` for safe fixes, then fix the rest by hand.
   - Types: fix annotations and code so `ty` is clean.
   - Tests: fix the code, or the test if it asserts the wrong behavior; add tests when a project has none.
4. Re-run all four checks from the start, since a fix can break another check.
5. Repeat until all four pass 100%.

### Rules

- Never make a check pass by weakening it: no skipping or deleting tests, no `xfail`, no blanket `# noqa` or `# type: ignore`, no disabling rules or loosening the ruff/ty config, no excluding files. A suppression is allowed only for a confirmed false positive or third-party/vendored code, with a one-line comment saying why.
- Do not change application behavior just to satisfy a check; if a real fix would change behavior, call it out.
- Finish with a summary: the final pass status of each check (all must pass), what was fixed, and any justified suppressions.

---

## Monorepo PR expectation

Include the final all-green summary table for every touched Python project in the PR description. Root `AGENTS.md` requires **python-quality-gate** to pass 100% before merge.