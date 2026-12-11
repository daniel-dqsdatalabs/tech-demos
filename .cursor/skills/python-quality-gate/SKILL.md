---
name: python-quality-gate
description: Run the project's quality gate from the repository root (pytest, ruff format, ruff check, ty check), fix every failure, and repeat until all checks pass 100%. Use after any code change, before a commit or PR, or when the user asks to validate or run pre-commit checks.
---

# Quality gate

The work is not done until all four checks pass with zero failures, errors or diagnostics.

## Checks

From the project root, run:

1. `uv run pytest -n auto -x -vv`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`

## Loop

1. Run all four checks and record which passed and which failed, with counts.
2. Report the failures briefly (check, file, rule or test, cause).
3. Fix them at the root cause:
   - Formatting: `uv run ruff format`.
   - Lint: `uv run ruff check --fix` for safe fixes, then fix the rest by hand.
   - Types: fix annotations and code so `ty` is clean.
   - Tests: fix the code, or the test if it asserts the wrong behavior; add tests when a project has none.
4. Re-run all four checks from the start, since a fix can break another check.
5. Repeat until all four pass 100%.

## Rules

- Never make a check pass by weakening it: no skipping or deleting tests, no `xfail`, no blanket `# noqa` or `# type: ignore`, no disabling rules or loosening the ruff/ty config, no excluding files. A suppression is allowed only for a confirmed false positive or third-party/vendored code, with a one-line comment saying why.
- Do not change application behavior just to satisfy a check; if a real fix would change behavior, call it out.
- Finish with a summary: the final pass status of each check (all must pass), what was fixed, and any justified suppressions.