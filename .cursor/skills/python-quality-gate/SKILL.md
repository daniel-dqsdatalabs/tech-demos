---
name: python-quality-gate
description: Run the project's quality gate from the repository root (pytest, ruff format --check, ruff check, ty check) and report which passed or failed. Use after any code change, before a commit or PR, or when the user asks to validate or run pre-commit checks.
---

# Quality gate

From the project root, run:

1. `uv run pytest -n auto -x -vv`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`

Summarize which checks passed and which failed. Report failures before proposing fixes.