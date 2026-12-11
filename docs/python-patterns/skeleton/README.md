# Pattern skeleton

Minimal installable package that mirrors layering from `docs/python-patterns/GUIDE.md`.

```bash
uv sync
uv run pytest -n auto -x -vv
uv run ruff format --check && uv run ruff check && uv run ty check
pattern-skeleton greet --dry-run
```