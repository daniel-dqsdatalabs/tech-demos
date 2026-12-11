# AGENTS.md

Sticky tech-demos monorepo. Do not create a new repository per demo.

## Rules

- **Pre-commit quality gate (mandatory):** After any code change and before every commit or PR, run the **python-quality-gate** skill (`.cursor/skills/python-quality-gate/SKILL.md`) from the project root of each app you touched (`apps/<name>/` is a project root). Include the pass/fail summary in the PR description.
- **Runtime:** Bun (package manager + scripts).
- **Scope:** Only add/update the assigned `apps/<slug>/` directory (plus monorepo scaffold when explicitly asked).
- **Planning:** Read and follow `skills/project-planning/SKILL.md` before implementing a new app. Write `apps/<slug>/PLAN.md` first.
- **Self-contained apps:** Each app must run with `bun install && bun run dev` from its own directory.
- **bunfig:** Every Bun project needs `bunfig.toml` with `[install] minimumReleaseAge = 259200` before install/add.
- **Validation:** Every demo PR must include **at least one screenshot AND at least one video** of the running app. Not optional.
- **Tracking:** Update `tracking/seen-bookmarks.json` when proposing/approving/skipping scout picks.