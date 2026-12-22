# SmolSwarm-9B Demo — PLAN

## Goal

Run **real** [SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B) inference so a small team of agents collaborates on a shared message board, and compare that run to the **same model working alone** on the same math task — making the board, each agent’s posts, and both final answers visible side by side.

## Single-user MVP

**In scope**

- Local OpenAI-compatible serving of `HuggingFaceSwarms/SmolSwarm-9B-GGUF` (default `Q4_K_M`) via `llama-server` (`--jinja`, thinking disabled).
- Faithful collaboration protocol from the model card / [smol-swarm](https://github.com/huggingface/smol-swarm) `evaluation/specs/team.md`: shared board (`post` / `read` / `wait`), wake-up checklist, per-agent `answer.txt`, no central orchestrator deciding the answer.
- Team of **N agents** (default 3 for CPU budget; configurable up to 4) on one short math problem.
- **Solo baseline**: one agent, same problem and token budget, no board tools.
- Gradio UI: live/recorded board, per-agent contributions, swarm vs solo answers, timings, mode banner (`live` vs labeled `replay`).
- Replay fallback only from a **real recorded** JSON run when weights/runtime are unavailable — never fabricated scores or text.
- `pytest` + ruff + ty quality gate; `uv` project layout matching `docs/python-patterns`.

**Out of scope**

- Full Legion / HF Sandboxes / Harbor eval suite, AoPS-400 or SmallMath-600 sweeps, pi-swarm / Node Pi harness, GPU Jobs, training / FineSwarms distillation.

## Outcome-oriented tasks

1. Scaffold `apps/smolswarm-9b/` (uv/`pyproject.toml`, package, Gradio entry, README).
2. Implement board + agent loop + solo baseline against OpenAI-compatible chat + tools.
3. Manage `llama-server` lifecycle (download GGUF if needed, start/health-check, stop).
4. Gradio: run comparison, show board + side-by-side results, clear live/replay labeling.
5. Record one real CPU comparison into `data/recorded_run.json` for replay fallback; wire demo mode.
6. Tests for board semantics, protocol prompts, replay honesty, config; quality gate green.
7. Screenshot + video of running UI; update `tracking/seen-bookmarks.json`; open PR.

## Stack

| Piece | Rationale |
|-------|-----------|
| Python 3.11+ / uv | Repo Python pattern; owner asked Python-only |
| Gradio 5 | Sibling demos (`memo`, `unsloth-gguf-training`) |
| pydantic + pydantic-settings | Contracts + `SMOLSWARM_*` env |
| openai SDK | Talk to llama-server `/v1` |
| llama.cpp `llama-server` | Official local path for SmolSwarm GGUF; Jinja chat template |
| Hugging Face Hub | Download `SmolSwarm-9B-GGUF` weights |

## Deferred

- Parallel slots (`-np 4`) and 64k context: need more RAM/GPU than a typical CPU VM.
- Exact Legion sandbox tools (`bash`/`edit`/`write` in containers): demo uses a Python interpreter tool + board tools sufficient for short math checks.
- Large-benchmark plots from the blog: out of MVP; README fidelity table points to official numbers.
