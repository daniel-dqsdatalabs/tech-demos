# MeMo Lab — PLAN

## Goal

Single-user **Python** demo of [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) — encode a small document corpus into a dedicated **Memory model** (weights, not a vector index), then answer questions via a **frozen Executive** that queries Memory through MeMo’s structured multi-turn protocol.

## Single-user MVP

**In scope**

- Ingest `.txt`, `.md`, `.pdf` (plus bundled samples under `data/`)
- Simplified **reflection QA synthesis** (sentence facts, entity-surfacing, light cross-document pairs) inspired by the paper’s five-step pipeline — no vLLM Generator at demo scale
- Train or load a tiny **Memory model** (`distilgpt2` SFT on CPU with few steps) or **DEMO MODE** adapter when `MEMO_DEMO_MODE=1`
- **Frozen Executive**: three-stage protocol (grounding → entity ID → synthesis) using rule-based decomposition + optional `flan-t5-small` text fusion (weights never updated on corpus)
- Gradio UI: load docs → synthesize QA → train/load memory → ask questions with stage-by-stage trace
- README with paper/repo links, install, limits vs RAG
- Smoke script for synthesis → train → query path

**Out of scope**

- Full paper reproduction (Qwen2.5-32B Generator, 14B Memory, DeepSpeed, model merging)
- Vector DB, chunk retrieval, proprietary API-required flows
- Multi-user auth, continual merging across large corpora

## Outcome-oriented tasks (vertical slices)

1. **Scaffold** — `pyproject.toml`, `memo_lab/`, `app.py`, sample `data/`
2. **Ingestion** — `documents.py` + PDF text extraction
3. **Synthesis** — `synthesis.py` reflection QA from corpus
4. **Memory** — `memory.py` SFT + checkpoint save/load; DEMO parametric fallback
5. **Executive** — `executive.py` structured multi-turn over Memory
6. **UI** — Gradio end-to-end with mode banner and traces
7. **Validate** — `scripts/smoke_test.py`, screenshot + video for PR

## Stack

| Piece | Choice | Why |
|-------|--------|-----|
| Runtime | Python 3.11+ | Owner preference; ML ecosystem |
| UI | Gradio | Matches `apps/gemma-270m-lab` |
| Memory SFT | `transformers` + `distilgpt2` | Small LM fits CPU few-step SFT |
| Executive | Heuristics + `google/flan-t5-small` (frozen) | Black-box-style orchestration without finetuning on corpus |
| PDF | `pypdf` | Lightweight extraction |
| DEMO fallback | In-memory QA scorer | Fast CPU path when training is skipped |

## Deferred

- Optional `peft` LoRA on larger Memory bases (GPU README path)
- Hooking official [arunv3rma/MeMo](https://github.com/arunv3rma/MeMo) synthesis scripts + vLLM
- OpenAI/Gemini as Executive for closed-book fidelity

## Success criteria

- `pip install -e . && python app.py` from `apps/memo/`
- User loads sample docs, trains/loads memory, gets an answer with visible MeMo stages
- No vector store or chunk retrieval in code paths
- PR includes screenshot + video