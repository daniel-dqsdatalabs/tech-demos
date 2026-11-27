# MeMo Lab

Interactive demo of **[MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156)** (MIT / arXiv:2605.15156) — knowledge is **internalized in a small Memory model’s weights**, and a **frozen Executive LLM** answers user questions by querying Memory through a **structured multi-turn protocol**. **No vector database. No chunk retrieval.**

## Sources

| Resource | Link |
|----------|------|
| Paper | https://arxiv.org/abs/2605.15156 |
| Official code | https://github.com/arunv3rma/MeMo |
| Project blog | https://arunv3rma.github.io/blogs/memo/ |
| Bookmark | https://x.com/i/status/2125859848965534161 |

## What this demo implements

| MeMo component (paper) | This demo |
|--------------------------|-----------|
| 5-step reflection QA synthesis (Generator LLM) | **Simplified** rule-based synthesis from sentences / entities / cross-doc pairs |
| Memory model SFT on reflections (§4.2) | **`distilgpt2`** few-step CPU SFT, or **DEMO MODE** parametric QA table |
| Frozen Executive (§4.4) | **Heuristic** sub-query decomposition + optional frozen **`google/flan-t5-small`** synthesis |
| Structured stages: grounding → entity ID → answer seeking | **Implemented** with visible trace in the UI |
| Model merging, vLLM, 14B Memory | **Out of scope** (see official repo) |

Set `MEMO_DEMO_MODE=0` to run real (slow) Memory SFT on CPU. The UI checkbox mirrors this flag on startup.

## MeMo vs RAG (limits of this demo)

| | **RAG** | **MeMo (idea)** | **This CPU demo** |
|---|---------|-----------------|-------------------|
| Knowledge store | Vector index + chunks | Memory model parameters | DEMO table or tiny GPT-2 SFT |
| Inference | Retrieve then read | EM queries MEM | Same protocol, small models |
| Corpus scaling | Index grows | MEM size fixed | Toy corpora only |
| Cross-doc reasoning | Depends on retrieval | Reflection training | Heuristic synthesis only |
| Production fidelity | Mature tooling | Paper benchmarks on Qwen/Gemini | Educational prototype |

## Requirements

- Python 3.11+
- CPU-only VM is supported (default **DEMO MODE**)

## Install & run

```bash
cd apps/memo
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python app.py
```

Open http://localhost:7861

### Smoke test

```bash
cd apps/memo
MEMO_DEMO_MODE=1 python scripts/smoke_test.py
```

## GPU / full-fidelity path (not shipped)

To approach the paper setup:

1. Use the official [arunv3rma/MeMo](https://github.com/arunv3rma/MeMo) `data_synthesis_pipeline` with a capable Generator (e.g. Qwen2.5-32B-Instruct via vLLM).
2. SFT a 1.5B–14B Memory model with their `sft_training` scripts (DeepSpeed).
3. Run `evaluation_pipeline/structured_multi_turn` with separate EM and MEM vLLM servers.

This app is a **small, self-contained illustration** of the training/inference split and the no-retrieval property—not a reproduction of paper scores.

## Sample data

Bundled under `data/`:

- `memo_product_en.md` — English product brief
- `politica_pt-br.txt` — Portuguese internal policy text

## Project layout

```
apps/memo/
├── app.py                 # Gradio UI
├── memo_lab/
│   ├── synthesis.py       # Reflection QA (simplified)
│   ├── memory.py          # Memory SFT / DEMO
│   ├── executive.py       # Frozen EM protocol
│   └── documents.py       # Ingestion
├── data/
├── scripts/smoke_test.py
├── pyproject.toml
└── PLAN.md
```

## Citation

```bibtex
@article{quek2026memo,
  title   = {MeMo: Memory as a Model},
  author  = {Quek, Ryan Wei Heng and others},
  journal = {arXiv preprint arXiv:2605.15156},
  year    = {2026}
}
```