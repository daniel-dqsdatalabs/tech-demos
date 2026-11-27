# MeMo Lab (paper-faithful)

[MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156) demo with the **official MIT implementation vendored** at `vendor/memo-upstream` (commit [`a679d322`](https://github.com/arunv3rma/MeMo/tree/a679d322cf7723185f14603a67595bf0bdf98c69), MIT license). See `vendor/THIRD_PARTY.md`.

**Default path:** Generator LLM synthesis → **Qwen2.5-1.5B-Instruct** LoRA Memory → **frozen Executive** structured multi-turn protocol. **No vector DB, no chunk retrieval.**

`MEMO_DEMO_MODE=1` enables a **heuristic offline fallback** only (not paper-faithful).

## Fidelity table

| Component | Paper / official repo | This app |
|-----------|----------------------|----------|
| Reflection QA (§4.1) | 5-step `data_synthesis_pipeline/` + Qwen2.5-32B Generator (vLLM) | **Same step scripts** via `--use_openai` + `MEMO_SYNTH_*`; or cached `data/cached/sample_reflection_qa.json` |
| Memory SFT (§4.2) | Qwen2.5-1.5B–14B; paper tables use **14B**; smallest **1.5B** in `run_sft_lora.sh` | **1.5B LoRA** (`r=8`, `α=16`, `lr=2e-4`, 3 epochs) via upstream `sft_lora_pipeline.py` |
| Executive (§4.4) | Structured multi-turn in `eval_*_structured_multi_step.py` | **Same** `process_single_question` + `general_eval_prompt_utils.py` |
| Evaluation | DeepEval + full NQA/BCP/MSQ | **`scripts/eval_toy_nqa.py`** on 2 questions only (exact match) — **not** comparable to paper % |
| vLLM / multi-GPU | Required at scale | **Documented**; `MEMO_TINY` + CPU for smoke only |

## Environment variables

| Variable | Role |
|----------|------|
| `MEMO_SYNTH_BASE_URL` | OpenAI-compatible base URL for **Generator** (synthesis steps) |
| `MEMO_SYNTH_API_KEY` | API key for synthesis |
| `MEMO_SYNTH_MODEL` | Generator model id (e.g. `gpt-4o-mini`) |
| `MEMO_EXEC_API_KEY` | Executive LLM key (defaults to synth key) |
| `MEMO_EXEC_BASE_URL` | Executive base URL (defaults to synth) |
| `MEMO_EXECUTIVE_MODEL` | Frozen EM model id |
| `MEMO_MEMORY_MODEL` | Default `Qwen/Qwen2.5-1.5B-Instruct` |
| `MEMO_TINY=1` | Fewer steps/shorter seq for smoke (`0.5B` optional via `MEMO_MEMORY_MODEL`) |
| `MEMO_ALLOW_CPU_TRAIN=1` | Allow tiny LoRA on CPU (slow) |
| `MEMO_DEMO_MODE=1` | Heuristic fallback (UI only) |
| `MEMO_LOCAL_HF_MODEL` | Optional local HF for Generator (future; synthesis uses upstream OpenAI path today) |

## GPU requirements (real path)

| Stage | VRAM (rough) | Notes |
|-------|------------|--------|
| Synthesis | **0** (API) | Generator via API; no local GPU |
| Memory LoRA **1.5B** | **≥ 8 GB** | bf16 + LoRA; paper uses multi-GPU ZeRO for 14B |
| Memory LoRA **14B** (upstream scripts) | **≥ 40 GB** | Not wired in UI default |
| Executive inference | **0** (API) | Frozen EM via API |
| MEM inference | **~4 GB** | Load merged 1.5B checkpoint |

Typical tiny GPU box: **1×8–12 GB** for 1.5B LoRA + local MEM serving; **API keys** for Generator + EM.

## Install & run

```bash
cd apps/memo
pip install -e ".[dev]"
export MEMO_SYNTH_BASE_URL=... MEMO_SYNTH_API_KEY=... MEMO_SYNTH_MODEL=gpt-4o-mini
python app.py   # http://localhost:7861
```

Offline (no API): use cached synthesis checkbox, or `MEMO_DEMO_MODE=1`.

```bash
python scripts/smoke_test.py
pytest tests/
python scripts/eval_toy_nqa.py   # needs MEMO_EXEC_API_KEY; exits 2 if missing
```

## GPU box (recommended)

```bash
export MEMO_DEMO_MODE=0 MEMO_TINY=0
export MEMO_SYNTH_BASE_URL=... MEMO_SYNTH_API_KEY=... MEMO_SYNTH_MODEL=...
export MEMO_EXEC_API_KEY=... MEMO_EXECUTIVE_MODEL=...
cd apps/memo && pip install -e .
python app.py
# 1) Ingest docs → Run synthesis (uncheck cached)
# 2) Train Memory (LoRA)
# 3) Ask question → view 3-stage trace
```

Full paper reproduction: use upstream `datasynth_pipeline/*.sh`, `sft_training/run_sft_lora.sh` (14B), and `evaluation_pipeline/structured_multi_turn/*.sh` with vLLM servers per upstream README.

## Upstream files used

- `data_synthesis_pipeline/generate_directfact_qa.py` … `generate_crossdoc_entity_combination_cache.py`
- `data_synthesis_pipeline/combine_direct_and_indirect.py`, `generate_consolidation_cache.py`, `check_self_containment_post_combination.py`
- `data_synthesis_pipeline/general_prompt_utils.py`, `model_utils.py`
- `sft_training/sft_lora_pipeline.py`, `run_sft_lora.sh` (1.5B block)
- `evaluation_pipeline/general_eval_prompt_utils.py`
- `evaluation_pipeline/structured_multi_turn/eval_nqa_trng_structured_multi_step.py` (`process_single_question`)

## Citation

```bibtex
@article{quek2026memo,
  title={MeMo: Memory as a Model},
  journal={arXiv:2605.15156},
  year={2026}
}
```