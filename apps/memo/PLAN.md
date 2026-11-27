# MeMo Lab — PLAN (paper-faithful)

## Goal

Wire the **official** [arunv3rma/MeMo](https://github.com/arunv3rma/MeMo) MIT codebase (vendored @ `a679d322`) into a single-user Gradio app: **Generator synthesis → Memory LoRA SFT → frozen Executive structured protocol** — no vector store.

## Single-user MVP

**In scope**

- Vendored upstream + `vendor_patches/` (OpenAI + DeepEval stubs)
- **Synthesis**: subprocess steps `1a–5` from `data_synthesis_pipeline/` via OpenAI-compatible `MEMO_SYNTH_*` (or `--test_mode` + cached JSON offline)
- **Memory**: `sft_training/sft_lora_pipeline.py` with **Qwen2.5-1.5B-Instruct** LoRA hyperparameters from `run_sft_lora.sh` (r=8, α=16, lr=2e-4, 3 epochs; `MEMO_TINY` shrinks steps/seq)
- **Executive**: `evaluation_pipeline/structured_multi_turn/eval_nqa_trng_structured_multi_step.py::process_single_question` + `general_eval_prompt_utils.py`
- Gradio: ingest → synthesis → train → ask (3 stages visible)
- `scripts/eval_toy_nqa.py` (toy exact-match; **not** paper DeepEval scores)
- `MEMO_DEMO_MODE=1` = heuristic fallback only

**Out of scope**

- vLLM fleet, 14B default Memory, DeepSpeed multi-GPU, model merging, full NQA/BCP/MSQ benchmark reproduction

## Stack

| Piece | Source |
|-------|--------|
| Synthesis steps | `vendor/memo-upstream/data_synthesis_pipeline/*` |
| Memory LoRA | `vendor/memo-upstream/sft_training/sft_lora_pipeline.py` |
| Executive prompts | `vendor/memo-upstream/evaluation_pipeline/general_eval_prompt_utils.py` |
| UI | Gradio + `memo_lab/*` wrappers |

## Success

- `pytest` + `scripts/smoke_test.py` pass without GPU/API
- Real path runs on GPU box with `MEMO_SYNTH_*` + `MEMO_EXEC_*` + CUDA