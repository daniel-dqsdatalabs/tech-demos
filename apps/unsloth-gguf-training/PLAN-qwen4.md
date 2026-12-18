# Qwen4 extension — PLAN

Extends `PLAN.md`. Bookmark: [UnslothAI 2133539182903754816](https://x.com/UnslothAI/status/2133539182903754816) (2026-12-17), approved by Daniel 2026-12-18.

## Goal

Add **real Qwen4-35B-A3B GGUF LoRA fine-tuning** as a selectable preset in the existing lab, following the official [Qwen4 fine-tuning guide](https://unsloth.ai/docs/models/qwen4/train), while keeping the Qwen3.5-4B GGUF path unchanged.

## Single-user MVP

**In scope**

- `presets.py`: two presets, `qwen3.5-4b-gguf` (current defaults, unchanged behavior) and `qwen4-35b-gguf`:
  - repo `unsloth/Qwen4-35B-A3B-GGUF`, split GGUF first shard `{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf`
  - quant selectable: `UD-IQ1_S`, `UD-IQ2_XXS`, `UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q4_K_XL` (default, the 8 GB VRAM + 32 GB RAM story)
  - attention + Gated DeltaNet LoRA only (`q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj`); routed experts and engram frozen, per guide quickstart
  - guide SFT recipe: batch 1, grad-accum 4, 30 steps, `adamw_8bit`, `weight_decay=0.001`, `packing=False`
- Chat-messages dataset path (`data/sample_messages.jsonl`, guide's ticket-routing example): `apply_chat_template` encode + over-length filter, `SFTTrainer(processing_class=...)`. Qwen3.5 preset keeps the `text`-field path.
- float16 GPUs: set `UNSLOTH_FP16_INIT_SCALE=8192` before importing unsloth when bf16 is unsupported (guide's NaN-gradient mitigation); pick bf16/fp16 flags from hardware.
- LoRA adapter export unchanged: `save_pretrained_gguf(save_method="lora", quantization_method="q8_0")` works for both presets.
- CLI `--preset` / `--quant` flags; Gradio preset dropdown + Qwen4 quant dropdown on port 7862.
- Dry-run twin stays honest: labeled, planned-kwargs only, **no fabricated metrics**.
- Quality-gate tooling retrofit for this app (ruff, ty, pytest-xdist, uv groups) — PR #6 covered the sibling apps only.

**Out of scope**

- BF16 / FP8 / NF4 (non-GGUF) Qwen4 variants, MoE expert LoRA (`target_parameters`), Colab/Kaggle notebooks, Unsloth Desktop parity, wikitext benchmarks.

## Tasks (vertical slices)

1. Presets module + settings wiring, with tests.
2. Qwen4 training path (chat dataset encode, GDN target modules, guide SFT args) + dry-run manifest, with tests.
3. CLI + Gradio preset selection; sample `messages.jsonl`.
4. README (Qwen4 run + dry run), quality gate 100%, screenshot + video.

## Stack

Unchanged: Python 3.11+, Unsloth + TRL (GPU extras), Gradio 5, pydantic-settings, uv for the gate. No new dependencies.
