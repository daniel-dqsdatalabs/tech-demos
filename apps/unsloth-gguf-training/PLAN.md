# Unsloth GGUF Training Lab — PLAN

## Goal

Demonstrate **real** local GGUF LoRA fine-tuning with [Unsloth](https://github.com/unslothai/unsloth) per the [GGUF training guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training): load packed GGUF, train with `SFTTrainer`, export LoRA GGUF, run **before/after** inference via llama.cpp.

## Single-user MVP

**In scope**

- Default **Qwen3.5-4B** GGUF `Qwen3.5-4B-Q4_K_M.gguf` from `unsloth/Qwen3.5-4B-GGUF` (smallest dense GGUF notebook in the guide; ~4 GB file, fits modest VRAM with `offload_layers="auto"`).
- APIs mirrored from docs + Unsloth Studio `trainer.py`:
  - `FastLanguageModel.from_pretrained(..., gguf_file=, gguf_packed=True, offload_layers=)`
  - `FastLanguageModel.get_peft_model(...)`
  - `SFTTrainer` + `SFTConfig` (`dataset_text_field="text"`)
  - `model.save_pretrained_gguf(..., save_method="lora", quantization_method=)`
- CLI: `train`, `export`, `chat`, `eval`
- Gradio on **7862**: config, loss log, export, before/after table
- Bundled JSONL eval set (toy “Unsloth product facts”)
- **CPU / no-CUDA dry-run**: auto-detected; labeled; no fabricated training metrics
- `pytest` for config, dataset, metrics, dry-run manifest

**Out of scope**

- Unsloth Desktop GUI, multi-GPU TP/PP, MoE expert LoRA (`target_parameters`), full wikitext-2 reproduction, Colab notebooks

## Architecture

```
unsloth_gguf_lab/
  config.py      # env + CLI → TrainingConfig
  hardware.py    # CUDA detection, dry-run gate
  dataset.py     # JSONL → HF Dataset text field
  train.py       # Unsloth load + SFTTrainer
  export.py      # save_pretrained_gguf
  inference.py   # llama-cpp-python base + --lora
  dry_run.py     # pipeline without GPU
  cli.py         # entrypoints
  metrics.py     # exact-match / normalization (measured only)
data/sample_finetune.jsonl
```

## Fidelity (guide vs demo)

| Guide | This demo |
|-------|-----------|
| `gguf_packed=True`, `offload_layers="auto"` | Same kwargs; `offload_layers` also settable to int |
| Qwen4-35B UD-Q4_K_XL 8 GB story | Default **4B Q4_K_M** for faster/cheaper runs; env overrides for Qwen4 |
| `save_method="lora"`, `quantization_method=q8_0` | Same defaults for export |
| llama.cpp `--lora` | `llama-cpp-python` with `lora_path` |
| transformers ≥ 5.18 | Documented in README; user installs via Unsloth install script |

## Stack

| Piece | Rationale |
|-------|-----------|
| Python 3.11+ | Owner preference |
| Unsloth + TRL + transformers 5.18+ | Guide stack |
| Gradio 5 | Sibling demos |
| llama-cpp-python | Post-train inference |
| Bun | Monorepo `bun run dev` wrapper only |

## Success

- `UNSLOTH_GGUF_DRY_RUN=1 pytest` passes on CPU VM
- GPU box: `unsloth-gguf train && export && eval` produces real loss JSON + LoRA GGUF + measured exact-match delta