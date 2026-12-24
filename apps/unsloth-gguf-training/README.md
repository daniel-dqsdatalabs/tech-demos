# Unsloth GGUF Training Lab

Python demo for **local GGUF LoRA fine-tuning** with [Unsloth](https://github.com/unslothai/unsloth), following the official [Train and Fine-tune GGUFs](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training) guide. Two presets:

- `qwen3.5-4b-gguf` (default) — the original Qwen3.5-4B Q4_K_M demo path, unchanged.
- `qwen4-35b-gguf` — **Qwen4-35B-A3B GGUF fine-tuning** per the official [Qwen4 fine-tuning guide](https://unsloth.ai/docs/models/qwen4/train): train a LoRA adapter directly on the split Qwen4 GGUF (UD-IQ1_S … UD-Q4_K_XL), attention + Gated DeltaNet modules only, routed experts and engram frozen. `UD-Q4_K_XL` fits on 8 GB VRAM + 32 GB RAM with `offload_layers="auto"`.

**This Cloud Agent VM has no CUDA.** Training here runs in a **labeled dry-run** mode (`UNSLOTH_GGUF_DRY_RUN=1` or auto-detect). Dry-run exercises dataset loading, config, manifests, CLI, Gradio, and pytest — it does **not** report fake loss or eval scores. Use a GPU machine for real runs.

## Quick start

```bash
cd apps/unsloth-gguf-training
bun install          # wrapper only
bun run install:py   # venv + pip install -e ".[dev]"
bun run test
export UNSLOTH_GGUF_DRY_RUN=1
unsloth-gguf train
bun run dev          # Gradio http://0.0.0.0:7862
```

## GPU setup (real fine-tune)

Unsloth recommends upgrading deps and installing `gguf>=0.17.0` ([guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training)):

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
# or: pip install --upgrade unsloth unsloth_zoo && pip install "gguf>=0.17.0"
pip install -e ".[gpu,inference]"
unset UNSLOTH_GGUF_DRY_RUN
```

Download the base GGUF (default **Qwen3.5-4B Q4_K_M**, smallest dense notebook in the guide):

- Repo: `unsloth/Qwen3.5-4B-GGUF`
- File: `Qwen3.5-4B-Q4_K_M.gguf` (~2.5 GB)

Point llama.cpp eval at the file:

```bash
export UNSLOTH_GGUF_BASE_GGUF_PATH=/path/to/Qwen3.5-4B-Q4_K_M.gguf
unsloth-gguf train --train-steps 40
unsloth-gguf export
unsloth-gguf eval
```

## Qwen4-35B-A3B (real fine-tune, GPU)

Per the [Qwen4 guide](https://unsloth.ai/docs/models/qwen4/train), on a CUDA machine with the `[gpu]` extras installed (Transformers ≥ 5.18, `gguf>=0.17.0`, `tiktoken`):

```bash
unset UNSLOTH_GGUF_DRY_RUN
unsloth-gguf train --preset qwen4-35b-gguf                      # UD-Q4_K_XL, 30 steps
unsloth-gguf train --preset qwen4-35b-gguf --qwen4-quant UD-IQ2_XXS  # free Colab T4 quant
unsloth-gguf export --preset qwen4-35b-gguf                     # Q8_0 LoRA GGUF adapter
```

What the preset does (all from the guide quickstart — no invented numbers):

- Loads `unsloth/Qwen4-35B-A3B-GGUF` first shard `{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf` with `gguf_packed=True`, `offload_layers="auto"` (Unsloth downloads the second shard itself).
- Dataset is chat `messages` JSONL (default `data/sample_messages.jsonl`, the guide's billing/shipping ticket-routing example), encoded with `apply_chat_template`; conversations over `max_seq_length` (1,024) are dropped.
- LoRA rank 16 on attention + Gated DeltaNet only (`q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj`); experts and engram stay frozen.
- SFT recipe: batch 1 × grad-accum 4, 30 steps, lr 2e-4, `adamw_8bit`, `weight_decay=0.001`, `packing=False`.
- On fp16-only GPUs (e.g. T4) it sets `UNSLOTH_FP16_INIT_SCALE=8192` before importing Unsloth, the guide's NaN-gradient mitigation; bf16 is used when supported.
- Export is the same LoRA adapter path: `save_pretrained_gguf(save_method="lora", quantization_method="q8_0")`, usable with `llama-cli -m first-shard.gguf --lora adapter.gguf`.

### Dry run (no GPU)

On machines without CUDA (including this repo's CI/VM) the same commands run the **labeled dry-run**: dataset + config validation and a `train_manifest.json` with the exact planned Unsloth kwargs, no training, **no fabricated loss/VRAM/speed numbers**:

```bash
UNSLOTH_GGUF_DRY_RUN=1 unsloth-gguf train --preset qwen4-35b-gguf --dry-run
```

The Gradio title bar and manifests say `DRY RUN` / `"mode": "dry_run"` whenever this path ran.

### VRAM / time (order of magnitude)

| Config | VRAM hint (guide) | Notes |
|--------|-------------------|--------|
| Qwen3.5-4B `Q4_K_M` | Fits comfortably on 8 GB+ | Default; good first run |
| Qwen4-35B `UD-Q4_K_XL` + `offload_layers=auto` | ~5–6 GB resident + RAM/SSD | Guide 8 GB story; slower on disk offload |

First training step compiles kernels (guide: **1–4 min** extra once). Expect **minutes** for 40 steps on 4B, **much longer** if layers stream from SSD.

## CLI

```bash
unsloth-gguf hardware
unsloth-gguf train [--preset qwen3.5-4b-gguf|qwen4-35b-gguf] [--qwen4-quant UD-Q4_K_XL] \
                   [--model-name ...] [--gguf-file ...] [--offload-layers auto] [--dry-run]
unsloth-gguf export [--preset ...]
unsloth-gguf eval [--base-gguf PATH] [--lora-gguf PATH]
unsloth-gguf chat "What does gguf_packed do?" --base-gguf PATH
```

Explicit `--model-name` / `--gguf-file` / step flags always win over the preset.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UNSLOTH_GGUF_PRESET` | `qwen3.5-4b-gguf` | `qwen3.5-4b-gguf` or `qwen4-35b-gguf` |
| `UNSLOTH_GGUF_QWEN4_QUANT` | `UD-Q4_K_XL` | Qwen4 GGUF quant (`UD-IQ1_S`…`UD-Q4_K_XL`) |
| `UNSLOTH_GGUF_MODEL_NAME` | `unsloth/Qwen3.5-4B-GGUF` | HF repo |
| `UNSLOTH_GGUF_GGUF_FILE` | `Qwen3.5-4B-Q4_K_M.gguf` | GGUF shard name |
| `UNSLOTH_GGUF_OFFLOAD_LAYERS` | `auto` | `"auto"` or integer layer count |
| `UNSLOTH_GGUF_PREFETCH_DEPTH` | `2` | Passed in `device_map_planner_kwargs` |
| `UNSLOTH_GGUF_TRAIN_STEPS` | `40` | SFT `max_steps` |
| `UNSLOTH_GGUF_EXPORT_QUANTIZATION` | `q8_0` | `save_pretrained_gguf` `quantization_method` |
| `UNSLOTH_GGUF_DRY_RUN` | auto | `1` = skip GPU training |
| `UNSLOTH_GGUF_BASE_GGUF_PATH` | — | Local base GGUF for llama.cpp eval |
| `UNSLOTH_GGUF_UI_PORT` | `7862` | Gradio port |

## APIs used (sources)

| Step | API | Source |
|------|-----|--------|
| Load | `FastLanguageModel.from_pretrained(..., gguf_file=, gguf_packed=True, offload_layers=)` | [GGUF guide quickstart](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/gguf-training) |
| LoRA | `FastLanguageModel.get_peft_model(..., target_modules=[...], use_gradient_checkpointing="unsloth")` | Same |
| Train | `SFTTrainer`, `dataset_text_field="text"` | Guide + `studio/backend/core/training/trainer.py` |
| Export | `model.save_pretrained_gguf(dir, tokenizer, save_method="lora", quantization_method="q8_0")` | Guide “Saving and exporting” |
| Infer | llama.cpp `--lora` via `llama-cpp-python` `lora_path` | Guide + inference.py |
| Qwen4 | split-GGUF first shard, attention + GDN `target_modules`, `apply_chat_template` encode, `adamw_8bit` recipe, `UNSLOTH_FP16_INIT_SCALE` | [Qwen4 fine-tuning guide](https://unsloth.ai/docs/models/qwen4/train) SFT recipe |

Offload planner kwargs mirror Unsloth Studio `trainer.py` `_offload_load_kwargs` (`offload_layers`, `device_map_planner_kwargs.prefetch_depth`).

## Fidelity table

| Guide / product | This demo |
|-----------------|-----------|
| Unsloth Desktop Train/Export/Chat | CLI + Gradio equivalent |
| Qwen4-35B-A3B GGUF fine-tune (8 GB story) | `qwen4-35b-gguf` preset, guide SFT recipe verbatim; default preset stays **4B Q4_K_M** for cheaper runs |
| Qwen4 BF16 / FP8 / NF4 variants | Not exposed (GGUF preset only) |
| Full eval on wikitext-2 | Toy JSONL + exact-match / token-F1 only on bundled Q&A |
| MoE `target_parameters` expert LoRA | Not exposed (guide quickstart freezes experts) |
| Engram SSD offload | Uses Unsloth `offload_layers="auto"` when library supports it on your model |

## Eval metrics

`scripts/eval_sample.py` and `unsloth-gguf eval` report **exact match rate** and **mean token F1** only on answers actually generated by llama.cpp. Dry-run leaves metrics `null`.

## Tests

```bash
UNSLOTH_GGUF_DRY_RUN=1 pytest
```