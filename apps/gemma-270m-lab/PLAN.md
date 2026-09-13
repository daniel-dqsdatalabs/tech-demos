# Gemma 270M Lab — PLAN

## Goal

Single-user **Python** demo that simulates fine-tuning [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m) to classify Brazilian Portuguese (pt-BR) legal/financial document text, with an honest **DEMO MODE** sklearn adapter when full Gemma + PEFT is infeasible on CPU.

## Single-user MVP

**In scope**
- Paste or upload pt-BR document text; PDF text extraction via `pypdf`
- Gradio UI with label set and LoRA config (rank, epochs, learning rate, batch size)
- Classify in demo mode: baseline keyword scorer → simulated LoRA fine-tune (sklearn TF-IDF + logistic regression)
- Predicted label, confidence, before/after toy eval accuracy
- Offline synthetic pt-BR dataset JSON (7 labels, 12 snippets)

**Out of scope**
- Multi-GPU real Gemma train, production OCR, auth, multi-user, payments

## Outcome-oriented tasks

1. **Scaffold** — `pyproject.toml`, `gemma_lab/` package, Gradio entrypoint `app.py`
2. **Dataset** — `data/pt-br-docs.json` with Contrato Bancário, Certidão, Ação Judicial, Extrato Bancário, Procuração, Nota Fiscal, Comprovante de Pagamento
3. **Classifier** — `DemoGemmaClassifier`: keyword baseline + sklearn pipeline after simulated fine-tune
4. **UI** — paste/upload PDF, sample picker, classify, fine-tune, metrics panel
5. **Docs** — README with pip install + run; DEMO MODE banner in UI

## Stack

| Piece | Choice | Why |
|-------|--------|-----|
| Runtime | Python 3.11+ | Owner requirement; ML ecosystem |
| UI | Gradio | Python-native, fast demo UI |
| ML | scikit-learn | CPU-friendly TF-IDF + logistic regression |
| PDF | pypdf | Lightweight text extraction |
| Packaging | pip + pyproject.toml | Simple, universal install path |

## Deferred

- Real `transformers` + `peft` LoRA on Gemma-3-270m (GPU + gated model)
- pdfplumber fallback for complex layouts
- Persistent checkpoints / model registry

## Success criteria

- `pip install -e . && python app.py` works from `apps/gemma-270m-lab/`
- User can paste/upload text, configure LoRA params, run fine-tune simulation, see before/after metrics
- PR includes screenshot + video of running Python UI
