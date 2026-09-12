# Gemma 270M Lab (Python)

Single-user demo for classifying Brazilian Portuguese (pt-BR) legal/financial document text, simulating LoRA fine-tuning of [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m).

## DEMO MODE

This app uses an honest **demo-mode** Python classifier (`scikit-learn` TF-IDF + logistic regression). It does **not** run real Gemma training or inference — that requires GPU and gated Hugging Face access. A future path could swap in `transformers` + `peft` when GPU is available.

## Requirements

- Python 3.11+

## Install & run

```bash
cd apps/gemma-270m-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python app.py
```

Open http://localhost:7860

## Features

- Paste text or upload `.pdf` (text layer via `pypdf`)
- 7 pt-BR labels: Contrato Bancário, Certidão, Ação Judicial, Extrato Bancário, Procuração, Nota Fiscal, Comprovante de Pagamento
- LoRA config panel (rank, epochs, learning rate, batch size)
- Simulated fine-tune with before/after accuracy on offline toy dataset (`data/pt-br-docs.json`)

## Project layout

```
apps/gemma-270m-lab/
├── app.py              # Gradio UI
├── gemma_lab/
│   ├── classifier.py   # Demo sklearn adapter
│   ├── dataset.py      # JSON loader
│   └── pdf_extract.py  # PDF text extraction
├── data/pt-br-docs.json
├── pyproject.toml
└── PLAN.md
```
