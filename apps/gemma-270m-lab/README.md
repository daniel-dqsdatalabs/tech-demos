# Gemma 270M Lab

Single-user demo for classifying Brazilian Portuguese (pt-BR) document text into legal/financial labels, simulating LoRA fine-tuning of [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m).

## DEMO MODE

This app uses an honest **demo-mode** classifier (TF-IDF + keyword heuristic adapter). It does **not** run real Gemma training or inference — that requires GPU and gated model access.

## Run

```bash
bun install
bun run dev
```

Open http://localhost:5173

## Features

- Paste or upload `.txt` / `.pdf` document text
- 7 pt-BR document labels (Contrato Bancário, Certidão, Ação Judicial, etc.)
- LoRA config panel (rank, epochs, learning rate, batch size)
- Simulated fine-tune loop with before/after accuracy metrics
- Offline synthetic dataset in `src/data/pt-br-docs.json`
