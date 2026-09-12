# Gemma 270M Lab — PLAN

## Goal

Single-user demo that simulates fine-tuning `google/gemma-3-270m` to classify Brazilian Portuguese (pt-BR) legal/financial document text into domain labels, with an honest **DEMO MODE** classifier when full Gemma training is infeasible on CPU.

## Single-user MVP

**In scope**
- Upload or paste pt-BR document text; optional lightweight client-side PDF text extraction
- Display label set and LoRA/fine-tune config (rank, epochs, learning rate, steps)
- Run classification in demo mode via keyword + TF-IDF heuristic adapter (clearly labeled)
- Show predicted label, confidence, and before/after fine-tune metrics on a toy eval set
- Offline synthetic pt-BR dataset JSON with 6+ document types and sample snippets

**Out of scope**
- Multi-GPU real Gemma training, production OCR, auth, multi-user, payments

## Outcome-oriented tasks

1. **Scaffold** — Vite + React + TypeScript + Tailwind + shadcn/ui; `bunfig.toml` with `minimumReleaseAge = 259200`
2. **Dataset** — `data/pt-br-docs.json` with labeled snippets for Contrato Bancário, Certidão, Ação Judicial, Extrato Bancário, Procuração, Nota Fiscal
3. **Classifier engine** — Demo adapter: trainable keyword weights + TF-IDF scoring; simulated LoRA fine-tune loop updating weights
4. **UI slices**
   - Input panel: paste text, upload `.txt`, optional PDF extract
   - Config panel: LoRA rank, epochs, LR, batch size
   - Action: classify (before tune) and fine-tune + re-classify (after tune)
   - Results: label, confidence bar, before/after accuracy on toy eval set
5. **Polish** — DEMO MODE banner, responsive minimalist layout, README

## Stack (one-line rationale each)

| Piece | Choice | Why |
|-------|--------|-----|
| Runtime | Bun | Monorepo standard |
| UI | Vite + React | Fast dev, self-contained |
| Components | shadcn/ui | Minimalist, copy-paste components |
| Styling | Tailwind CSS | shadcn default |
| Classifier | Heuristic + TF-IDF stub | Runs on CPU offline; honest demo label |
| PDF | pdfjs-dist (lazy) | Lightweight client-side text extract |

## Deferred

- Real Hugging Face Gemma-3-270m inference (requires GPU + gated model access)
- Python sidecar train script (stub sufficient for MVP)
- Persistent model checkpoints / IndexedDB storage
- Real OCR for scanned PDFs

## Success criteria

- `bun install && bun run dev` works from `apps/gemma-270m-lab/`
- User can paste/upload text, configure LoRA params, run fine-tune simulation, see before/after metrics
- PR includes screenshot + video of running UI
