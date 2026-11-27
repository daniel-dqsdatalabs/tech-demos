"""Memory model training and inference (parametric, no retrieval index)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from memo_lab.config import DEFAULT_CHECKPOINT_DIR, demo_mode_enabled, memory_base_model_name
from memo_lab.synthesis import ReflectionPair

QUESTION_PREFIX = "Question:"
ANSWER_PREFIX = "Answer:"
TRAIN_TEMPLATE = "{question_prefix} {question}\n{answer_prefix} {answer}\n"
INFER_TEMPLATE = "{question_prefix} {question}\n{answer_prefix}"


@dataclass
class MemoryTrainConfig:
    """Small CPU-friendly SFT settings."""

    epochs: float = 1.0
    learning_rate: float = 5e-5
    max_steps: int = 60
    batch_size: int = 2
    max_length: int = 256


class DemoParametricMemory:
    """DEMO MODE: internalized QA table — not a real LM, but no vector DB."""

    def __init__(self) -> None:
        self._pairs: list[ReflectionPair] = []

    def train(self, pairs: list[ReflectionPair]) -> None:
        self._pairs = list(pairs)

    def answer(self, question: str) -> str:
        if not self._pairs:
            return "Memory model is not trained yet."

        question_norm = question.strip().lower()
        best_score = -1.0
        best_answer = self._pairs[0].answer
        for pair in self._pairs:
            score = SequenceMatcher(None, question_norm, pair.question.lower()).ratio()
            overlap = len(set(question_norm.split()) & set(pair.question.lower().split()))
            score += 0.05 * overlap
            if score > best_score:
                best_score = score
                best_answer = pair.answer
        return best_answer

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [{"question": p.question, "answer": p.answer, "kind": p.kind} for p in self._pairs]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._pairs = [
            ReflectionPair(question=item["question"], answer=item["answer"], kind=item.get("kind", "fact"))
            for item in payload
        ]


class TransformerMemory:
    """SFT Memory model on reflection QA (MeMo Section 4.2 surrogate)."""

    def __init__(self, base_model: str | None = None, checkpoint_dir: Path | None = None) -> None:
        self.base_model = base_model or memory_base_model_name()
        self.checkpoint_dir = checkpoint_dir or DEFAULT_CHECKPOINT_DIR
        self._model: AutoModelForCausalLM | None = None
        self._tokenizer: AutoTokenizer | None = None
        self._pairs: list[ReflectionPair] = []

    def _ensure_tokenizer(self) -> AutoTokenizer:
        if self._tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self._tokenizer = tokenizer
        return self._tokenizer

    def train(self, pairs: list[ReflectionPair], config: MemoryTrainConfig | None = None) -> None:
        cfg = config or MemoryTrainConfig()
        self._pairs = list(pairs)
        if not pairs:
            raise ValueError("Cannot train Memory model without reflection QA pairs.")

        tokenizer = self._ensure_tokenizer()
        texts = [
            TRAIN_TEMPLATE.format(
                question_prefix=QUESTION_PREFIX,
                answer_prefix=ANSWER_PREFIX,
                question=pair.question,
                answer=pair.answer,
            )
            for pair in pairs
        ]

        class _ListDataset(torch.utils.data.Dataset):
            def __init__(self, rows: list[str]) -> None:
                self.rows = rows

            def __len__(self) -> int:
                return len(self.rows)

            def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
                encoded = tokenizer(
                    self.rows[index],
                    truncation=True,
                    max_length=cfg.max_length,
                    padding="max_length",
                )
                item = {key: torch.tensor(value) for key, value in encoded.items()}
                item["labels"] = item["input_ids"].clone()
                return item

        dataset = _ListDataset(texts)
        model = AutoModelForCausalLM.from_pretrained(self.base_model)
        model.train()

        training_args = TrainingArguments(
            output_dir=str(self.checkpoint_dir / "trainer_scratch"),
            per_device_train_batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.epochs,
            max_steps=cfg.max_steps,
            logging_steps=10,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
        )

        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
        )
        trainer.train()

        self._model = model
        self._model.eval()

    def answer(self, question: str) -> str:
        if self._model is None:
            raise RuntimeError("Memory model is not trained or loaded.")

        tokenizer = self._ensure_tokenizer()
        prompt = INFER_TEMPLATE.format(question_prefix=QUESTION_PREFIX, question=question, answer_prefix=ANSWER_PREFIX)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        if ANSWER_PREFIX in generated:
            answer = generated.split(ANSWER_PREFIX, maxsplit=1)[-1].strip()
        else:
            answer = generated[len(prompt) :].strip()
        answer = re.split(r"\nQuestion:", answer, maxsplit=1)[0].strip()
        return answer or "No answer generated."

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._model is None:
            raise RuntimeError("No trained model to save.")
        self._model.save_pretrained(path)
        tokenizer = self._ensure_tokenizer()
        tokenizer.save_pretrained(path)
        meta = [{"question": p.question, "answer": p.answer, "kind": p.kind} for p in self._pairs]
        (path / "reflection_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load(self, path: Path) -> None:
        self._model = AutoModelForCausalLM.from_pretrained(path)
        self._model.eval()
        self._tokenizer = AutoTokenizer.from_pretrained(path)
        meta_path = path / "reflection_meta.json"
        if meta_path.exists():
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            self._pairs = [
                ReflectionPair(question=i["question"], answer=i["answer"], kind=i.get("kind", "fact"))
                for i in payload
            ]


class MemoryModel:
    """Facade selecting DEMO or transformer Memory implementation."""

    def __init__(self, demo_mode: bool | None = None) -> None:
        use_demo = demo_mode_enabled() if demo_mode is None else demo_mode
        self.demo_mode = use_demo
        self._impl: DemoParametricMemory | TransformerMemory
        if use_demo:
            self._impl = DemoParametricMemory()
        else:
            self._impl = TransformerMemory()
        self.trained = False
        self.reflection_count = 0

    def train(self, pairs: list[ReflectionPair], config: MemoryTrainConfig | None = None) -> None:
        self._impl.train(pairs)
        self.trained = True
        self.reflection_count = len(pairs)

    def answer(self, question: str) -> str:
        return self._impl.answer(question)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if self.demo_mode:
            self._impl.save(directory / "demo_memory.json")
        else:
            self._impl.save(directory)

    def load(self, directory: Path) -> None:
        if self.demo_mode:
            self._impl.load(directory / "demo_memory.json")
        else:
            self._impl.load(directory)
        self.trained = True


class FrozenSynthesizer:
    """Frozen seq2seq model for Executive final fusion (optional, lazy-loaded)."""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._disabled = False

    def synthesize(self, question: str, evidence: str) -> str:
        if self._disabled:
            return self._template_answer(question, evidence)

        try:
            from memo_lab.config import executive_model_name

            if self._model is None:
                name = executive_model_name()
                self._tokenizer = AutoTokenizer.from_pretrained(name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(name)
                self._model.eval()

            prompt = (
                "Answer the user question using only the memory responses below.\n"
                f"Question: {question}\n"
                f"Memory evidence:\n{evidence}\n"
                "Concise answer:"
            )
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                output_ids = self._model.generate(**inputs, max_new_tokens=128, do_sample=False)
            return self._tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        except Exception:
            self._disabled = True
            return self._template_answer(question, evidence)

    @staticmethod
    def _template_answer(question: str, evidence: str) -> str:
        lines = [line.strip() for line in evidence.splitlines() if line.strip()]
        if not lines:
            return "I could not find enough internalized memory to answer."
        summary = " ".join(lines[:4])
        return f"Based on the Memory model: {summary} (for: {question})"