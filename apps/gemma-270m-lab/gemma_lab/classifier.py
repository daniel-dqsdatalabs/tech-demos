"""DEMO MODE sklearn adapter simulating Gemma-3-270m LoRA fine-tune."""

from __future__ import annotations

import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from gemma_lab.dataset import label_name_map, load_dataset


@dataclass
class LoraConfig:
    """Simulated LoRA / fine-tune hyperparameters."""

    rank: int = 8
    epochs: int = 3
    learning_rate: float = 0.05
    batch_size: int = 4


@dataclass
class ClassificationResult:
    """Single-document classification output."""

    label_id: str
    label_name: str
    confidence: float
    scores: dict[str, float]


@dataclass
class TrainMetrics:
    """Toy eval metrics after simulated fine-tune."""

    dataset_size: int
    train_steps: int
    eval_accuracy: float
    loss: float


def normalize_text(text: str) -> str:
    """Lowercase and strip accents for pt-BR token matching."""
    lowered = text.lower()
    normalized = unicodedata.normalize("NFD", lowered)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def keyword_boost(text: str, keywords: list[str]) -> float:
    """Simple keyword hit ratio used in baseline mode."""
    normalized = normalize_text(text)
    hits = sum(1 for kw in keywords if normalize_text(kw) in normalized)
    return hits / max(len(keywords), 1)


class DemoGemmaClassifier:
    """
    CPU-friendly demo classifier.

    Uses sklearn TF-IDF + logistic regression to simulate a LoRA fine-tune loop
    for google/gemma-3-270m document classification. Clearly labeled DEMO MODE.
    """

    def __init__(self) -> None:
        self.labels, self.samples = load_dataset()
        self.label_names = label_name_map(self.labels)
        self.keyword_map = {label.id: label.keywords for label in self.labels}
        self.pipeline: Pipeline | None = None
        self.is_tuned = False
        self.before_accuracy: float | None = None
        self.after_accuracy: float | None = None
        self.last_metrics: TrainMetrics | None = None

    def _baseline_predict(self, text: str) -> ClassificationResult:
        """Keyword-only weak baseline before LoRA simulation."""
        scores = {
            label_id: keyword_boost(text, keywords) * 10.0
            for label_id, keywords in self.keyword_map.items()
        }
        return self._result_from_scores(scores)

    def _pipeline_predict(self, text: str) -> ClassificationResult:
        """Predict with fitted sklearn pipeline."""
        if self.pipeline is None:
            return self._baseline_predict(text)

        probas = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.named_steps["clf"].classes_)
        scores = {label_id: float(proba) for label_id, proba in zip(classes, probas, strict=True)}
        return self._result_from_scores(scores)

    def _result_from_scores(self, scores: dict[str, float]) -> ClassificationResult:
        best_id = max(scores, key=lambda label_id: scores[label_id])
        total = sum(max(score, 1e-6) for score in scores.values())
        confidence = min(0.99, max(0.35, scores[best_id] / total))
        return ClassificationResult(
            label_id=best_id,
            label_name=self.label_names[best_id],
            confidence=confidence,
            scores=scores,
        )

    def classify(self, text: str) -> ClassificationResult:
        """Classify document text."""
        if not text.strip():
            raise ValueError("Informe um texto para classificar.")
        if self.is_tuned and self.pipeline is not None:
            return self._pipeline_predict(text)
        return self._baseline_predict(text)

    def evaluate_accuracy(self) -> float:
        """Accuracy on the offline toy dataset."""
        if not self.samples:
            return 0.0
        correct = 0
        for sample in self.samples:
            prediction = self.classify(sample.text)
            if prediction.label_id == sample.label:
                correct += 1
        return correct / len(self.samples)

    def _build_pipeline(self, config: LoraConfig) -> Pipeline:
        """Build sklearn pipeline sized by simulated LoRA params."""
        max_features = 256 + config.rank * 32
        c_inverse = max(0.05, config.learning_rate * 5)
        max_iter = max(50, config.epochs * 40)
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        ngram_range=(1, 2),
                        max_features=max_features,
                        min_df=1,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=max_iter,
                        C=1.0 / c_inverse,
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        )

    def simulate_finetune(
        self,
        config: LoraConfig,
        progress_callback: Callable[[float], None] | None = None,
    ) -> TrainMetrics:
        """Simulate LoRA fine-tune by fitting sklearn on the toy dataset."""
        if self.before_accuracy is None:
            self.before_accuracy = self.evaluate_accuracy()

        texts = [sample.text for sample in self.samples]
        targets = [sample.label for sample in self.samples]
        total_steps = config.epochs * int(np.ceil(len(texts) / config.batch_size))

        self.pipeline = self._build_pipeline(config)

        for step in range(total_steps):
            if progress_callback is not None:
                progress_callback((step + 1) / total_steps)
            time.sleep(0.03)

        self.pipeline.fit(texts, targets)
        self.is_tuned = True
        self.after_accuracy = self.evaluate_accuracy()

        metrics = TrainMetrics(
            dataset_size=len(self.samples),
            train_steps=total_steps,
            eval_accuracy=self.after_accuracy,
            loss=max(0.05, 1.0 - self.after_accuracy),
        )
        self.last_metrics = metrics
        return metrics

    def reset(self) -> None:
        """Reset to untuned baseline."""
        self.pipeline = None
        self.is_tuned = False
        self.before_accuracy = None
        self.after_accuracy = None
        self.last_metrics = None

    def sample_choices(self) -> list[tuple[str, str]]:
        """Return dropdown choices as (label, text)."""
        seen: set[str] = set()
        choices: list[tuple[str, str]] = []
        for sample in self.samples:
            if sample.label in seen:
                continue
            seen.add(sample.label)
            choices.append((self.label_names[sample.label], sample.text))
        return choices

    def format_scores(self, result: ClassificationResult) -> str:
        """Pretty-print top label scores."""
        lines = []
        for label_id, score in sorted(
            result.scores.items(), key=lambda item: item[1], reverse=True
        ):
            name = self.label_names[label_id]
            lines.append(f"- {name}: {score:.3f}")
        return "\n".join(lines)

    def format_metrics(self) -> str:
        """Format before/after metrics panel."""
        before = "—" if self.before_accuracy is None else f"{self.before_accuracy * 100:.1f}%"
        after = "—" if self.after_accuracy is None else f"{self.after_accuracy * 100:.1f}%"
        metrics = self.last_metrics
        if metrics is None:
            return (
                f"**Acurácia (antes):** {before}\n\n"
                f"**Acurácia (depois):** {after}\n\n"
                "Execute *Simular fine-tune* para gerar métricas."
            )

        delta = ""
        if self.before_accuracy is not None and self.after_accuracy is not None:
            improvement = (self.after_accuracy - self.before_accuracy) * 100
            if improvement > 0:
                delta = f"\n\n✅ Fine-tune simulado melhorou a acurácia em **{improvement:.1f} pp** no conjunto toy."

        return (
            f"**Acurácia (antes):** {before}\n\n"
            f"**Acurácia (depois):** {after}\n\n"
            f"**Dataset:** {metrics.dataset_size} docs\n\n"
            f"**Train steps:** {metrics.train_steps}\n\n"
            f"**Loss final:** {metrics.loss:.3f}\n\n"
            f"**Eval accuracy:** {metrics.eval_accuracy * 100:.1f}%"
            f"{delta}"
        )


DEFAULT_LORA = LoraConfig()
