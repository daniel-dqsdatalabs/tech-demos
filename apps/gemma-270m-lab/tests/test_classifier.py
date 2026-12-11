"""CPU-only tests for the sklearn demo classifier."""

from gemma_lab.classifier import DemoGemmaClassifier, LoraConfig


def test_baseline_classify_returns_known_label() -> None:
    clf = DemoGemmaClassifier()
    sample = clf.samples[0]
    result = clf.classify(sample.text)
    assert result.label_id in clf.label_names
    assert result.confidence > 0


def test_simulate_finetune_fits_without_gpu() -> None:
    clf = DemoGemmaClassifier()
    metrics = clf.simulate_finetune(LoraConfig(epochs=1, rank=4))
    assert metrics.dataset_size == len(clf.samples)
    assert metrics.eval_accuracy >= 0.0
    assert clf.is_tuned
