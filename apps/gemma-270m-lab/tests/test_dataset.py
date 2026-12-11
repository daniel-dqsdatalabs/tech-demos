"""Tests for bundled pt-BR sample corpus."""

from gemma_lab.dataset import load_dataset


def test_load_dataset_has_samples_and_labels() -> None:
    labels, samples = load_dataset()
    assert len(labels) >= 2
    assert len(samples) >= 3
    label_ids = {label.id for label in labels}
    assert all(sample.label in label_ids for sample in samples)


def test_samples_contain_non_empty_text() -> None:
    _labels, samples = load_dataset()
    assert all(sample.text.strip() for sample in samples)
