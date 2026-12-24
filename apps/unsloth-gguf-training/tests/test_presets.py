import pytest

from unsloth_gguf_lab.config import (
    DEFAULT_GGUF_FILE,
    DEFAULT_MESSAGES_DATASET,
    DEFAULT_MODEL_REPO,
    PRESET_QWEN4,
    PRESET_QWEN35,
    QWEN4_MODEL_REPO,
    LabSettings,
)
from unsloth_gguf_lab.presets import (
    QWEN4_TARGET_MODULES,
    DatasetFormat,
    apply_preset_defaults,
    get_preset,
    qwen4_gguf_first_shard,
    resolve_preset,
)


def test_qwen35_preset_matches_original_defaults() -> None:
    preset = get_preset(PRESET_QWEN35)
    assert preset.model_name == DEFAULT_MODEL_REPO
    assert preset.gguf_file == DEFAULT_GGUF_FILE
    assert preset.dataset_format is DatasetFormat.INSTRUCTION_TEXT
    assert "gate_proj" in preset.target_modules


def test_qwen4_preset_follows_guide() -> None:
    preset = get_preset(PRESET_QWEN4)
    assert preset.model_name == QWEN4_MODEL_REPO
    assert preset.gguf_file == "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    assert preset.dataset_format is DatasetFormat.CHAT_MESSAGES
    assert preset.target_modules == QWEN4_TARGET_MODULES
    assert "gate_proj" not in preset.target_modules
    assert preset.per_device_train_batch_size == 1
    assert preset.gradient_accumulation_steps == 4
    assert preset.train_steps == 30
    assert preset.optim == "adamw_8bit"
    assert preset.weight_decay == 0.001


def test_qwen4_first_shard_per_quant() -> None:
    assert (
        qwen4_gguf_first_shard("UD-IQ2_XXS")
        == "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    )


def test_qwen4_first_shard_rejects_unknown_quant() -> None:
    with pytest.raises(ValueError):
        qwen4_gguf_first_shard("Q4_K_M")


def test_unknown_preset_rejected() -> None:
    with pytest.raises(ValueError):
        get_preset("qwen2-gguf")
    with pytest.raises(ValueError):
        LabSettings(preset="qwen2-gguf")


def test_qwen4_quant_normalized_case_insensitively() -> None:
    settings = LabSettings(preset=PRESET_QWEN4, qwen4_quant="ud-iq1_s")
    assert settings.qwen4_quant == "UD-IQ1_S"
    assert resolve_preset(settings).gguf_file.startswith("UD-IQ1_S/")


def test_apply_preset_defaults_fills_qwen4_values() -> None:
    settings = apply_preset_defaults(LabSettings(preset=PRESET_QWEN4))
    assert settings.model_name == QWEN4_MODEL_REPO
    assert settings.gguf_file.endswith("00001-of-00002.gguf")
    assert settings.dataset_path == DEFAULT_MESSAGES_DATASET
    assert settings.per_device_train_batch_size == 1
    assert settings.gradient_accumulation_steps == 4
    assert settings.train_steps == 30


def test_apply_preset_defaults_respects_explicit_overrides() -> None:
    settings = apply_preset_defaults(
        LabSettings(preset=PRESET_QWEN4, train_steps=5, gguf_file="custom.gguf")
    )
    assert settings.train_steps == 5
    assert settings.gguf_file == "custom.gguf"
    assert settings.model_name == QWEN4_MODEL_REPO


def test_apply_preset_defaults_keeps_qwen35_untouched() -> None:
    settings = LabSettings()
    assert apply_preset_defaults(settings) == settings
