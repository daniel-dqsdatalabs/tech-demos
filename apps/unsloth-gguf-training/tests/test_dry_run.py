from pathlib import Path

from unsloth_gguf_lab.config import PRESET_QWEN4, QWEN4_MODEL_REPO, LabSettings
from unsloth_gguf_lab.dry_run import planned_load_kwargs, run_dry_train
from unsloth_gguf_lab.presets import QWEN4_TARGET_MODULES


def test_planned_load_kwargs_match_guide() -> None:
    settings = LabSettings()
    kw = planned_load_kwargs(settings)
    assert kw["gguf_packed"] is True
    assert kw["gguf_file"] == settings.gguf_file
    assert kw["offload_layers"] == "auto"


def test_dry_train_writes_manifest(tmp_path: Path) -> None:
    settings = LabSettings(output_dir=tmp_path / "run", dry_run=True)
    out = run_dry_train(settings)
    assert out["mode"] == "dry_run"
    assert out["preset"] == "qwen3.5-4b-gguf"
    assert (tmp_path / "run" / "train_manifest.json").is_file()
    assert out["loss_history"] == []


def test_dry_train_qwen4_plans_guide_recipe(tmp_path: Path) -> None:
    settings = LabSettings(preset=PRESET_QWEN4, output_dir=tmp_path / "run", dry_run=True)
    out = run_dry_train(settings)
    assert out["mode"] == "dry_run"
    assert out["preset"] == PRESET_QWEN4
    assert out["dataset_format"] == "chat_messages"
    assert out["dataset_rows"] >= 10
    planned = out["planned_from_pretrained"]
    assert planned["model_name"] == QWEN4_MODEL_REPO
    assert planned["gguf_file"] == "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    assert planned["gguf_packed"] is True
    assert out["planned_get_peft_model"]["target_modules"] == list(QWEN4_TARGET_MODULES)
    assert out["planned_sft"]["optim"] == "adamw_8bit"
    assert out["planned_sft"]["per_device_train_batch_size"] == 1
    assert out["planned_sft"]["gradient_accumulation_steps"] == 4
    assert out["planned_sft"]["max_steps"] == 30
    assert out["planned_sft"]["dataset_text_field"] is None
    assert out["loss_history"] == []
