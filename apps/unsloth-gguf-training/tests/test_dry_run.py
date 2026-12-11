from pathlib import Path

from unsloth_gguf_lab.config import LabSettings
from unsloth_gguf_lab.dry_run import planned_load_kwargs, run_dry_train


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
    assert (tmp_path / "run" / "train_manifest.json").is_file()
    assert out["loss_history"] == []