import json
from pathlib import Path

from unsloth_gguf_lab.cli import _settings_from_args, build_parser, main


def test_train_parses_preset_flags() -> None:
    ns = build_parser().parse_args(
        ["train", "--preset", "qwen4-35b-gguf", "--qwen4-quant", "UD-IQ2_XXS", "--dry-run"]
    )
    settings = _settings_from_args(ns)
    assert settings.preset == "qwen4-35b-gguf"
    assert settings.qwen4_quant == "UD-IQ2_XXS"
    assert settings.dry_run is True


def test_train_dry_run_qwen4_end_to_end(tmp_path: Path, capsys) -> None:
    code = main(
        [
            "train",
            "--preset",
            "qwen4-35b-gguf",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry_run"
    assert out["preset"] == "qwen4-35b-gguf"
    assert out["planned_from_pretrained"]["model_name"] == "unsloth/Qwen4-35B-A3B-GGUF"
