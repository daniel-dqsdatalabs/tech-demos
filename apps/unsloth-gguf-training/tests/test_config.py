import pytest

from unsloth_gguf_lab.config import LabSettings, parse_offload_for_api


def test_offload_auto() -> None:
    assert parse_offload_for_api("auto") == "auto"


def test_offload_int() -> None:
    assert parse_offload_for_api("12") == 12


def test_bad_export_quant() -> None:
    with pytest.raises(ValueError):
        LabSettings(export_quantization="q4_k_m")
