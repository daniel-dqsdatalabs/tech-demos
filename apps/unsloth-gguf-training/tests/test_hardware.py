from unsloth_gguf_lab.hardware import detect_hardware


def test_force_dry_run() -> None:
    hw = detect_hardware(force_dry_run=True)
    assert hw.mode == "dry_run"
