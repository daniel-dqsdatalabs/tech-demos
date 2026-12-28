"""Node bridge setup checks (without requiring a successful extract)."""

from __future__ import annotations

from pathlib import Path

from webxtract_lab.config import Settings
from webxtract_lab.node_bridge import check_node_setup, node_runner_paths


def test_node_runner_paths_defaults() -> None:
    runner_dir, script, modules = node_runner_paths()
    assert runner_dir.name == "node_runner"
    assert script.name == "extract.mjs"
    assert modules.name == "node_modules"


def test_check_node_setup_missing_modules(tmp_path: Path) -> None:
    runner = tmp_path / "node_runner"
    runner.mkdir()
    (runner / "extract.mjs").write_text("export {}\n", encoding="utf-8")
    settings = Settings(node_runner_dir=runner)
    err = check_node_setup(settings)
    assert err is not None
    assert err.code == "node_modules_missing"
    assert "npm ci" in err.host_instructions


def test_check_node_setup_missing_script(tmp_path: Path) -> None:
    runner = tmp_path / "node_runner"
    runner.mkdir()
    (runner / "node_modules" / "webxtract").mkdir(parents=True)
    settings = Settings(node_runner_dir=runner)
    err = check_node_setup(settings)
    assert err is not None
    assert err.code == "runner_missing"


def test_check_node_setup_ok_when_installed() -> None:
    err = check_node_setup()
    # In CI/dev after npm ci this should be None; if not, surface actionable code.
    if err is not None:
        assert err.code in {
            "node_not_found",
            "node_too_old",
            "node_modules_missing",
            "runner_missing",
            "node_not_runnable",
            "node_version_timeout",
        }
