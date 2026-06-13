"""Phase 0 foundation tests."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from backend.cli.main import main


ROOT = Path(__file__).resolve().parents[2]


def test_core_modules_import() -> None:
    """The Phase 0 module skeleton should remain importable."""
    modules = [
        "backend.core.instrumentation",
        "backend.core.intervention",
        "backend.core.causal_tracing",
        "backend.core.localization",
        "backend.core.circuit_discovery",
        "backend.core.prompt_diff",
        "backend.core.representation",
        "backend.core.features",
        "backend.core.safety_metrics",
        "backend.core.experiment",
        "backend.datasets.loaders",
        "backend.utils.statistics",
    ]

    for module in modules:
        importlib.import_module(module)


def test_backend_requirements_points_to_canonical_file() -> None:
    """Dependency declarations should not drift between root and backend files."""
    backend_requirements = ROOT / "backend" / "requirements.txt"

    assert backend_requirements.read_text(encoding="utf-8").strip().endswith(
        "-r ../requirements.txt"
    )


def test_pyproject_exposes_glassbox_script() -> None:
    """Packaging metadata should define the glassbox executable entrypoint."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert 'glassbox = "backend.cli.main:main"' in pyproject


def test_cli_help_resolves(capsys: pytest.CaptureFixture[str]) -> None:
    """The glassbox command should resolve and print top-level help."""
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Causal interpretability workbench" in captured.out
    assert "experiment" in captured.out


def test_planned_subcommands_fail_clearly(capsys: pytest.CaptureFixture[str]) -> None:
    """Stub commands should fail explicitly until their implementation phases land."""
    with pytest.raises(SystemExit) as exc_info:
        main(["experiment"])

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "planned for a later implementation phase" in captured.err
