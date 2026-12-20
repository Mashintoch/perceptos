"""The horasis shim re-exports perceptos and warns."""

from __future__ import annotations

import importlib
import os
import sys
import warnings

import pytest

import perceptos


def _fresh_import(name: str) -> object:
    for mod in [m for m in sys.modules if m == "horasis" or m.startswith("horasis.")]:
        del sys.modules[mod]
    return importlib.import_module(name)


def test_import_horasis_warns_and_reexports() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        horasis = _fresh_import("horasis")
    assert any(issubclass(w.category, FutureWarning) for w in caught)
    assert horasis.__version__ == perceptos.__version__  # type: ignore[attr-defined]
    assert horasis.PerceptosError is perceptos.PerceptosError  # type: ignore[attr-defined]
    assert horasis.HorasisError is perceptos.PerceptosError  # type: ignore[attr-defined]
    assert horasis.Engine is perceptos.Engine  # type: ignore[attr-defined]


def test_horasis_submodules_alias_perceptos() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        _fresh_import("horasis")
        schemas = importlib.import_module("horasis.foundation.schemas")
    from perceptos.foundation import schemas as real

    assert schemas is real


def test_old_env_names_are_copied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PERCEPTOS_SOMETHING", raising=False)
    monkeypatch.setenv("HORASIS_SOMETHING", "x")
    monkeypatch.setenv("HORASIS_KEPT", "old")
    monkeypatch.setenv("PERCEPTOS_KEPT", "new")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fresh_import("horasis")
    assert os.environ["PERCEPTOS_SOMETHING"] == "x"
    assert os.environ["PERCEPTOS_KEPT"] == "new"
    assert any("HORASIS_SOMETHING" in str(w.message) for w in caught)
    monkeypatch.delenv("PERCEPTOS_SOMETHING")


def test_cli_warns_and_runs_perceptos(capsys: pytest.CaptureFixture[str]) -> None:
    from horasis._cli import main

    sys.argv = ["horasis", "--version"]
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    assert "now `perceptos`" in captured.err
    assert perceptos.__version__ in captured.out
