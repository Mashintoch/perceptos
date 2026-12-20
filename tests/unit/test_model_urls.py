"""Registry URLs: our exports' layout, and every pinned URL is immutable and https."""

from __future__ import annotations

import re

import pytest

from perceptos.models import spec
from perceptos.models.spec import REGISTRY, export_url

SHA = "f40cef2dd2d34d498487fe558f9647a516112b7b3bbaceb2668527ba73711089"


def test_export_url_layout() -> None:
    assert export_url("rfdetr-nano", SHA, "model.onnx", base="https://m.example/") == (
        f"https://m.example/rfdetr-nano/{SHA}/model.onnx"
    )


def test_export_url_uses_the_configured_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spec, "EXPORTS_BASE_URL", None)
    assert export_url("rfdetr-nano", SHA, "model.onnx") is None
    monkeypatch.setattr(spec, "EXPORTS_BASE_URL", "https://m.example")
    assert export_url("rfdetr-nano", SHA, "model.onnx") == (
        f"https://m.example/rfdetr-nano/{SHA}/model.onnx"
    )


def test_hosted_exports_follow_the_layout() -> None:
    for model in REGISTRY.values():
        if not model.export_script:
            continue
        for file in model.files:
            if file.sha256 is None:
                assert file.url is None, model.id
                continue
            assert file.url == export_url(model.id, file.sha256, file.name), model.id


def test_every_url_is_https_and_pinned() -> None:
    moving = re.compile(r"/(resolve|raw|blob)/(main|master|develop)/")
    for model in REGISTRY.values():
        for file in model.files:
            if file.url is None:
                continue
            assert file.url.startswith("https://"), file.url
            assert not moving.search(file.url), f"{model.id}: {file.url} follows a branch"
            assert file.sha256 and re.fullmatch(r"[0-9a-f]{64}", file.sha256), model.id
            assert file.size, f"{model.id}/{file.name} has no size pin"


def test_every_default_model_has_a_url_and_sha256() -> None:
    needed = set(spec.DEFAULTS.values())
    for model_id in list(needed):
        needed.update(spec.COMPANIONS.get(model_id, ()))
    for model_id in sorted(needed):
        model = REGISTRY[model_id]
        assert model.files, f"{model_id} has no files"
        for file in model.files:
            assert file.url, f"{model_id}/{file.name} has no URL"
            assert file.sha256 and file.size, f"{model_id}/{file.name} is not pinned"


def test_exports_are_hosted_on_the_public_bucket() -> None:
    for model_id in ("rfdetr-nano", "rfdetr-seg-nano", "marqo-nsfw-384"):
        file = REGISTRY[model_id].files[0]
        assert file.url == f"https://perceptos-models.mashintoch.com/{model_id}/{file.sha256}/model.onnx"


def test_url_check_script_needs_no_perceptos_dependencies() -> None:
    """publish.yml runs the URL check before installing anything (only the stdlib is there)."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "check_model_urls.py"
    code = (
        "import importlib.abc, runpy, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in {'perceptos', 'pydantic', 'numpy', 'yaml'}:\n"
        "            raise ImportError(f'blocked: {name}')\n"
        "sys.meta_path.insert(0, Block())\n"
        f"sys.argv = [{str(script)!r}, '--help']\n"
        f"runpy.run_path({str(script)!r}, run_name='__main__')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "--quick" in result.stdout
