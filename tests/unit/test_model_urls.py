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


def test_onnx_files_are_pinned_on_the_public_bucket() -> None:
    names = {m.id: [f.name for f in m.onnx_files] for m in REGISTRY.values() if m.onnx_files}
    assert names == {
        "blazeface-full-range": ["blaze_face_full_range.onnx"],
        "mediapipe-pose-full": ["pose_detector.onnx", "pose_landmarks.onnx"],  # in this order
    }
    for model_id in names:
        for file in REGISTRY[model_id].onnx_files:
            assert file.sha256 and re.fullmatch(r"[0-9a-f]{64}", file.sha256), file.name
            assert file.size and file.size > 0, file.name
            assert file.url == (
                f"https://perceptos-models.mashintoch.com/{model_id}/{file.sha256}/{file.name}"
            )


def test_onnx_files_leave_the_engine_files_unchanged() -> None:
    """The engine still downloads and runs MediaPipe's own files."""
    base = "https://storage.googleapis.com/mediapipe-models"
    assert REGISTRY["blazeface-full-range"].files == (
        spec.ModelFile(
            "blaze_face_full_range.tflite",
            f"{base}/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite",
            "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b",
            1_083_786,
        ),
    )
    assert REGISTRY["mediapipe-pose-full"].files == (
        spec.ModelFile(
            "pose_landmarker_full.task",
            f"{base}/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
            "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
            9_398_198,
        ),
    )
    for model in REGISTRY.values():
        assert "onnx_files" not in model.to_dict(), model.id


def test_no_restricted_model_has_onnx_files() -> None:
    assert not [m.id for m in REGISTRY.values() if m.restricted and m.onnx_files]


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
