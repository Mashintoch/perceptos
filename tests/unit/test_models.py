from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import re
import subprocess
from pathlib import Path
from typing import IO

import pytest

from perceptos import cli, models
from perceptos.backend.face_adapter import MODEL_ENV_VAR, YuNetFaceAdapter
from perceptos.foundation.errors import (
    BackendUnavailableError,
    ConfigurationError,
    ModelDownloadError,
)
from perceptos.foundation.schemas import Task
from perceptos.models import store

PAYLOAD = b"fake-onnx-bytes" * 1000


@pytest.fixture
def fake_spec(monkeypatch: pytest.MonkeyPatch) -> models.ModelSpec:
    spec = models.ModelSpec(
        id="yunet",
        task="face",
        licence_class=models.LicenceClass.AMBER,
        licence="MIT",
        licence_url="https://example.test/licence",
        source_url="https://example.test",
        files=(models.ModelFile("m.onnx", "https://example.test/m.onnx", hashlib.sha256(PAYLOAD).hexdigest()),),
        commercial_safe=False,
        extra="yunet",
    )
    monkeypatch.setitem(models.REGISTRY, "yunet", spec)
    return spec


class Opener:
    def __init__(self, payload: bytes = PAYLOAD) -> None:
        self.payload = payload
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float) -> IO[bytes]:
        self.urls.append(url)
        return io.BytesIO(self.payload)


def test_registry_entries_are_complete_and_pinned() -> None:
    for spec in models.REGISTRY.values():
        assert spec.task and spec.licence and spec.licence_url.startswith("https://"), spec.id
        assert spec.source_url.startswith("https://"), spec.id
        assert spec.files or spec.managed_by, spec.id
        for file in spec.files:
            if file.url is None:  # our own export, not hosted yet
                assert spec.export_script, spec.id
            else:
                assert "/raw/main/" not in file.url and "/resolve/main/" not in file.url, spec.id
            if file.sha256 is None:
                assert file.url is None and spec.id not in models.DEFAULTS.values(), spec.id
                continue
            assert re.fullmatch(r"[0-9a-f]{64}", file.sha256), (spec.id, file.name)
            assert file.size and file.size > 0, (spec.id, file.name)
        if spec.licence_class is models.LicenceClass.RED:
            assert not spec.commercial_safe and spec.extra, spec.id
        if not spec.commercial_safe:
            assert spec.extra and spec.id not in models.DEFAULTS.values(), spec.id
    with pytest.raises(ConfigurationError, match="unknown model"):
        models.get_spec("nope")


def test_defaults_match_model_licences_doc() -> None:
    assert models.DEFAULTS == {
        "detect": "rfdetr-nano",
        "classify": "siglip2-base-224",
        "ocr": "ppocrv5-mobile",
        "face": "blazeface-full-range",
        "moderate": "marqo-nsfw-384",
        "pose": "mediapipe-pose-full",
        "segment": "rfdetr-seg-nano",
        "depth": "depth-anything-v2-small",
    }
    for task, spec in models.defaults().items():
        assert spec.serves(task) and spec.commercial_safe and spec.extra is None
    assert models.get_spec("blazeface-full-range").licence_class is models.LicenceClass.GREEN
    assert {s.extra for s in models.REGISTRY.values() if s.extra} >= {
        "ultralytics", "deepface", "insightface", "yunet", "noncommercial"
    }
    for spec in models.defaults().values():  # every default is pinned, exports included
        assert all(f.sha256 and f.size for f in spec.files), spec.id


def test_no_weights_are_tracked_by_git() -> None:
    root = Path(__file__).resolve().parents[2]
    try:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    weights = [f for f in tracked if f.endswith((".onnx", ".tflite", ".task", ".pt", ".safetensors"))]
    assert weights == []


def test_cache_dir_env_override_and_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(models.CACHE_ENV_VAR, str(tmp_path / "c"))
    assert models.cache_dir() == tmp_path / "c"
    assert models.model_path("yunet").parent == tmp_path / "c" / "yunet"
    monkeypatch.delenv(models.CACHE_ENV_VAR)
    assert "perceptos" in str(models.cache_dir())


def test_pull_downloads_verifies_and_caches(fake_spec: models.ModelSpec) -> None:
    opener = Opener()
    path = models.pull("yunet", opener=opener)
    assert path.read_bytes() == PAYLOAD and path == models.model_path("yunet")
    assert opener.urls == [fake_spec.files[0].url]
    assert [p.name for p in path.parent.iterdir()] == ["m.onnx"]  # no temp files left
    assert models.verify("yunet")


def test_cache_hit_does_not_download(fake_spec: models.ModelSpec) -> None:
    models.pull("yunet", opener=Opener())
    again = Opener(b"different")
    models.pull("yunet", opener=again)
    assert again.urls == []
    models.pull("yunet", opener=Opener(), force=True)


def test_checksum_mismatch_deletes_and_raises(fake_spec: models.ModelSpec) -> None:
    with pytest.raises(ModelDownloadError, match="checksum mismatch"):
        models.pull("yunet", opener=Opener(b"tampered"))
    assert list(models.model_dir("yunet").iterdir()) == []
    assert not models.is_cached("yunet")


def test_network_failure_is_a_model_error(fake_spec: models.ModelSpec) -> None:
    def broken(url: str, timeout: float) -> IO[bytes]:
        raise OSError("connection refused")

    with pytest.raises(ModelDownloadError, match="cannot download"):
        models.pull("yunet", opener=broken)
    assert list(models.model_dir("yunet").iterdir()) == []


def test_verify_detects_corruption(fake_spec: models.ModelSpec) -> None:
    assert not models.verify("yunet")  # not cached
    path = models.pull("yunet", opener=Opener())
    path.write_bytes(b"corrupted")
    assert not models.verify("yunet")


def test_ensure_downloads_on_first_use_and_checks_cached_files(fake_spec: models.ModelSpec) -> None:
    opener = Opener()
    paths = models.ensure("yunet", opener=opener)
    assert paths["m.onnx"].read_bytes() == PAYLOAD and len(opener.urls) == 1
    assert models.ensure("yunet", opener=opener) == paths and len(opener.urls) == 1
    paths["m.onnx"].write_bytes(b"tampered!")
    os.utime(paths["m.onnx"], ns=(1, 1))  # new mtime: hashed again
    with pytest.raises(ModelDownloadError, match="does not match"):
        models.ensure("yunet", opener=opener)


def test_ensure_without_auto_download_says_how_to_pull(fake_spec: models.ModelSpec) -> None:
    with pytest.raises(BackendUnavailableError, match="perceptos models pull yunet"):
        models.ensure("yunet", auto_download=False)


def test_hosted_export_downloads_from_the_public_bucket() -> None:
    spec = models.REGISTRY["rfdetr-nano"]
    opener = Opener(PAYLOAD)
    with pytest.raises(ModelDownloadError, match="size mismatch"):  # the fake payload isn't the export
        models.ensure("rfdetr-nano", opener=opener)
    assert opener.urls == [
        f"https://perceptos-models.mashintoch.com/rfdetr-nano/{spec.files[0].sha256}/model.onnx"
    ]
    assert not models.model_dir("rfdetr-nano").joinpath("model.onnx").exists()


def test_pinned_export_not_hosted_points_to_the_script(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = models.REGISTRY["rfdetr-nano"]
    unhosted = dataclasses.replace(spec, files=(dataclasses.replace(spec.files[0], url=None),))
    monkeypatch.setitem(models.REGISTRY, "rfdetr-nano", unhosted)
    with pytest.raises(ModelDownloadError, match=r"pinned .* not hosted yet.*export_rfdetr.py"):
        models.ensure("rfdetr-nano")
    built = models.model_dir("rfdetr-nano") / "model.onnx"
    built.parent.mkdir(parents=True)
    built.write_bytes(PAYLOAD)  # a local build that does not match the registry pin
    models.record_local_pin("rfdetr-nano", "model.onnx", hashlib.sha256(PAYLOAD).hexdigest())
    with pytest.raises(ModelDownloadError, match="pinned toolchain"):
        models.ensure("rfdetr-nano")  # the registry pin wins over a local pin


def test_unpinned_export_uses_a_local_pin() -> None:
    with pytest.raises(ModelDownloadError, match="no built file yet"):
        models.ensure("rfdetr-small")
    built = models.model_dir("rfdetr-small") / "model.onnx"
    built.parent.mkdir(parents=True)
    built.write_bytes(PAYLOAD)
    models.record_local_pin("rfdetr-small", "model.onnx", hashlib.sha256(PAYLOAD).hexdigest())
    assert models.ensure("rfdetr-small")["model.onnx"] == built
    assert models.verify("rfdetr-small")


def test_size_mismatch_is_rejected(monkeypatch: pytest.MonkeyPatch, fake_spec: models.ModelSpec) -> None:
    file = fake_spec.files[0]
    sized = models.ModelSpec(**{**fake_spec.__dict__, "files": (models.ModelFile(file.name, file.url, file.sha256, len(PAYLOAD) + 1),)})
    monkeypatch.setitem(models.REGISTRY, "yunet", sized)
    with pytest.raises(ModelDownloadError, match="size mismatch"):
        models.pull("yunet", opener=Opener())


def test_restricted_models_warn_once() -> None:
    models.store._verified.clear()  # pylint: disable=protected-access
    with pytest.warns(models.RestrictedModelWarning, match="ultralytics"):
        models.warn_if_restricted("ultralytics-yolo11")
    models.warn_if_restricted("ultralytics-yolo11")  # no second warning (pytest would not fail either way)
    models.warn_if_restricted("rfdetr-nano")  # amber + commercial-safe: silent


def test_adapter_without_model_tells_you_to_pull(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    with pytest.raises(BackendUnavailableError, match="perceptos models pull yunet"):
        YuNetFaceAdapter().warm_up()


def test_adapter_resolves_cached_model_and_env_override(
    fake_spec: models.ModelSpec, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    cached = models.pull("yunet", opener=Opener())
    adapter = YuNetFaceAdapter()
    assert adapter._resolve_model_path() == cached  # pylint: disable=protected-access
    other = tmp_path / "mine.onnx"
    other.write_bytes(b"x")
    monkeypatch.setenv(MODEL_ENV_VAR, str(other))
    assert adapter._resolve_model_path() == other  # pylint: disable=protected-access
    explicit = tmp_path / "explicit.onnx"
    explicit.write_bytes(b"x")
    assert YuNetFaceAdapter(model_path=explicit)._resolve_model_path() == explicit  # pylint: disable=protected-access


def test_adapter_auto_download_only_when_enabled(
    fake_spec: models.ModelSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MODEL_ENV_VAR, raising=False)
    opener = Opener()
    monkeypatch.setattr(store, "_urlopen", opener)
    off = YuNetFaceAdapter()
    with pytest.raises(BackendUnavailableError):
        off._resolve_model_path()  # pylint: disable=protected-access
    assert opener.urls == []
    on = YuNetFaceAdapter()
    on.default_auto_download = True
    assert on._resolve_model_path() == models.model_path("yunet")  # pylint: disable=protected-access
    assert opener.urls == [fake_spec.files[0].url]


def test_config_flag_reaches_backends() -> None:
    from perceptos import Client
    from perceptos.foundation.config import Config

    adapter = YuNetFaceAdapter()
    client = Client.build(config=Config.default().model_copy(update={"auto_download_models": True}))
    client.registry.register(adapter)
    assert adapter.default_auto_download is True
    assert Task.FACE in adapter.supported_tasks


def test_models_cli(
    fake_spec: models.ModelSpec, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(store, "_urlopen", Opener())
    assert cli.main(["models", "list"]) == 0
    listing = capsys.readouterr().out
    assert "rfdetr-nano" in listing and "(default)" in listing and "[perceptos[ultralytics]]" in listing
    assert cli.main(["models", "verify"]) == 0
    assert cli.main(["models", "pull", "yunet"]) == 0
    assert "yunet: ok (amber, verified" in capsys.readouterr().out
    assert cli.main(["models", "path", "yunet"]) == 0
    pulled = capsys.readouterr().out.strip()
    assert Path(pulled).read_bytes() == PAYLOAD
    assert cli.main(["models", "verify"]) == 0
    Path(pulled).write_bytes(b"bad")
    assert cli.main(["models", "verify"]) == 1
    assert "MISMATCH" in capsys.readouterr().out
    assert cli.main(["models", "pull", "nope"]) == 1




def test_models_pull_defaults_all_and_prepare(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from perceptos.backend.default_backend import DefaultBackend

    pulled: list[str] = []
    prepared: list[str] = []

    class FakeRunner:
        def __init__(self, mid: str) -> None:
            self.mid = mid

        def precompute(self) -> None:
            prepared.append(self.mid)

    monkeypatch.setattr(models, "pull", lambda mid, force=False: pulled.append(mid))
    monkeypatch.setattr(models, "verify", lambda mid: True)
    monkeypatch.setattr(DefaultBackend, "runner", lambda self, mid: FakeRunner(mid))

    assert cli.main(["models", "pull"]) == 0
    assert set(pulled) == set(models.DEFAULTS.values()) and set(prepared) == set(pulled)
    pulled.clear(), prepared.clear()
    assert cli.main(["models", "pull", "--all"]) == 0
    assert set(pulled) == {s.id for s in models.REGISTRY.values() if s.files}
    assert "yunet" not in prepared  # runs in its own backend, so only downloaded and verified
    pulled.clear(), prepared.clear()
    assert cli.main(["models", "pull", "siglip2-base-224", "--no-prepare"]) == 0
    assert pulled == ["siglip2-base-224"] and prepared == []
    assert cli.main(["models", "pull", "yunet", "--all"]) == 1
    capsys.readouterr()


def test_models_pull_explains_missing_linux_graphics_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A headless Linux box without libEGL gets the packages to install, not a traceback."""
    from types import SimpleNamespace

    from perceptos.backend.runners import simple

    model = tmp_path / "blaze_face_full_range.tflite"
    model.write_bytes(b"tflite")

    def create_from_options(options: object) -> None:
        raise OSError("libEGL.so.1: cannot open shared object file: No such file or directory")

    vision = SimpleNamespace(
        FaceDetector=SimpleNamespace(create_from_options=create_from_options),
        FaceDetectorOptions=lambda **kw: kw,
        RunningMode=SimpleNamespace(IMAGE="image"),
    )
    monkeypatch.setattr(simple, "_mediapipe", lambda: (object(), lambda **kw: kw, vision))
    monkeypatch.setattr(models, "pull", lambda mid, force=False: None)
    monkeypatch.setattr(models, "verify", lambda mid: True)
    monkeypatch.setattr(models, "ensure", lambda mid, auto_download=True: {model.name: model})

    assert cli.main(["models", "pull", "blazeface-full-range"]) == 1
    out = capsys.readouterr().out
    assert "blazeface-full-range: FAILED: mediapipe could not load a system graphics library (libEGL.so.1" in out
    assert "sudo apt-get update && sudo apt-get install -y libegl1 libgles2 libgl1" in out


def test_mediapipe_other_os_errors_pass_through() -> None:
    from perceptos.backend.runners.simple import _mediapipe_native

    with pytest.raises(OSError, match="disk full"), _mediapipe_native():
        raise OSError("disk full")


def test_siglip_precompute_caches_label_embeddings() -> None:
    from perceptos.backend.runners.siglip import SiglipRunner

    runner = SiglipRunner("siglip2-base-224")
    calls: list[str] = []
    runner.load = lambda: calls.append("load")  # type: ignore[method-assign]
    runner.prepare_text_split = lambda: calls.append("split")  # type: ignore[method-assign,assignment,return-value]
    runner._fixed_embeddings = lambda: calls.append("labels")  # type: ignore[method-assign,assignment]  # pylint: disable=protected-access
    runner._moderation_embeddings = lambda: calls.append("moderation")  # type: ignore[method-assign,assignment]  # pylint: disable=protected-access
    runner._sess_text = object()  # pylint: disable=protected-access
    runner.precompute()
    assert calls == ["load", "split", "labels", "moderation"]
    assert runner._sess_text is None  # pylint: disable=protected-access  # serving the defaults never needs it
