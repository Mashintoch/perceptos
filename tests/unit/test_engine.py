"""Engine: keyless API, inputs (bytes, path, base64, URL policy), EXIF, HEIC, model routing."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
from PIL import Image as PILImage

import perceptos
from perceptos import Engine
from perceptos.api import engine as engine_mod
from perceptos.backend.default_backend import DefaultBackend
from perceptos.foundation.errors import (
    BackendUnavailableError,
    InputTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from perceptos.foundation.imaging import decode_base64, is_heif
from tests.conftest import png_bytes
from tests.unit.test_default_backend import FakeDetector


def _engine(**kw: object) -> Engine:
    backend = DefaultBackend(runners={"rfdetr-nano": FakeDetector([(1, 2, 10, 20)])})
    return Engine(default_backend=backend, **kw)  # type: ignore[arg-type]


def test_inputs_path_bytes_pil_base64_and_data_url(tmp_path: Path) -> None:
    eng = _engine()
    raw = png_bytes(40, 30)
    path = tmp_path / "x.png"
    path.write_bytes(raw)
    b64 = base64.b64encode(raw).decode()
    for result in (
        eng.detect(path),
        eng.detect(str(path)),
        eng.detect(raw),
        eng.detect(PILImage.open(io.BytesIO(raw))),
        eng.detect(image_base64=b64),
        eng.detect(image_base64=f"data:image/png;base64,{b64}"),
        eng.detect(f"data:image/png;base64,{b64}"),
    ):
        data = result.to_dict()
        assert data["image"] == {"width": 40, "height": 30} and data["model"]["id"] == "rfdetr-nano"


def test_exactly_one_input() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        _engine().detect(png_bytes(), image_base64="AAAA")
    with pytest.raises(ValidationError, match="exactly one"):
        _engine().detect()


def test_bad_base64_and_size_limit() -> None:
    with pytest.raises(ValidationError, match="base64"):
        decode_base64("not base64!!")
    with pytest.raises(ValidationError, match="base64"):
        decode_base64("data:image/png,rawtext")
    from perceptos.foundation.config import InputPolicy

    with pytest.raises(InputTooLargeError):
        decode_base64(base64.b64encode(b"x" * 2000).decode(), InputPolicy(max_bytes=1000))


def test_urls_are_opt_in_and_private_addresses_are_blocked() -> None:
    with pytest.raises(ValidationError, match="disabled"):
        _engine().detect(image_url="http://example.com/a.png")
    eng = _engine(allow_urls=True)
    for url in ("http://127.0.0.1/a.png", "http://10.0.0.5/a.png", "http://[::1]/a.png", "http://169.254.169.254/x"):
        with pytest.raises(ValidationError):
            eng.detect(image_url=url)
    with pytest.raises(ValidationError, match="credentials"):
        eng.detect(image_url="http://user:pw@example.com/a.png")


def test_exif_orientation_is_applied() -> None:
    img = PILImage.new("RGB", (40, 20), (10, 20, 30))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90° CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    data = _engine().detect(buf.getvalue()).to_dict()
    assert data["image"] == {"width": 20, "height": 40}


def test_heic_is_recognised_and_decode_only() -> None:
    fake = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + b"\x00" * 64
    assert is_heif(fake) and not is_heif(png_bytes())
    with pytest.raises(ValidationError):  # corrupt HEIC: decoded through pillow-heif, which rejects it
        _engine().detect(fake)
    from perceptos.foundation.config import Config, InputPolicy

    no_heif = Config.default().model_copy(update={"inputs": InputPolicy(allowed_formats=["PNG", "JPEG"])})
    with pytest.raises(UnsupportedMediaTypeError):
        _engine(config=no_heif).detect(fake)


def test_unsupported_format_is_415() -> None:
    buf = io.BytesIO()
    PILImage.new("RGB", (4, 4)).save(buf, format="PPM")
    with pytest.raises(UnsupportedMediaTypeError):
        _engine().detect(buf.getvalue())


def test_faces_alias_and_task_parsing() -> None:
    assert engine_mod.parse_task("faces").value == "face"
    with pytest.raises(ValidationError, match="unknown task"):
        engine_mod.parse_task("teleport")


def test_restricted_model_without_its_backend_is_unavailable() -> None:
    with pytest.raises(BackendUnavailableError, match=r"perceptos\[yunet\]"):
        _engine().run("face", png_bytes(), model="yunet")
    with pytest.raises(ValidationError, match="does not serve"):
        _engine().run("detect", png_bytes(), model="yunet")


def test_model_spec_reports_licence_for_gating() -> None:
    eng = _engine()
    spec = eng.model_spec("detect")
    assert spec is not None and spec.id == "rfdetr-nano" and spec.commercial_safe
    spec = eng.model_spec("depth", model="depth-anything-v2-base")
    assert spec is not None and not spec.commercial_safe


def test_module_level_functions_use_the_default_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_mod, "_default_engine", _engine())
    assert perceptos.detect(png_bytes()).detections[0].box.x_max == 10
