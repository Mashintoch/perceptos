"""The v1 HTTP server: every endpoint, the response schema, aliases, metering and licence gates.

Inference runs through the real `Engine` and `DefaultBackend` with fake model runners,
so no weights are needed.
"""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
from fastapi.testclient import TestClient

from perceptos import Engine
from perceptos.access.metering import RecordingMeter
from perceptos.backend.base import Backend
from perceptos.backend.default_backend import DefaultBackend
from perceptos.foundation.errors import ConfigurationError
from perceptos.foundation.schemas import (
    SCHEMA_VERSION,
    BoundingBox,
    ClassificationResult,
    Confidence,
    DepthResult,
    DetectionResult,
    Face,
    FaceResult,
    Image,
    ModerationResult,
    OcrResult,
    PoseResult,
    Result,
    Segment,
    SegmentationResult,
    Task,
    TextRegion,
)
from perceptos.server import CreditCosts, create_app
from tests.conftest import png_bytes
from tests.unit.test_default_backend import FakeDetector, FakePose, FakeScores


class FakeSeg(FakeDetector):
    def segment(self, pil: Any, **opts: Any) -> list[Segment]:
        return [Segment(label="dog", confidence=Confidence(value=0.8),
                        box=BoundingBox(x_min=1, y_min=1, x_max=9, y_max=9),
                        polygon=[(1.0, 1.0), (9.0, 1.0), (9.0, 9.0)], pixel_share=0.1)]


class FakeOcr(FakeDetector):
    def read(self, pil: Any, **opts: Any) -> list[TextRegion]:
        return [TextRegion(text="EXIT", confidence=Confidence(value=0.9), line_index=0, level="line")]


class FakeFaces(FakeDetector):
    def faces(self, pil: Any, **opts: Any) -> list[Face]:
        return [Face(label="face", confidence=Confidence(value=0.9),
                     box=BoundingBox(x_min=2, y_min=2, x_max=8, y_max=8), landmarks={"nose_tip": (5.0, 5.0)})]


class FakeDepth(FakeDetector):
    def predict(self, pil: Any, *, size: int = 518) -> np.ndarray:
        return np.arange(12, dtype=np.float32).reshape(3, 4)


class Boom(FakeDetector):
    def detect(self, pil: Any, **opts: Any) -> Any:
        raise RuntimeError("model exploded at /srv/secret")


class Slow(FakeDetector):
    def detect(self, pil: Any, **opts: Any) -> Any:
        time.sleep(1.0)
        return []


def fake_runners(**override: Any) -> dict[str, Any]:
    scores = FakeScores()
    runners = {
        "rfdetr-nano": FakeDetector([(1, 2, 10, 20)]),
        "rfdetr-seg-nano": FakeSeg(),
        "siglip2-base-224": scores,
        "marqo-nsfw-384": scores,
        "ppocrv5-mobile": FakeOcr(),
        "blazeface-full-range": FakeFaces(),
        "mediapipe-pose-full": FakePose(),
        "depth-anything-v2-small": FakeDepth(),
    }
    runners.update(override)
    return runners


def make_app(meter: RecordingMeter | None = None, *, runners: dict[str, Any] | None = None,
             backends: tuple[Backend, ...] = (), **kw: Any) -> tuple[TestClient, RecordingMeter]:
    meter = meter or RecordingMeter()
    engine = Engine(default_backend=DefaultBackend(runners=runners or fake_runners()), backends=backends)
    return TestClient(create_app(engine, meter=meter, **kw), raise_server_exceptions=False), meter


def upload(http: TestClient, task: str, data: bytes | None = None, **form: str) -> Any:
    return http.post(f"/v1/{task}", files={"image": ("i.png", data or png_bytes(32, 24), "image/png")}, data=form)


RESULT_TYPES: dict[str, type[Result]] = {
    "detect": DetectionResult, "classify": ClassificationResult, "ocr": OcrResult, "faces": FaceResult,
    "moderate": ModerationResult, "pose": PoseResult, "segment": SegmentationResult, "depth": DepthResult,
}
ITEMS = {"detect": "detections", "classify": "entries", "ocr": "regions", "faces": "faces",
         "moderate": "labels", "pose": "poses", "segment": "segments", "depth": "depth"}
CREDITS = {"detect": 1, "classify": 1, "ocr": 2, "faces": 1, "moderate": 2, "pose": 1, "segment": 1, "depth": 2}


@pytest.mark.parametrize("task", list(RESULT_TYPES))
def test_every_endpoint_on_a_tiny_image_matches_the_schema(task: str) -> None:
    http, meter = make_app()
    res = upload(http, task)
    assert res.status_code == 200, res.text
    body = res.json()
    # Envelope, schema version 1.
    assert body["schema_version"] == SCHEMA_VERSION == "1"
    assert body["task"] == ("face" if task == "faces" else task) and body["backend"] == "perceptos"
    assert set(body["model"]) == {"id", "licence", "class"} and body["model"]["class"] in {"green", "amber"}
    assert body["image"] == {"width": 32, "height": 24}
    assert body["request_id"].startswith("req_") and res.headers["X-Request-Id"] == body["request_id"]
    assert body["credits"] == CREDITS[task] and isinstance(body["latency_ms"], float)
    assert body[ITEMS[task]]
    # The JSON validates against the result model and round-trips unchanged.
    parsed = RESULT_TYPES[task].model_validate(body)
    assert parsed.to_dict() == body
    # Metering: reserved the task's cost, committed it, released nothing.
    assert [r.request.cost for r in meter.reserved] == [CREDITS[task]]
    assert [c for _, c in meter.committed] == [CREDITS[task]] and meter.released == []


def test_json_schema_has_the_envelope_fields() -> None:
    schema = DetectionResult.model_json_schema(by_alias=True, mode="serialization")
    for field in ("schema_version", "task", "backend", "model", "latency_ms", "image", "request_id",
                  "credits", "detections"):
        assert field in schema["properties"], field
    assert "class" in schema["$defs"]["ModelInfo"]["properties"]


def test_face_is_an_alias_of_faces() -> None:
    http, _ = make_app()
    a, b = upload(http, "face").json(), upload(http, "faces").json()
    for body in (a, b):
        body.pop("request_id"), body.pop("created_at"), body.pop("latency_ms")
    assert a == b and a["task"] == "face"


def test_inference_failure_releases_and_never_commits() -> None:
    http, meter = make_app(runners=fake_runners(**{"rfdetr-nano": Boom()}))
    res = upload(http, "detect")
    assert res.status_code == 500 and res.json()["error"]["type"] == "internal_error"
    assert "secret" not in res.text and res.json()["error"]["request_id"].startswith("req_")
    assert len(meter.reserved) == 1
    assert len(meter.released) == 1 and meter.released[0][0] is meter.reserved[0]
    assert meter.released[0][1] == "RuntimeError"
    assert meter.committed == []


def test_timeout_is_504_and_releases() -> None:
    http, meter = make_app(runners=fake_runners(**{"rfdetr-nano": Slow()}), inference_timeout=0.05)
    res = upload(http, "detect")
    assert res.status_code == 504 and res.json()["error"]["type"] == "timeout"
    assert [reason for _, reason in meter.released] == ["timeout"] and meter.committed == []


def test_bad_input_reserves_nothing() -> None:
    http, meter = make_app()
    junk = upload(http, "detect", b"junk")
    assert junk.status_code == 415 and junk.json()["error"]["type"] == "unsupported_media_type"
    corrupt = upload(http, "detect", b"\xff\xd8\xff\xe0" + b"\x00" * 64)  # JPEG header, no image
    assert corrupt.status_code == 422, corrupt.text
    assert "JPEG" in corrupt.json()["error"]["message"]
    for res in (junk, corrupt):
        assert "0x" not in res.json()["error"]["message"] and "<" not in res.json()["error"]["message"]
    assert upload(http, "detect", options=json.dumps({"conf": 7})).status_code == 422
    assert upload(http, "detect", options=json.dumps({"estimate_demographics": True})).status_code == 422
    assert http.post("/v1/teleport", files={"image": ("i", png_bytes(), "image/png")}).status_code == 404
    buf = io.BytesIO()
    PILImage.new("RGB", (4, 4)).save(buf, format="PPM")
    res = upload(http, "detect", buf.getvalue())
    assert res.status_code == 415 and res.json()["error"]["type"] == "unsupported_media_type"
    assert meter.reserved == []


def test_json_body_with_base64_and_urls_disabled() -> None:
    http, meter = make_app()
    b64 = base64.b64encode(png_bytes(32, 24)).decode()
    res = http.post("/v1/classify", json={"image_base64": b64, "options": {"labels": ["a", "b"], "top_k": 1}})
    assert res.status_code == 200 and [e["label"] for e in res.json()["entries"]] == ["a"]
    blocked = http.post("/v1/detect", json={"image_url": "http://10.0.0.1/x.png"})
    assert blocked.status_code == 422 and len(meter.reserved) == 1


def test_moderation_thresholds_per_call() -> None:
    http, _ = make_app()
    body = upload(http, "moderate", options=json.dumps({"thresholds": {"weapons": 0.9, "nsfw": 0.95}})).json()
    assert body["flagged"] is False and all(not label["flagged"] for label in body["labels"])


def test_quota_refusal_is_429_and_nothing_runs() -> None:
    from perceptos.foundation.errors import QuotaExceededError

    class Refusing(RecordingMeter):
        def reserve(self, request: Any) -> Any:
            raise QuotaExceededError("Monthly PerceptOS credits used up", limit=10, used=10,
                                     window_seconds=60, scope="quota", retry_after=30)

    detector = FakeDetector()
    http, _ = make_app(Refusing(), runners=fake_runners(**{"rfdetr-nano": detector}))
    res = upload(http, "detect")
    assert res.status_code == 429 and res.headers["Retry-After"] == "30" and detector.calls == []


def test_broken_meter_is_503_metering_unavailable() -> None:
    class Down(RecordingMeter):
        def reserve(self, request: Any) -> Any:
            raise ConnectionError("mashintoch-server unreachable")

    http, _ = make_app(Down())
    res = upload(http, "detect")
    assert res.status_code == 503 and res.json()["error"]["type"] == "metering_unavailable"


class FakeYuNet(Backend):
    name = "yunet"
    model_id = "yunet"
    supported_tasks = frozenset({Task.FACE})

    def infer(self, task: Task, image: Image, **options: object) -> Result:
        return FaceResult(backend=self.name, latency_ms=1.0)


def test_noncommercial_models_are_refused_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PERCEPTOS_ALLOW_NONCOMMERCIAL", raising=False)
    http, meter = make_app(backends=(FakeYuNet(),))
    for form in ({"model": "yunet"}, {"backend": "yunet"}):
        res = upload(http, "faces", **form)
        assert res.status_code == 403 and "PERCEPTOS_ALLOW_NONCOMMERCIAL" in res.json()["error"]["message"]
    assert upload(http, "depth", model="depth-anything-v2-base").status_code == 403
    assert meter.reserved == []

    monkeypatch.setenv("PERCEPTOS_ALLOW_NONCOMMERCIAL", "1")
    allowed, _ = make_app(backends=(FakeYuNet(),))
    res = upload(allowed, "faces", model="yunet")
    assert res.status_code == 200 and res.json()["model"]["id"] == "yunet"
    models = {m["id"]: m for m in allowed.get("/v1/models").json()["models"]}
    assert models["yunet"]["served"] is True and models["yunet"]["commercial_safe"] is False


def test_noncommercial_default_is_refused_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PERCEPTOS_ALLOW_NONCOMMERCIAL", raising=False)
    engine = Engine(default_backend=DefaultBackend(defaults={"depth": "depth-anything-v2-base"}))
    with pytest.raises(ConfigurationError, match="depth-anything-v2-base"):
        create_app(engine)
    create_app(engine, allow_noncommercial=True)


def test_credit_costs_come_from_a_file(tmp_path: Any) -> None:
    assert CreditCosts().as_dict() == {"detect": 1, "classify": 1, "face": 1, "segment": 1, "pose": 1,
                                       "ocr": 2, "moderate": 2, "depth": 2, "default": 1}
    path = tmp_path / "credits.yaml"
    path.write_text("tasks:\n  detect: 5\ndefault: 3\n", encoding="utf-8")
    http, _ = make_app(costs=CreditCosts.from_file(str(path)))
    assert upload(http, "detect").json()["credits"] == 5
    assert upload(http, "classify").json()["credits"] == 3
    bad = tmp_path / "bad.yaml"
    bad.write_text("tasks:\n  detect: 0\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        CreditCosts.from_file(str(bad))


def test_health_and_models() -> None:
    http, _ = make_app()
    health = http.get("/health").json()
    assert health["status"] == "ok" and health["schema_version"] == "1" and "depth" in health["tasks"]
    listed = {m["id"]: m for m in http.get("/v1/models").json()["models"]}
    assert listed["rfdetr-nano"]["default"] and listed["ultralytics-yolo11"]["served"] is False


def test_client_mode_quota_is_refunded_when_inference_fails() -> None:
    from perceptos import Client, InMemoryApiKeyValidator, Tier

    validator = InMemoryApiKeyValidator()
    validator.register_simple("k", principal_id="u", tier=Tier.PRO)
    client = Client.build(validator=validator)
    client.registry.unregister("perceptos")
    client.registry.register(DefaultBackend(runners=fake_runners(**{"rfdetr-nano": Boom()})))
    http = TestClient(create_app(client), raise_server_exceptions=False)
    headers = {"X-API-Key": "k"}
    res = http.post("/v1/detect", files={"image": ("i.png", png_bytes(), "image/png")}, headers=headers)
    assert res.status_code == 500
    assert http.get("/v1/usage", headers=headers).json()["overall"]["used"] == 0
    ok = http.post("/v1/ocr", files={"image": ("i.png", png_bytes(), "image/png")}, headers=headers)
    assert ok.status_code == 200 and http.get("/v1/usage", headers=headers).json()["overall"]["used"] == 2


def test_client_api_refunds_quota_when_inference_fails() -> None:
    from perceptos import Client, InMemoryApiKeyValidator, Tier

    validator = InMemoryApiKeyValidator()
    validator.register_simple("k", principal_id="u", tier=Tier.PRO)
    client = Client.build(validator=validator)
    client.registry.unregister("perceptos")
    client.registry.register(DefaultBackend(runners=fake_runners(**{"rfdetr-nano": Boom()})))
    with pytest.raises(RuntimeError):
        client.detection.detect(png_bytes(), api_key="k")
    assert client.usage("k").overall.used == 0
    client.ocr.extract_text(png_bytes(), api_key="k")
    assert client.usage("k").overall.used == 2


def test_one_process_with_a_concurrency_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from perceptos.server import serving_defaults

    monkeypatch.setenv("PERCEPTOS_MAX_CONCURRENCY", "3")
    monkeypatch.delenv("PERCEPTOS_THREADS", raising=False)
    monkeypatch.setenv("PERCEPTOS_ORT_THREADS", "2")
    assert serving_defaults() == {"max_concurrency": 3, "threads": 3, "ort_threads": 2}
    http, _ = make_app()
    health = http.get("/health").json()
    assert health["process"]["max_concurrency"] == 3
    http, _ = make_app(max_concurrency=1)
    assert http.get("/health").json()["process"]["max_concurrency"] == 1


def test_requests_over_the_concurrency_limit_wait_for_a_slot() -> None:
    from concurrent.futures import ThreadPoolExecutor

    meter = RecordingMeter()
    engine = Engine(default_backend=DefaultBackend(runners=fake_runners(**{"rfdetr-nano": Slow()})))
    app = create_app(engine, meter=meter, max_concurrency=1, inference_timeout=1.5)
    with TestClient(app, raise_server_exceptions=False) as http, ThreadPoolExecutor(2) as pool:
        codes = sorted(r.status_code for r in pool.map(lambda _: upload(http, "detect"), range(2)))
    # One ran (1 s); the other waited for the only slot and hit the 1.5 s timeout.
    assert codes == [200, 504]
    assert len(meter.committed) == 1 and [reason for _, reason in meter.released] == ["timeout"]
