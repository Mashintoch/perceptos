"""CLI and HTTP server tests (all with fake backends)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from perceptos import cli
from perceptos.access.keys import InMemoryApiKeyValidator
from perceptos.access.tiers import Tier
from perceptos.api.client import Client
from perceptos.backend.registry import BackendRegistry
from perceptos.backend.remote_adapter import RemoteAdapter
from perceptos.foundation.config import Config, InputPolicy, QuotaRule, RateRule, TierRule
from perceptos.foundation.errors import (
    AccessDeniedError,
    InvalidApiKeyError,
    RateLimitedError,
    ValidationError,
)
from perceptos.foundation.schemas import (
    BoundingBox,
    Confidence,
    Detection,
    DetectionResult,
    Image,
    OcrResult,
    PoseResult,
    Result,
    SegmentationResult,
    Task,
    TextRegion,
)
from perceptos.server import create_app, parse_options
from tests.conftest import FakeBackend, png_bytes


class Scripted(FakeBackend):
    """Returns recognisable results and records the options it received."""

    def __init__(self, name: str = "fake", tasks: frozenset[Task] | None = None) -> None:
        super().__init__(name, tasks or frozenset(Task))
        self.options: list[dict[str, Any]] = []

    def infer(self, task: Task, image: Image, **options: object) -> Result:
        self.options.append(dict(options))
        if task is Task.DETECT:
            det = Detection(
                label="cat",
                confidence=Confidence(value=0.9),
                box=BoundingBox(x_min=1, y_min=2, x_max=30, y_max=40),
            )
            return DetectionResult(backend=self.name, latency_ms=1.0, detections=[det])
        if task is Task.OCR:
            region = TextRegion(text="HELLO", confidence=Confidence(value=0.8), line_index=0)
            return OcrResult(backend=self.name, latency_ms=1.0, regions=[region])
        if task is Task.SEGMENT:
            return SegmentationResult(backend=self.name, latency_ms=1.0)
        if task is Task.POSE:
            return PoseResult(backend=self.name, latency_ms=1.0)
        return super().infer(task, image, **options)


PNG_SIGNATURE = bytes([0x89]) + b"PNG" + bytes([0x0D, 0x0A, 0x1A, 0x0A])


def make_client(**tier_kw: Any) -> tuple[Client, Scripted]:
    backend = Scripted()
    config = Config(
        default_backend="fake",
        tiers={
            "pro": TierRule(name="pro", quota=QuotaRule(limit=100, window_seconds=3600), **tier_kw)
        },
        inputs=InputPolicy(max_bytes=5000),
    )
    validator = InMemoryApiKeyValidator()
    validator.register_simple("good", principal_id="u", tier=Tier.PRO)
    validator.register_simple("scoped", principal_id="s", tier=Tier.PRO, scopes=["ocr"])
    validator.register_simple("old", principal_id="o", tier=Tier.PRO, expires_at=1.0)
    registry = BackendRegistry()
    registry.register(backend)
    return Client(config=config, registry=registry, validator=validator), backend


@pytest.fixture
def served() -> tuple[TestClient, Scripted, Client]:
    client, backend = make_client()
    return TestClient(create_app(client)), backend, client


def post(http: TestClient, task: str, key: str | None = "good", **form: str) -> Any:
    headers = {"X-API-Key": key} if key else {}
    return http.post(
        f"/v1/{task}", files={"image": ("i.png", png_bytes(), "image/png")}, data=form, headers=headers
    )


# Server


def test_health_lists_backends_without_auth(served: Any) -> None:
    http, _, _ = served
    body = http.get("/health").json()
    assert body["status"] == "ok" and "detect" in body["backends"]["fake"]


def test_detect_roundtrip_and_options_forwarding(served: Any) -> None:
    http, backend, _ = served
    res = post(http, "detect", options=json.dumps({"conf": 0.4}))
    assert res.status_code == 200
    body = res.json()
    assert body["task"] == "detect" and body["detections"][0]["label"] == "cat"
    assert backend.options[-1] == {"conf": 0.4}


def test_usage_endpoint(served: Any) -> None:
    http, _, _ = served
    post(http, "ocr")
    usage = http.get("/usage", headers={"X-API-Key": "good"}).json()
    assert usage["principal_id"] == "u" and usage["overall"]["used"] == 2  # ocr costs 2
    assert http.get("/usage").status_code == 401


@pytest.mark.parametrize(
    ("kwargs", "status", "kind"),
    [
        ({"key": None}, 401, "invalid_api_key"),
        ({"key": "nope"}, 401, "invalid_api_key"),
        ({"key": "old"}, 401, "expired_api_key"),
        ({"key": "scoped", "task": "detect"}, 403, "forbidden"),
        ({"task": "teleport"}, 404, "unknown_task"),
        ({"options": "{bad json"}, 422, "invalid_request"),
        ({"options": json.dumps({"save": True})}, 422, "invalid_request"),
        ({"options": json.dumps({"conf": "high"})}, 422, "invalid_request"),
        ({"options": json.dumps([1])}, 422, "invalid_request"),
        ({"backend": "ghost"}, 501, "backend_unavailable"),
    ],
)
def test_error_mapping(served: Any, kwargs: dict[str, Any], status: int, kind: str) -> None:
    http, _, _ = served
    kw = dict(kwargs)
    task = kw.pop("task", "detect")
    key = kw.pop("key", "good")
    res = post(http, task, key, **kw)
    assert res.status_code == status
    assert res.json()["error"]["type"] == kind


def test_garbage_and_oversized_uploads(served: Any) -> None:
    http, _, _ = served
    bad = http.post(
        "/v1/detect", files={"image": ("i", b"junk", "image/png")}, headers={"X-API-Key": "good"}
    )
    assert bad.status_code == 415 and bad.json()["error"]["type"] == "unsupported_media_type"
    corrupt = http.post(
        "/v1/detect",
        files={"image": ("i", PNG_SIGNATURE + bytes(32), "image/png")},
        headers={"X-API-Key": "good"},
    )
    assert corrupt.status_code == 422 and "PNG" in corrupt.json()["error"]["message"]
    big = http.post(
        "/v1/detect", files={"image": ("i", b"x" * 6000, "image/png")}, headers={"X-API-Key": "good"}
    )
    assert big.status_code == 413 and big.json()["error"]["type"] == "too_large"


def test_quota_and_rate_errors_carry_retry_after() -> None:
    client, _ = make_client(rate=RateRule(per_minute=60, burst=1))
    http = TestClient(create_app(client))
    assert post(http, "detect").status_code == 200
    limited = post(http, "detect")
    assert limited.status_code == 429
    err = limited.json()["error"]
    assert err["type"] == "rate_limited" and err["limit"] == 60 and err["retry_after"] > 0
    assert int(limited.headers["Retry-After"]) >= 1

    tiny = make_client()[0]
    tiny_config = tiny.config.model_copy(
        update={"tiers": {"pro": TierRule(name="pro", quota=QuotaRule(limit=1, window_seconds=60))}}
    )
    validator = InMemoryApiKeyValidator()
    validator.register_simple("good", principal_id="u", tier=Tier.PRO)
    registry = BackendRegistry()
    registry.register(Scripted())
    http2 = TestClient(create_app(Client(config=tiny_config, registry=registry, validator=validator)))
    post(http2, "detect")
    over = post(http2, "detect")
    body = over.json()["error"]
    assert over.status_code == 429 and body["type"] == "quota_exceeded"
    assert (body["limit"], body["scope"]) == (1, "quota") and "Retry-After" in over.headers


def test_backend_failure_does_not_leak_internals() -> None:
    class Crash(Scripted):
        def infer(self, task: Task, image: Image, **options: object) -> Result:
            raise RuntimeError("secret path /srv/models")

    client, _ = make_client()
    client.registry.register(Crash("crash"))
    http = TestClient(create_app(client), raise_server_exceptions=False)
    res = post(http, "detect", backend="crash")
    assert res.status_code == 500
    assert "secret" not in res.text


def test_parse_options_accepts_empty_and_valid() -> None:
    assert parse_options("detect", None) == {} and parse_options("detect", "") == {}
    assert parse_options("ocr", '{"min_confidence": 1}') == {"min_confidence": 1}
    with pytest.raises(ValidationError):
        parse_options("detect", '{"max_det": true}')  # bool is not an int here


# Remote adapter against the server


def test_remote_adapter_talks_to_the_server() -> None:
    server_client, backend = make_client()
    http = TestClient(create_app(server_client), base_url="http://perceptos.test")
    remote = RemoteAdapter(endpoint_url="http://perceptos.test", api_key="good", client=http)
    result = remote.infer(Task.OCR, Image.from_bytes(png_bytes()))
    assert isinstance(result, OcrResult) and result.text == "HELLO" and result.backend == "remote"

    local_client = Client.build(
        config=server_client.config.model_copy(update={"default_backend": "remote"}),
        validator=_validator("local"),
        backends=[remote],
    )
    detected = local_client.detection.detect(png_bytes(), api_key="local", options={"conf": 0.5})
    assert detected.detections[0].label == "cat" and detected.backend == "remote"
    assert backend.options[-1]["conf"] == 0.5


def _validator(key: str) -> InMemoryApiKeyValidator:
    v = InMemoryApiKeyValidator()
    v.register_simple(key, principal_id="l", tier=Tier.PRO)
    return v


def test_remote_adapter_maps_server_errors_back_to_exceptions() -> None:
    server_client, _ = make_client(rate=RateRule(per_minute=60, burst=1))
    http = TestClient(create_app(server_client), base_url="http://perceptos.test")
    img = Image.from_bytes(png_bytes())

    def adapter(key: str) -> RemoteAdapter:
        return RemoteAdapter(
            endpoint_url="http://perceptos.test", api_key=key, client=http, max_retries=0
        )

    with pytest.raises(InvalidApiKeyError):
        adapter("wrong").infer(Task.DETECT, img)
    with pytest.raises(AccessDeniedError):
        adapter("scoped").infer(Task.DETECT, img)
    adapter("good").infer(Task.DETECT, img)
    with pytest.raises(RateLimitedError) as info:
        adapter("good").infer(Task.DETECT, img)
    assert info.value.limit == 60 and info.value.retry_after is not None


# CLI


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(cli, "_default_backends", lambda args: [Scripted("fake")])
    monkeypatch.setattr(cli.PluginLoader, "discover_entry_points", lambda self: [])
    image = tmp_path / "pic.png"
    image.write_bytes(png_bytes(64, 48))
    return image


def test_cli_text_and_json_output(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["detect", str(cli_env), "--backend", "fake"]) == 0
    text = capsys.readouterr().out
    assert "cat" in text and "0.90" in text and "[1, 2, 30, 40]" in text
    assert cli.main(["detect", str(cli_env), "--backend", "fake", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["detections"][0]["label"] == "cat"


def test_cli_text_format_for_each_command(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for command in ("classify", "ocr", "faces", "moderate", "segment", "pose"):
        assert cli.main([command, str(cli_env), "--backend", "fake"]) == 0
    capsys.readouterr()
    assert cli.main(["ocr", str(cli_env), "--backend", "fake"]) == 0
    assert capsys.readouterr().out.strip() == "HELLO"
    assert cli.main(["faces", str(cli_env), "--backend", "fake"]) == 0
    assert "(nothing found)" in capsys.readouterr().out


def test_cli_min_conf_draw_and_errors(
    cli_env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_png = tmp_path / "drawn.png"
    code = cli.main(
        ["detect", str(cli_env), "--backend", "fake", "--min-conf", "0.95", "--draw", str(out_png)]
    )
    assert code == 0 and out_png.is_file()
    assert "(nothing found)" in capsys.readouterr().out
    assert cli.main(["detect", str(tmp_path / "missing.png"), "--backend", "fake"]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli.main(["detect", str(cli_env), "--backend", "ghost"]) == 1


def test_cli_urls_blocked_by_default(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["detect", "https://example.com/a.png", "--backend", "fake"]) == 1
    assert "disabled" in capsys.readouterr().err


def test_cli_backends_command(cli_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["backends"]) == 0
    text = capsys.readouterr().out
    assert "perceptos" in text and "fake" in text and "builtin" in text
    assert cli.main(["backends", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    names = {b["name"]: b for b in data["backends"]}
    assert {"perceptos", "fake"} <= set(names) and "depth" in names["perceptos"]["tasks"]


def test_cli_lists_plugins_including_broken_ones(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from importlib.metadata import EntryPoint

    good = EntryPoint("goodplug", "tests.unit.test_surfaces:PluginBackend", "perceptos.backends")
    broken = EntryPoint("brokenplug", "no_such_module:Thing", "perceptos.backends")
    monkeypatch.setattr(cli.PluginLoader, "discover_entry_points", lambda self: [good, broken])
    assert cli.main(["backends", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    plug = next(b for b in data["backends"] if b["name"] == "plugged")
    assert plug["origin"] == "plugin"
    assert data["failed_plugins"][0]["name"] == "brokenplug"


class PluginBackend(FakeBackend):
    def __init__(self) -> None:
        super().__init__("plugged")


def test_cli_serve_runs_keyless_or_with_keys_and_version_flag(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    served: list[Any] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append(app))
    monkeypatch.delenv("PERCEPTOS_API_KEY", raising=False)
    assert cli.main(["serve"]) == 0
    assert "no API keys configured" in capsys.readouterr().out
    keyless = TestClient(served[-1])
    assert keyless.get("/health").status_code == 200 and keyless.get("/usage").status_code == 404
    monkeypatch.setenv("PERCEPTOS_API_KEY", "k")
    assert cli.main(["serve"]) == 0
    keyed = TestClient(served[-1])
    assert keyed.get("/v1/usage").status_code == 401
    with pytest.raises(SystemExit) as info:
        cli.main(["--version"])
    assert info.value.code == 0
    with pytest.raises(SystemExit) as bad:
        cli.main(["detect"])  # missing image
    assert bad.value.code == 2
