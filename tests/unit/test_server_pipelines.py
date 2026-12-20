"""POST /v1/pipelines/run: inline and named specs, metering, failures and limits."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from tests.conftest import png_bytes
from tests.unit.test_default_backend import FakeDetector
from tests.unit.test_server_v1 import Boom, fake_runners, make_app

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "pipelines"

DETECT_THEN_CLASSIFY = {
    "name": "objects",
    "steps": [
        {"id": "objects", "task": "detect"},
        {"id": "kinds", "task": "classify", "crops": {"from": "objects", "filter": {"top_k": 3}}},
    ],
}


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def post(http: Any, body: dict[str, Any]) -> Any:
    return http.post("/v1/pipelines/run", json={"image_base64": b64(png_bytes(32, 24)), **body})


def test_inline_pipeline_reserves_the_worst_case_and_commits_what_it_used() -> None:
    http, meter = make_app()
    res = post(http, {"pipeline": DETECT_THEN_CLASSIFY})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["kind"] == "pipeline" and body["pipeline"] == "objects" and body["schema_version"] == "1"
    assert body["request_id"].startswith("req_")
    kinds = body["steps"]["kinds"]
    # The fake detector finds one box, so one crop: 1 detect + 1 classify.
    assert kinds["crops_found"] == 1 and kinds["crops"][0]["result"]["task"] == "classify"
    assert body["model_calls"] == 2 and body["credits"] == 2 and body["credits_reserved"] == 4
    # Metering: one reservation of the worst case (1 + 3 crops), one commit of the actual cost.
    (reservation,) = meter.reserved
    assert reservation.request.task == "pipeline" and reservation.request.cost == 4
    assert reservation.request.tasks == ("detect", "classify")
    assert meter.committed == [(reservation, 2)] and meter.released == []


def test_spec_as_yaml_text_and_multipart_upload_with_annotated_image() -> None:
    http, _ = make_app()
    yaml_text = "steps:\n  - {id: people, task: detect}\noutput: {annotated: true}\n"
    res = http.post("/v1/pipelines/run", files={"image": ("i.png", png_bytes(32, 24), "image/png")},
                    data={"pipeline": yaml_text})
    assert res.status_code == 200, res.text
    image = res.json()["annotated_image"]
    assert image["format"] == "png"
    assert PILImage.open(io.BytesIO(base64.b64decode(image["data"]))).size == (32, 24)
    # annotated: false in the request overrides the spec
    res = post(http, {"pipeline": yaml_text, "annotated": False})
    assert "annotated_image" not in res.json()


def test_named_pipelines_come_from_the_pipelines_folder(tmp_path: Path) -> None:
    (tmp_path / "objects.yaml").write_text(json.dumps(DETECT_THEN_CLASSIFY), encoding="utf-8")
    http, _ = make_app(pipelines_dir=tmp_path)
    assert post(http, {"name": "objects"}).json()["model_calls"] == 2
    res = post(http, {"name": "../objects"})
    assert res.status_code == 422 and res.json()["error"]["type"] == "invalid_pipeline"
    assert post(http, {"name": "missing"}).status_code == 422
    assert post(http, {"name": "objects", "pipeline": DETECT_THEN_CLASSIFY}).status_code == 422
    assert post(http, {}).status_code == 422


def test_every_example_runs_through_the_server() -> None:
    http, meter = make_app(pipelines_dir=EXAMPLES)
    for path in sorted(EXAMPLES.glob("*.yaml")):
        res = post(http, {"name": path.stem})
        assert res.status_code == 200, (path.name, res.text)
        assert res.json()["credits"] <= res.json()["credits_reserved"]
    assert len(meter.committed) == 4 and meter.released == []


def test_invalid_pipeline_is_422_with_every_error_and_costs_nothing() -> None:
    http, meter = make_app()
    res = post(http, {"pipeline": {"steps": [{"id": "a", "task": "telepathy"}, {"id": "b", "task": "ocr",
                                                                                "crops": {"from": "zzz"}}]}})
    assert res.status_code == 422
    error = res.json()["error"]
    assert error["type"] == "invalid_pipeline"
    assert {e["path"] for e in error["errors"]} == {"steps[0].task", "steps[1].crops.from"}
    assert meter.reserved == []


def test_a_failing_step_releases_everything_and_names_the_step() -> None:
    http, meter = make_app(runners=fake_runners(**{"siglip2-base-224": Boom()}))
    res = post(http, {"pipeline": DETECT_THEN_CLASSIFY})
    assert res.status_code == 500
    error = res.json()["error"]
    assert error["step"] == "kinds" and "/srv/secret" not in res.text
    assert error["message"] == "pipeline step 'kinds' failed: internal error"
    (reservation,) = meter.reserved
    assert meter.committed == [] and meter.released == [(reservation, "step_failed:kinds")]


def test_a_failing_first_step_keeps_its_error_type() -> None:
    http, meter = make_app(runners=fake_runners(**{"rfdetr-nano": FakeDetector(fail=True)}))
    res = post(http, {"pipeline": DETECT_THEN_CLASSIFY})
    assert res.status_code == 503 and res.json()["error"]["type"] == "model_unavailable"
    assert res.json()["error"]["step"] == "objects"
    assert len(meter.released) == 1


def test_limits_from_the_environment_cap_the_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PERCEPTOS_PIPELINE_MAX_MODEL_CALLS", "2")
    http, meter = make_app()
    res = post(http, {"pipeline": DETECT_THEN_CLASSIFY})
    assert res.status_code == 200 and res.json()["credits_reserved"] == 2
    assert meter.reserved[0].request.cost == 2
    monkeypatch.setenv("PERCEPTOS_PIPELINE_MAX_STEPS", "1")
    res = post(http, {"pipeline": DETECT_THEN_CLASSIFY})
    assert res.status_code == 422 and "limit is 1" in res.text


def test_noncommercial_models_in_steps_are_refused() -> None:
    http, meter = make_app()
    spec = {"steps": [{"id": "d", "task": "depth", "model": "depth-anything-v2-base"}]}
    res = post(http, {"pipeline": spec})
    assert res.status_code == 403 and res.json()["error"]["type"] == "forbidden"
    assert "commercial" in res.text and meter.reserved == []
