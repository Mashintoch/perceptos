"""Declarative pipelines: spec validation, crops and filters, conditions, transforms, limits."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image as PILImage

from perceptos.foundation.imaging import to_image
from perceptos.foundation.schemas import (
    BoundingBox,
    ClassificationEntry,
    ClassificationResult,
    Confidence,
    Detection,
    DetectionResult,
    Face,
    FaceResult,
    Image,
    ModerationLabel,
    ModerationResult,
    OcrResult,
    Result,
    TextRegion,
)
from perceptos.pipelines import (
    SCHEMA_PATH,
    Pipeline,
    PipelineLimits,
    PipelineStepError,
    PipelineValidationError,
    Region,
    find_named,
    load_spec,
    schema_text,
    select,
    validate_spec,
)
from perceptos.pipelines.spec import Filter, RegionSource

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "pipelines"
Box = tuple[float, float, float, float]


def _box(b: Box) -> BoundingBox:
    return BoundingBox(x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3])


class FakeEngine:
    """Records every call; answers by task. Boxes are in the pixels of the image it is given."""

    def __init__(
        self,
        detections: Callable[[tuple[int, int]], list[tuple[str, float, Box]]] | None = None,
        flagged: bool = False,
        fail: str | None = None,
    ) -> None:
        self.detections = detections or (lambda size: [
            ("car", 0.9, (10, 10, 50, 40)), ("person", 0.8, (60, 5, 90, 60)), ("car", 0.3, (0, 50, 8, 58)),
        ])
        self.flagged = flagged
        self.fail = fail
        self.calls: list[tuple[str, tuple[int, int], dict[str, Any]]] = []

    def load_image(self, image: Any = None, *, image_url: str | None = None, image_base64: str | None = None) -> Image:
        return to_image(image)

    def run(self, task: str, image: Image, *, model: str | None = None, **options: Any) -> Result:
        size = image.pixels.size
        self.calls.append((task, size, options))
        if task == self.fail:
            raise RuntimeError("model exploded")
        kw: dict[str, Any] = {"backend": "fake", "latency_ms": 1.0}
        if task == "detect":
            return DetectionResult(**kw, detections=[
                Detection(label=lab, confidence=Confidence(value=s), box=_box(b)) for lab, s, b in self.detections(size)
            ])
        if task == "ocr":  # one text line in the middle of whatever it is given
            w, h = size
            return OcrResult(**kw, regions=[TextRegion(text="AB12", confidence=Confidence(value=0.9),
                                                       box=_box((w / 4, h / 4, 3 * w / 4, 3 * h / 4)), level="line")])
        if task == "face":
            return FaceResult(**kw, faces=[Face(label="face", confidence=Confidence(value=0.95), box=_box((20, 20, 30, 30)))])
        if task == "moderate":
            return ModerationResult(**kw, labels=[
                ModerationLabel(category="nsfw", confidence=Confidence(value=0.9 if self.flagged else 0.1), flagged=self.flagged),
                ModerationLabel(category="violence", confidence=Confidence(value=0.1), flagged=False),
            ])
        if task == "classify":
            return ClassificationResult(**kw, entries=[ClassificationEntry(label=f"w{size[0]}", confidence=Confidence(value=0.7))])
        raise AssertionError(task)


def photo(w: int = 100, h: int = 80) -> PILImage.Image:
    img = PILImage.new("RGB", (w, h), (0, 0, 0))
    for x in range(w):  # a gradient, so blur and redact visibly change pixels
        for y in range(0, h, 2):
            img.putpixel((x, y), (255, 255, 255) if (x // 2) % 2 else (0, 0, 0))
    return img


def run(spec: dict[str, Any], engine: FakeEngine | None = None, **kw: Any) -> tuple[Any, FakeEngine]:
    engine = engine or FakeEngine()
    limits = kw.pop("limits", None)
    result = Pipeline(spec, engine=engine, limits=limits or PipelineLimits(), costs={"ocr": 2, "default": 1}).run(
        photo(), **kw
    )
    return result, engine


def errors_of(spec: dict[str, Any], limits: PipelineLimits | None = None) -> dict[str, str]:
    with pytest.raises(PipelineValidationError) as info:
        validate_spec(load_spec(spec), limits)
    return {e["path"]: e["message"] for e in info.value.errors}


# ------------------------------------------------------------------ schema
def test_published_schema_file_is_current() -> None:
    assert SCHEMA_PATH.read_text(encoding="utf-8") == schema_text(), "run: perceptos pipelines schema > " + str(SCHEMA_PATH)
    schema = json.loads(schema_text())
    assert schema["$id"].endswith("pipeline.v1.json")
    step = schema["$defs"]["Step"]["properties"]
    assert "detect" in step["task"]["anyOf"][0]["enum"] and "blur" in step["transform"]["anyOf"][0]["enum"]
    assert set(schema["$defs"]["InputSpec"]["properties"]["media"]["enum"]) == {"image", "video", "audio", "document", "text"}


def test_examples_match_the_json_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    import yaml

    for path in sorted(EXAMPLES.glob("*.yaml")):
        jsonschema.validate(yaml.safe_load(path.read_text(encoding="utf-8")), json.loads(schema_text()))


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.yaml")), ids=lambda p: p.stem)
def test_examples_are_valid(path: Path) -> None:
    pipeline = Pipeline.from_file(path, engine=FakeEngine())
    assert pipeline.name == path.stem and pipeline.plan().model_calls >= 2


def test_shape_errors_are_reported_with_paths() -> None:
    with pytest.raises(PipelineValidationError) as info:
        load_spec({"version": 1, "steps": [{"id": "Bad Id", "task": "detect", "colour": 1}], "extra": True})
    paths = {e["path"]: e["message"] for e in info.value.errors}
    assert paths["extra"] == "unknown field" and paths["steps[0].colour"] == "unknown field"
    assert "steps[0].id" in paths
    with pytest.raises(PipelineValidationError, match="steps"):
        load_spec({"version": 1, "steps": []})
    with pytest.raises(PipelineValidationError, match="version"):
        load_spec({"version": 2, "steps": [{"id": "a", "task": "detect"}]})
    with pytest.raises(PipelineValidationError, match="mapping"):
        load_spec("- just\n- a list\n")
    with pytest.raises(PipelineValidationError, match="not valid YAML"):
        load_spec("steps: [unclosed\n")


def test_semantic_errors_are_all_reported_at_once() -> None:
    errs = errors_of({
        "steps": [
            {"id": "a", "task": "detect", "transform": "blur"},
            {"id": "b", "task": "telepathy"},
            {"id": "c", "task": "ocr", "crops": {"from": "later"}},
            {"id": "d", "task": "classify"},
            {"id": "e", "task": "ocr", "crops": {"from": "d"}},
            {"id": "d", "task": "classify", "options": {"top_k": 0}},
            {"id": "f", "transform": "blur"},
            {"id": "g", "transform": "resize", "options": {"max_side": 5}},
            {"id": "h", "task": "detect", "image": "d"},
            {"id": "i", "task": "faces", "when": {"flagged": {"step": "d"}}},
            {"id": "j", "task": "faces", "when": {"present": {"step": "a"}, "not": {"present": {"step": "e"}}}},
            {"id": "input", "transform": "crop", "options": {"box": [5, 5, 1, 1]}},
        ],
        "output": {"steps": ["nope"], "annotated": {"image": "d", "draw": ["d"]}},
    })
    assert errs["steps[0]"] == "give exactly one of `task` or `transform`"
    assert "unknown task 'telepathy'" in errs["steps[1].task"]
    assert errs["steps[2].crops.from"] == "'later' is not an earlier step"
    assert errs["steps[4].crops.from"] == "step 'd' (classify) produces no regions"
    assert errs["steps[5].id"] == "duplicate id 'd'"
    assert "at least 1" in errs["steps[5].options"]
    assert errs["steps[6].targets"] == "blur needs `targets`"
    assert "16-8192" in errs["steps[7].options.max_side"]
    assert "earlier transform" in errs["steps[8].image"]
    assert "no moderation flags" in errs["steps[9].when.flagged.step"]
    assert "exactly one of flagged" in errs["steps[10].when"]
    assert errs["steps[11].id"] == "'input' is reserved"
    assert "must be [x_min" in errs["steps[11].options.box"]
    assert errs["output.steps[0]"] == "'nope' is not a step"
    assert "transform step" in errs["output.annotated.image"]
    assert "no regions to draw" in errs["output.annotated.draw[0]"]


def test_media_types_are_checked_per_step() -> None:
    errs = errors_of({"input": {"media": "video"}, "steps": [{"id": "a", "task": "detect"}]})
    assert errs["steps[0]"] == "detect accepts image, not video"
    errs = errors_of({"input": {"media": "audio"}, "steps": [{"id": "a", "transform": "resize", "options": {"width": 64}}]})
    assert errs["steps[0]"] == "resize accepts image, not audio"


def test_a_new_step_type_plugs_in_without_changing_the_format() -> None:
    from perceptos.pipelines import STEP_TYPES, StepType, register_step_type

    register_step_type(StepType("transcribe", "task", frozenset({"audio"}), engine_task="detect"))
    try:
        spec = load_spec({"input": {"media": "audio"}, "steps": [{"id": "words", "task": "transcribe"}]})
        validate_spec(spec)  # accepted: the step type declares audio
        with pytest.raises(Exception, match="audio input is not supported yet"):
            Pipeline(spec, engine=FakeEngine()).run(photo())
    finally:
        STEP_TYPES.pop("transcribe")


def test_named_pipelines_cannot_leave_their_folder(tmp_path: Path) -> None:
    (tmp_path / "ok.yaml").write_text("steps: [{id: a, task: detect}]\n", encoding="utf-8")
    assert find_named("ok", tmp_path) == tmp_path / "ok.yaml"
    for bad in ("../ok", "a/b", "OK", "", "x" * 80):
        with pytest.raises(PipelineValidationError):
            find_named(bad, tmp_path)
    with pytest.raises(PipelineValidationError, match="no pipeline named"):
        find_named("missing", tmp_path)


def test_a_string_spec_is_text_never_a_path(tmp_path: Path) -> None:
    secret = tmp_path / "spec.yaml"
    secret.write_text("steps: [{id: a, task: detect}]\n", encoding="utf-8")
    with pytest.raises(PipelineValidationError):
        load_spec(str(secret))  # parsed as YAML text (a plain string), not opened
    assert load_spec(secret).steps[0].id == "a"


# ----------------------------------------------------------- crops, filters
def test_filter_classes_score_area_top_k_and_padding() -> None:
    regions = [
        Region("car", 0.9, (0, 0, 10, 10)), Region("Car", 0.5, (0, 0, 40, 40)),
        Region("person", 0.95, (0, 0, 100, 100)), Region("car", 0.7, (0, 0, 2, 2)),
    ]
    assert [r.score for r in select(regions, Filter(classes=["car"]))] == [0.9, 0.7, 0.5]
    assert [r.score for r in select(regions, Filter(min_score=0.8))] == [0.95, 0.9]
    assert [r.score for r in select(regions, Filter(min_area=50))] == [0.95, 0.9, 0.5]
    assert [r.score for r in select(regions, Filter(classes=["car"], top_k=2))] == [0.9, 0.7]
    padded = select(regions[:1], RegionSource.model_validate({"from": "x", "padding": 0.5}))
    assert padded[0].box == (-5, -5, 15, 15)


def test_crop_steps_run_per_region_and_map_results_back_to_input_pixels() -> None:
    result, engine = run({
        "steps": [
            {"id": "vehicles", "task": "detect"},
            {"id": "text", "task": "ocr", "crops": {"from": "vehicles", "filter": {"classes": ["car"], "min_score": 0.5}}},
        ],
    })
    # detect on the whole image, then ocr on the one car crop (40x30 at 10,10)
    assert [(t, s) for t, s, _ in engine.calls] == [("detect", (100, 80)), ("ocr", (40, 30))]
    text = result.to_dict()["steps"]["text"]
    assert text["crops_found"] == 1 and text["truncated"] is False and text["model_calls"] == 1
    crop = text["crops"][0]
    assert crop["source"]["label"] == "car"
    # OCR box was (10, 7.5, 30, 22.5) in the crop; in input pixels it is offset by (10, 10)
    assert crop["result"]["regions"][0]["box"] == {"x_min": 20.0, "y_min": 17.5, "x_max": 40.0, "y_max": 32.5}
    assert result.steps["text"].regions[0].box == (20.0, 17.5, 40.0, 32.5)
    assert result.steps["text"].regions[0].text == "AB12"
    assert result.credits == 1 + 2 and result.model_calls == 2


def test_classify_crops_become_labelled_regions() -> None:
    result, _ = run({
        "steps": [
            {"id": "objects", "task": "detect"},
            {"id": "kinds", "task": "classify", "crops": {"from": "objects", "filter": {"top_k": 2}}},
        ],
        "output": {"annotated": True},
    })
    labels = [(r.label, r.box) for r in result.steps["kinds"].regions]
    assert labels == [("w40", (10, 10, 50, 40)), ("w30", (60, 5, 90, 60))]
    assert result.annotated is not None and result.annotated.size == (100, 80)


def test_resize_then_detect_reports_boxes_in_input_pixels() -> None:
    result, engine = run({
        "steps": [
            {"id": "small", "transform": "resize", "options": {"max_side": 50}},
            {"id": "found", "task": "detect", "image": "small"},
        ],
    })
    assert engine.calls[0][1] == (50, 40)
    # the fake returns (10, 10, 50, 40) in the 50x40 image: x2 in the 100x80 input
    first = result.to_dict()["steps"]["found"]["result"]["detections"][0]["box"]
    assert first == {"x_min": 20.0, "y_min": 20.0, "x_max": 100.0, "y_max": 80.0}


def test_crop_transform_then_crop_step_compose_offsets() -> None:
    result, engine = run({
        "steps": [
            {"id": "right", "transform": "crop", "options": {"box": [50, 0, 100, 80]}},
            {"id": "found", "task": "detect", "image": "right",
             "options": {"classes": ["car"]}},
            {"id": "text", "task": "ocr", "image": "right", "crops": {"from": "found", "filter": {"top_k": 1}}},
        ],
    }, FakeEngine(detections=lambda size: [("car", 0.9, (10, 10, 30, 30))]))
    assert result.steps["found"].regions[0].box == (60, 10, 80, 30)
    assert engine.calls[1][1] == (20, 20)  # the crop of the crop
    assert result.steps["text"].regions[0].box == (65, 15, 75, 25)
    assert result.to_dict()["steps"]["found"]["result"]["detections"][0]["box"]["x_min"] == 60


# --------------------------------------------------------------- conditions
SAFE_UPLOAD = {
    "steps": [
        {"id": "safety", "task": "moderate"},
        {"id": "faces", "task": "faces", "when": {"not": {"flagged": {"step": "safety"}}}},
        {"id": "blurred", "transform": "blur", "targets": [{"from": "faces"}],
         "when": {"not": {"flagged": {"step": "safety"}}}},
    ],
    "output": {"steps": ["safety", "faces", "blurred"], "annotated": {"image": "blurred", "draw": []}},
}


def test_condition_runs_steps_only_when_allowed() -> None:
    allowed, engine = run(SAFE_UPLOAD)
    assert [t for t, _, _ in engine.calls] == ["moderate", "face"]
    out = allowed.to_dict()["steps"]
    assert out["faces"]["status"] == "ok" and out["blurred"]["regions"] == 1
    assert allowed.annotated is not None

    flagged, engine = run(SAFE_UPLOAD, FakeEngine(flagged=True))
    assert [t for t, _, _ in engine.calls] == ["moderate"]
    out = flagged.to_dict()["steps"]
    assert out["faces"] == {"task": "faces", "status": "skipped", "reason": "condition_false",
                            "model_calls": 0, "credits": 0, "latency_ms": out["faces"]["latency_ms"]}
    assert out["blurred"]["status"] == "skipped"
    # the annotated image is never the unblurred input
    assert flagged.annotated is None and "annotated_image" not in flagged.to_dict(annotated=True)


@pytest.mark.parametrize(
    ("when", "runs"),
    [
        ({"present": {"step": "d", "classes": ["car"]}}, True),
        ({"present": {"step": "d", "classes": ["car"], "min_count": 3}}, False),
        ({"present": {"step": "d", "classes": ["car"], "min_score": 0.5, "min_count": 2}}, False),
        ({"present": {"step": "d", "classes": ["truck"]}}, False),
        ({"flagged": {"step": "m"}}, False),
        ({"flagged": {"step": "m", "categories": ["violence"]}}, False),
        ({"all": [{"present": {"step": "d"}}, {"not": {"flagged": {"step": "m"}}}]}, True),
        ({"any": [{"flagged": {"step": "m"}}, {"present": {"step": "d", "classes": ["person"]}}]}, True),
    ],
)
def test_conditions(when: dict[str, Any], runs: bool) -> None:
    result, _ = run({"steps": [
        {"id": "d", "task": "detect"}, {"id": "m", "task": "moderate"},
        {"id": "x", "task": "classify", "when": when},
    ]})
    assert (result.steps["x"].status == "ok") is runs


def test_skipped_sources_skip_their_dependents() -> None:
    result, engine = run({"steps": [
        {"id": "m", "task": "moderate"},
        {"id": "d", "task": "detect", "when": {"flagged": {"step": "m"}}},
        {"id": "o", "task": "ocr", "crops": {"from": "d"}},
        {"id": "b", "transform": "redact", "targets": [{"from": "d"}]},
    ]})
    assert result.steps["o"].reason == "source_skipped:d" and not engine.calls[1:]
    assert result.steps["b"].status == "ok" and result.steps["b"].output["regions"] == 0


# --------------------------------------------------------------- transforms
def test_blur_and_redact_change_only_the_target_regions() -> None:
    base = photo()
    for transform, opts in (("blur", {"radius": 4}), ("redact", {"color": "#ff0000"})):
        result, _ = run({
            "steps": [{"id": "d", "task": "detect", "options": {"classes": ["person"]}},
                      {"id": "t", "transform": transform, "targets": [{"from": "d", "filter": {"classes": ["person"]}}],
                       "options": opts}],
            "output": {"annotated": {"image": "t", "draw": []}},
        })
        out = result.annotated
        assert out.getpixel((5, 5)) == base.getpixel((5, 5))  # outside the person box
        inside = [out.getpixel((x, 30)) for x in range(62, 88)]
        assert inside != [base.getpixel((x, 30)) for x in range(62, 88)]
        if transform == "redact":
            assert set(inside) == {(255, 0, 0)}


# ------------------------------------------------------------------- limits
def test_step_limit_and_spec_limits_only_lower() -> None:
    steps = [{"id": f"s{i}", "task": "detect"} for i in range(5)]
    errs = errors_of({"steps": steps}, PipelineLimits(max_steps=4))
    assert errs["steps"] == "5 steps; the limit is 4"
    spec = load_spec({"steps": steps, "limits": {"max_steps": 100, "max_model_calls": 3}})
    assert validate_spec(spec, PipelineLimits(max_steps=10, max_model_calls=64)) == PipelineLimits(
        max_steps=10, max_crops_per_step=32, max_model_calls=3)


def test_crops_per_step_are_capped_and_marked_truncated() -> None:
    many = FakeEngine(detections=lambda size: [("car", 0.9, (i * 10, 0, i * 10 + 9, 9)) for i in range(10)])
    result, engine = run(
        {"steps": [{"id": "d", "task": "detect"}, {"id": "o", "task": "ocr", "crops": {"from": "d"}}]},
        many, limits=PipelineLimits(max_crops_per_step=4),
    )
    out = result.to_dict()["steps"]["o"]
    assert out["truncated"] is True and out["crops_found"] == 10 and len(out["crops"]) == 4
    assert len(engine.calls) == 5


def test_model_call_budget_truncates_then_skips_in_step_order() -> None:
    many = FakeEngine(detections=lambda size: [("car", 0.9, (i * 10, 0, i * 10 + 9, 9)) for i in range(10)])
    spec = {"steps": [
        {"id": "d", "task": "detect"},
        {"id": "o", "task": "ocr", "crops": {"from": "d"}},
        {"id": "c", "task": "classify"},
    ]}
    limits = PipelineLimits(max_model_calls=4)
    pipeline = Pipeline(spec, engine=many, limits=limits, costs={"ocr": 2, "default": 1})
    plan = pipeline.plan()
    assert [(s.id, s.max_calls) for s in plan.steps] == [("d", 1), ("o", 3), ("c", 0)]
    assert plan.model_calls == 4 and plan.credits == 1 + 3 * 2
    result = pipeline.run(photo())
    assert len(many.calls) == 4 and result.steps["o"].output["truncated"] is True
    assert result.steps["c"].reason == "max_model_calls"
    assert result.credits == plan.credits


def test_actual_cost_never_exceeds_the_plan() -> None:
    for path in sorted(EXAMPLES.glob("*.yaml")):
        pipeline = Pipeline.from_file(path, engine=FakeEngine(), costs={"ocr": 2, "moderate": 2, "default": 1})
        result = pipeline.run(photo())
        assert result.credits <= pipeline.plan().credits, path.name
        assert result.model_calls <= pipeline.plan().model_calls


# ------------------------------------------------------------------ failure
def test_a_failing_step_names_itself() -> None:
    with pytest.raises(PipelineStepError) as info:
        run({"steps": [{"id": "d", "task": "detect"}, {"id": "words", "task": "ocr", "crops": {"from": "d"}}]},
            FakeEngine(fail="ocr"))
    assert info.value.step == "words" and "model exploded" in info.value.message


def test_steps_share_one_engine() -> None:
    engine = FakeEngine()
    pipeline = Pipeline({"steps": [{"id": "a", "task": "detect"}, {"id": "b", "task": "detect"}]}, engine=engine)
    pipeline.run(photo())
    pipeline.run(photo())
    assert len(engine.calls) == 4
