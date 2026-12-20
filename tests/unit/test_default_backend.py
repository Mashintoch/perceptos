"""DefaultBackend: routing to default models, options, pose crops, moderation, depth encoding."""

from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import pytest
from PIL import Image as PILImage

from perceptos import models
from perceptos.backend.default_backend import DefaultBackend, check_options
from perceptos.backend.runners.simple import DepthAnythingRunner
from perceptos.foundation.errors import ModelDownloadError, ValidationError
from perceptos.foundation.schemas import (
    MEDIAPIPE_POSE_KEYPOINTS,
    BoundingBox,
    Confidence,
    Detection,
    Image,
    Keypoint,
    Task,
)
from tests.conftest import png_bytes


class FakeDetector:
    def __init__(self, boxes: list[tuple[float, float, float, float]] | None = None, fail: bool = False) -> None:
        self.boxes = boxes or []
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def is_loaded(self) -> bool:
        return True

    def unload(self) -> None:
        pass

    def detect(self, pil: Any, **opts: Any) -> list[Detection]:
        self.calls.append(opts)
        if self.fail:
            raise ModelDownloadError("rfdetr-nano not exported")
        return [
            Detection(label="person", confidence=Confidence(value=0.9),
                      box=BoundingBox(x_min=a, y_min=b, x_max=c, y_max=d))
            for a, b, c, d in self.boxes
        ]


class FakePose:
    def __init__(self) -> None:
        self.crops: list[tuple[tuple[int, int], tuple[float, float]]] = []

    def is_loaded(self) -> bool:
        return True

    def unload(self) -> None:
        pass

    def keypoints(self, pil: Any, *, offset: tuple[float, float] = (0.0, 0.0)) -> list[Keypoint]:
        self.crops.append((pil.size, offset))
        return [Keypoint(name=n, x=1.0 + offset[0], y=2.0 + offset[1], confidence=Confidence(value=0.8))
                for n in MEDIAPIPE_POSE_KEYPOINTS]


class FakeScores:
    def is_loaded(self) -> bool:
        return True

    def unload(self) -> None:
        pass

    def nsfw_score(self, pil: Any) -> float:
        return 0.9

    def moderation_scores(self, pil: Any) -> dict[str, float]:
        return {"violence": 0.1, "weapons": 0.7}

    def classify(self, pil: Any, *, top_k: int, labels: list[str] | None, mode: str = "softmax") -> list[tuple[str, float]]:
        self.mode = mode
        names = labels or ["dog", "cat", "car"]
        return [(n, 1.0 / len(names)) for n in names][:top_k]


def _image(w: int = 64, h: int = 48) -> Image:
    return Image.from_bytes(png_bytes(w, h))


def test_check_options_validates_types_ranges_and_aliases() -> None:
    assert check_options("detect", {"conf_threshold": 0.3, "classes": ["person"]}) == {"conf": 0.3, "classes": ["person"]}
    for bad in ({"conf": 2.0}, {"conf": True}, {"classes": [1]}, {"nope": 1}, {"max_det": 0}):
        with pytest.raises(ValidationError):
            check_options("detect", bad)
    assert check_options("classify", {"labels": ["a", "b"], "top_k": 2}) == {"labels": ["a", "b"], "top_k": 2}
    with pytest.raises(ValidationError):
        check_options("moderate", {"estimate_demographics": True})


def test_detect_routes_to_default_model_and_fills_envelope() -> None:
    backend = DefaultBackend(runners={"rfdetr-nano": FakeDetector([(1, 2, 10, 20)])})
    result = backend.infer(Task.DETECT, _image(), conf=0.4)
    data = result.to_dict()
    assert data["schema_version"] == "1" and data["task"] == "detect" and data["backend"] == "perceptos"
    assert data["model"] == {"id": "rfdetr-nano", "licence": "Apache-2.0", "class": "amber"}
    assert data["image"] == {"width": 64, "height": 48}
    assert data["detections"][0]["face_estimate"] is None


def test_model_option_must_serve_the_task() -> None:
    backend = DefaultBackend(runners={"rfdetr-nano": FakeDetector()})
    with pytest.raises(ValidationError, match="does not serve"):
        backend.infer(Task.DETECT, _image(), model="depth-anything-v2-small")


def test_pose_runs_detect_then_pose_on_each_person_crop() -> None:
    detector, pose = FakeDetector([(10, 5, 30, 45), (40, 0, 60, 40)]), FakePose()
    backend = DefaultBackend(runners={"rfdetr-nano": detector, "mediapipe-pose-full": pose})
    result = backend.infer(Task.POSE, _image(64, 48))
    assert detector.calls[0]["classes"] == ["person"]
    assert len(pose.crops) == 2 and len(result.poses) == 2  # type: ignore[attr-defined]
    (size0, off0), _ = pose.crops
    # Square crop of 1.25 x the longer side (40 px -> 50), centred, padded past the edges.
    assert off0 == (-5.0, 0.0) and size0 == (50, 50)
    first = result.poses[0]  # type: ignore[attr-defined]
    assert first.keypoints[0].x == pytest.approx(-4.0) and len(first.keypoints) == 33
    assert first.box.x_min == 10 and result.to_dict()["keypoint_schema"] == "mediapipe-33"


def test_pose_falls_back_to_the_tight_crop() -> None:
    class SquareBlind(FakePose):
        def keypoints(self, pil: Any, *, offset: tuple[float, float] = (0.0, 0.0)) -> Any:
            out = super().keypoints(pil, offset=offset)
            return None if pil.size[0] == pil.size[1] else out

    pose = SquareBlind()
    backend = DefaultBackend(runners={"rfdetr-nano": FakeDetector([(10, 5, 30, 45)]), "mediapipe-pose-full": pose})
    result = backend.infer(Task.POSE, _image(64, 48))
    assert [size for size, _ in pose.crops] == [(50, 50), (34 - 7, 48)]  # square, then box + 15%
    assert len(result.poses) == 1  # type: ignore[attr-defined]


def test_pose_falls_back_to_whole_image_without_a_detector() -> None:
    pose = FakePose()
    backend = DefaultBackend(runners={"rfdetr-nano": FakeDetector(fail=True), "mediapipe-pose-full": pose})
    result = backend.infer(Task.POSE, _image())
    assert pose.crops == [((64, 48), (0.0, 0.0))] and len(result.poses) == 1  # type: ignore[attr-defined]


def test_moderate_combines_marqo_and_siglip_categories() -> None:
    fake = FakeScores()
    backend = DefaultBackend(runners={"marqo-nsfw-384": fake, "siglip2-base-224": fake})
    data = backend.infer(Task.MODERATE, _image()).to_dict()
    assert [(x["category"], x["flagged"]) for x in data["labels"]] == [
        ("nsfw", True), ("violence", False), ("weapons", True)
    ]
    assert data["flagged"] is True


def test_classify_custom_labels() -> None:
    backend = DefaultBackend(runners={"siglip2-base-224": FakeScores()})
    data = backend.infer(Task.CLASSIFY, _image(), labels=["forklift", "pallet"], top_k=1).to_dict()
    assert [e["label"] for e in data["entries"]] == ["forklift"]


def test_depth_encoding_png16_png8_and_stats() -> None:
    depth = np.linspace(0.0, 10.0, 6 * 4, dtype=np.float32).reshape(4, 6)
    png16, _ = DepthAnythingRunner.encode(depth, "png16")
    assert png16 is not None and (png16.width, png16.height, png16.min, png16.max) == (6, 4, 0.0, 10.0)
    decoded = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(png16.data))))
    assert decoded.max() == 65535 and decoded.min() == 0
    png8, _ = DepthAnythingRunner.encode(depth, "png8")
    assert png8 is not None and np.asarray(PILImage.open(io.BytesIO(base64.b64decode(png8.data)))).max() == 255
    _, stats = DepthAnythingRunner.encode(depth, "stats")
    assert stats is not None and stats.mean == pytest.approx(5.0)
    with pytest.raises(ValidationError):
        DepthAnythingRunner.encode(depth, "jpeg")


def test_depth_size_for_keeps_aspect_and_multiple_of_14() -> None:
    assert DepthAnythingRunner._size_for(480, 640, 518) == (518, 686)  # pylint: disable=protected-access


def test_missing_default_export_downloads_from_the_public_bucket() -> None:
    backend = DefaultBackend()  # offline tests block downloads, so the attempt fails
    with pytest.raises(ModelDownloadError, match=r"perceptos-models\.mashintoch\.com/rfdetr-nano/"):
        backend.infer(Task.DETECT, _image())


def test_every_default_has_a_runner() -> None:
    assert set(models.DEFAULTS.values()) <= DefaultBackend.model_ids()


def _stub_siglip(sims: dict[str, float]) -> Any:
    """A real SiglipRunner whose embeddings are stubbed so text @ image == the given cosines."""
    from perceptos.backend.runners.siglip import SiglipRunner

    runner = SiglipRunner("siglip2-base-224")
    runner._loaded = True  # pylint: disable=protected-access
    image = np.zeros(len(sims) + 1, np.float32)
    image[0] = 1.0
    order = list(sims)

    def text_embeddings(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            label = next(k for k in order if k in t)
            vec = np.zeros(len(order) + 1, np.float32)
            vec[0] = sims[label]
            out.append(vec)
        return np.stack(out)

    runner.text_embeddings = text_embeddings  # type: ignore[method-assign]
    runner.image_embedding = lambda pil: image  # type: ignore[method-assign]
    return runner


def test_siglip_scores_are_softmax_by_default_and_native_sigmoid_on_request() -> None:
    from perceptos.backend.runners.siglip import LOGIT_BIAS, LOGIT_SCALE

    sims = {"street": 0.20, "forklift": 0.05, "cat": 0.01}
    runner = _stub_siglip(sims)
    default = dict(runner.classify(None, labels=list(sims), top_k=3))
    assert sum(default.values()) == pytest.approx(1.0)  # softmax: choose-one
    multi = dict(runner.classify(None, labels=list(sims), top_k=3, mode="sigmoid"))
    expected = 1 / (1 + np.exp(-(0.20 * LOGIT_SCALE + LOGIT_BIAS)))
    assert multi["street"] == pytest.approx(expected) and multi["street"] > 0.9
    # Independent per label: dropping the others does not change a label's probability.
    alone = dict(_stub_siglip({"street": 0.20}).classify(None, labels=["street"], top_k=1, mode="sigmoid"))
    assert alone["street"] == pytest.approx(multi["street"])
    choose_one = dict(runner.classify(None, labels=list(sims), top_k=3, mode="softmax"))
    assert sum(choose_one.values()) == pytest.approx(1.0)
    with pytest.raises(ValidationError, match="mode"):
        runner.classify(None, labels=["street"], mode="argmax")


def test_classify_mode_option_reaches_the_runner() -> None:
    fake = FakeScores()
    backend = DefaultBackend(runners={"siglip2-base-224": fake})
    data = backend.infer(Task.CLASSIFY, _image(), labels=["a"]).to_dict()
    assert fake.mode == "softmax" and data["mode"] == "softmax"
    data = backend.infer(Task.CLASSIFY, _image(), labels=["a"], mode="sigmoid").to_dict()
    assert fake.mode == "sigmoid" and data["mode"] == "sigmoid"


def test_rfdetr_selection_matches_rfdetr_postprocess() -> None:
    from perceptos.backend.runners.rfdetr import RFDetrRunner

    runner = RFDetrRunner("rfdetr-nano")
    runner._names = {1: "person", 3: "car"}  # pylint: disable=protected-access
    runner._num_select = 300  # pylint: disable=protected-access
    logit = lambda p: float(np.log(p / (1 - p)))
    logits = np.full((3, 4), -20.0, np.float32)
    logits[0, 1] = logit(0.9)   # query 0: person 0.9 ...
    logits[0, 3] = logit(0.7)   # ... and car 0.7 (rfdetr keeps both pairs)
    logits[1, 3] = logit(0.5)   # exactly at the threshold: dropped (score > conf)
    logits[2, 1] = logit(0.6)
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.4, 0.4]], np.float32)
    pil = PILImage.new("RGB", (100, 50))
    rows = runner._select(pil, boxes, logits, conf=0.5, iou=None, max_det=10, classes=None)  # pylint: disable=protected-access
    assert [(q, label, round(score, 3)) for q, label, score, _ in rows] == [
        (0, "person", 0.9), (0, "car", 0.7), (2, "person", 0.6)
    ]
    assert rows[0][3].tolist() == pytest.approx([40.0, 15.0, 60.0, 35.0])
    assert rows[2][3].tolist() == pytest.approx([70.0, 35.0, 100.0, 50.0])  # clamped to the image
    only_cars = runner._select(pil, boxes, logits, conf=0.5, iou=None, max_det=10, classes=["car"])  # pylint: disable=protected-access
    assert [r[1] for r in only_cars] == ["car"]


def test_marqo_preprocess_is_resize_short_side_then_centre_crop() -> None:
    from perceptos.backend.runners.simple import MarqoNsfwRunner

    runner = MarqoNsfwRunner("marqo-nsfw-384")
    runner._loaded = True  # pylint: disable=protected-access
    runner._size, runner._crop_pct = 384, 1.0  # pylint: disable=protected-access
    runner._mean = runner._std = np.full(3, 0.5, np.float32)  # pylint: disable=protected-access
    wide = PILImage.new("RGB", (800, 400), (255, 255, 255))
    for x in range(100):  # a black band at the far left is cropped away
        for y in range(400):
            wide.putpixel((x, y), (0, 0, 0))
    out = runner.preprocess(wide)
    assert out.shape == (1, 3, 384, 384) and out.min() == pytest.approx(1.0)


def test_pose_returns_every_person_with_pose_null_and_a_reason() -> None:
    class Picky(FakePose):
        """Finds a pose only in the left half of the image."""

        def keypoints(self, pil: Any, *, offset: tuple[float, float] = (0.0, 0.0)) -> Any:
            out = super().keypoints(pil, offset=offset)
            return out if offset[0] < 20 else None

    detector = FakeDetector([(10, 5, 30, 45), (40, 0, 60, 40), (62.0, 1.0, 63.0, 2.0)])
    backend = DefaultBackend(runners={"rfdetr-nano": detector, "mediapipe-pose-full": Picky()})
    data = backend.infer(Task.POSE, _image(64, 48)).to_dict()
    assert len(data["poses"]) == 3  # every detected person
    posed, missed, tiny = data["poses"]
    assert posed["pose"]["source"] == "square_crop" and posed["reason"] is None and len(posed["keypoints"]) == 33
    assert posed["pose"]["mean_confidence"] == pytest.approx(0.8)
    assert missed["pose"] is None and missed["keypoints"] == [] and missed["reason"] == "not_found"
    assert missed["box"] == {"x_min": 40.0, "y_min": 0.0, "x_max": 60.0, "y_max": 40.0}
    assert tiny["pose"] is None and tiny["reason"] == "too_small"
    from perceptos.foundation.schemas import POSE_REASONS

    assert set(POSE_REASONS) == {"not_found", "too_small"}


def test_fixed_label_cache_is_keyed_by_the_text_tower(tmp_path: Any) -> None:
    from perceptos.backend.runners.siglip import SiglipRunner

    def runner(text_key: str) -> Any:
        r = SiglipRunner("siglip2-base-224")
        r._loaded, r._fixed, r._cache_dir, r._text_key = True, None, tmp_path, text_key  # pylint: disable=protected-access
        r.text_embeddings = lambda texts: np.ones((len(texts), 4), np.float32)  # type: ignore[method-assign]
        return r

    runner("aaaa")._fixed_embeddings()  # pylint: disable=protected-access
    runner("bbbb")._fixed_embeddings()  # pylint: disable=protected-access
    assert len(list(tmp_path.glob("fixed-labels-*.npy"))) == 2  # a new text tower never reuses old embeddings


def test_siglip_text_tower_loads_only_for_custom_labels(tmp_path: Any) -> None:
    import hashlib
    import threading
    from collections import OrderedDict
    from types import SimpleNamespace

    from perceptos.backend.runners.labels import FIXED_LABELS, MODERATION_PROMPTS, PROMPT_TEMPLATE
    from perceptos.backend.runners.siglip import SiglipRunner

    r = SiglipRunner("siglip2-base-224")
    # pylint: disable=protected-access
    r._loaded, r._cache_dir, r._text_key = True, tmp_path, "k"
    r._fixed, r._moderation, r._sess_text = None, None, None
    r._text_cache, r._text_lock = OrderedDict(), threading.Lock()
    r._tokenizer = SimpleNamespace(encode_batch=lambda texts: [SimpleNamespace(ids=[1, 2]) for _ in texts])
    loads: list[str] = []

    def tower() -> Any:
        loads.append("text")
        raise AssertionError("text tower loaded")

    r._text_tower = tower  # type: ignore[method-assign]
    # The caches `perceptos models pull` writes (precompute).
    for kind, prompts in (("fixed-labels", [PROMPT_TEMPLATE.format(x) for x in FIXED_LABELS]),
                          ("moderation-prompts", [p for ps in MODERATION_PROMPTS.values() for p in ps])):
        key = hashlib.sha256("\n".join(["k", *prompts]).encode()).hexdigest()[:16]
        np.save(tmp_path / f"{kind}-{key}.npy", np.ones((len(prompts), 4), np.float32) / 2)
    img = np.ones(4, np.float32) / 2
    assert len(r.classify(None, image_emb=img)) == 5
    assert set(r.moderation_scores(None, image_emb=img)) == set(MODERATION_PROMPTS)
    assert loads == []  # default classify and moderate never load the text tower
    with pytest.raises(AssertionError, match="text tower loaded"):
        r.classify(None, labels=["a custom label"], image_emb=img)
    assert loads == ["text"]
