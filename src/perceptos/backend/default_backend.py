"""The default backend: every task on the default models (ONNX Runtime and MediaPipe).

=========  =====================================================  ======
Task       Default model                                          Class
=========  =====================================================  ======
detect     RF-DETR Nano (``rfdetr-nano``)                         amber
classify   SigLIP 2 base/16-224, fixed or custom labels           amber
ocr        PP-OCRv5 mobile via RapidOCR                           amber
face       BlazeFace full-range                                   green
moderate   Marqo NSFW-384 + SigLIP 2 categories                   amber
pose       MediaPipe Pose Full (33 keypoints), detect then crops  amber
segment    RF-DETR-Seg Nano                                       amber
depth      Depth Anything V2 Small                                amber
=========  =====================================================  ======

No torch. A request may name another registered model of the same task with
``model=<id>`` (for example ``rfdetr-small``); models from the labelled extras run
in their own backends.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from typing import Any, Literal, TypeVar, cast

from perceptos import models
from perceptos.backend.base import Backend
from perceptos.backend.runners.base import Runner, pil_size
from perceptos.backend.runners.rfdetr import RFDetrRunner, RFDetrSegRunner
from perceptos.backend.runners.siglip import SiglipRunner
from perceptos.backend.runners.simple import (
    BlazeFaceRunner,
    DepthAnythingRunner,
    MarqoNsfwRunner,
    MediaPipePoseRunner,
    PPOCRRunner,
)
from perceptos.foundation.config import load_moderation_config
from perceptos.foundation.errors import (
    BackendUnavailableError,
    ModelDownloadError,
    ValidationError,
)
from perceptos.foundation.imaging import load_rgb
from perceptos.foundation.schemas import (
    BoundingBox,
    ClassificationEntry,
    ClassificationResult,
    Confidence,
    DepthResult,
    DetectionResult,
    FaceResult,
    Image,
    ImageInfo,
    ModelInfo,
    ModerationLabel,
    ModerationResult,
    OcrResult,
    Pose,
    PoseInfo,
    PoseResult,
    Result,
    SegmentationResult,
    Task,
)

logger = logging.getLogger(__name__)

R = TypeVar("R", bound=Runner)

RUNNERS: dict[str, type[Runner]] = {
    "rfdetr-nano": RFDetrRunner,
    "rfdetr-small": RFDetrRunner,
    "rfdetr-seg-nano": RFDetrSegRunner,
    "siglip2-base-224": SiglipRunner,
    "ppocrv5-mobile": PPOCRRunner,
    "blazeface-full-range": BlazeFaceRunner,
    "marqo-nsfw-384": MarqoNsfwRunner,
    "mediapipe-pose-full": MediaPipePoseRunner,
    "depth-anything-v2-small": DepthAnythingRunner,
    "depth-anything-v2-base": DepthAnythingRunner,
}

#: Options each task accepts, with their types (anything else is a ValidationError).
_Num = (int, float)
TASK_OPTIONS: dict[str, dict[str, Any]] = {
    "detect": {"conf": _Num, "iou": _Num, "max_det": int, "classes": list},
    "classify": {"top_k": int, "labels": list, "mode": str},
    "ocr": {"min_confidence": _Num, "level": str},
    "face": {"conf": _Num, "landmarks": bool, "max_det": int},
    "moderate": {},
    "pose": {"conf": _Num, "max_det": int},
    "segment": {"conf": _Num, "iou": _Num, "max_det": int, "classes": list},
    "depth": {"output": str, "size": int},
}
_ALIASES = {"conf_threshold": "conf", "iou_threshold": "iou"}

POSE_CROP_MARGIN = 0.15
POSE_SQUARE_SCALE = 1.25


def check_options(task: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Validate `options` for `task` against `TASK_OPTIONS`; returns a normalised copy."""
    allowed = TASK_OPTIONS[task]
    out: dict[str, Any] = {}
    for key, value in options.items():
        key = _ALIASES.get(key, key)
        if key not in allowed:
            raise ValidationError(f"option {key!r} not allowed for {task!r}; allowed: {sorted(allowed)}")
        wants = allowed[key]
        if isinstance(value, bool) != (wants is bool) or not isinstance(value, wants):
            raise ValidationError(f"option {key!r} has the wrong type")
        if key in ("classes", "labels") and not all(isinstance(v, str) for v in value):
            raise ValidationError(f"option {key!r} must be a list of strings")
        if key in ("conf", "iou", "min_confidence") and not 0.0 <= float(value) <= 1.0:
            raise ValidationError(f"option {key!r} must be between 0 and 1")
        if key in ("max_det", "top_k") and value < 1:
            raise ValidationError(f"option {key!r} must be at least 1")
        out[key] = value
    return out


class DefaultBackend(Backend):
    """Runs the default (and alternative same-runtime) models for all eight tasks.

    Args:
        defaults: Task → model id overrides (default: `perceptos.models.DEFAULTS`).
        runners: Pre-built runners by model id (for tests).
        name: Registry name; ``"perceptos"``.
    """

    supported_tasks = frozenset(Task)

    def __init__(
        self,
        *,
        defaults: Mapping[str, str] | None = None,
        runners: Mapping[str, Runner] | None = None,
        name: str = "perceptos",
    ) -> None:
        self.name = name
        self._defaults = {**models.DEFAULTS, **(defaults or {})}
        self._runners: dict[str, Runner] = dict(runners or {})
        self._lock = threading.Lock()

    # --------------------------------------------------------------- models
    @staticmethod
    def model_ids() -> frozenset[str]:
        return frozenset(RUNNERS)

    def model_for(self, task: Task, model: str | None = None) -> str:
        return model or self._defaults[task.value]

    def runner(self, model_id: str) -> Runner:
        runner = self._runners.get(model_id)
        if runner is not None:
            return runner
        if model_id not in RUNNERS:
            spec = models.get_spec(model_id)
            raise BackendUnavailableError(
                f"model {model_id!r} does not run in the default backend"
                + (f"; install perceptos[{spec.extra}] and register its backend" if spec.extra else "")
            )
        with self._lock:
            runner = self._runners.get(model_id)
            if runner is None:
                runner = RUNNERS[model_id](model_id, auto_download=True)
                self._runners[model_id] = runner
        return runner

    def is_loaded(self) -> bool:
        return any(r.is_loaded() for r in self._runners.values())

    def unload(self) -> None:
        for runner in self._runners.values():
            runner.unload()

    def warm_up(self) -> None:
        for task in Task:
            model_id = self._defaults[task.value]
            for mid in (model_id, *models.COMPANIONS.get(model_id, ())):
                try:
                    self.runner(mid).load()
                except (BackendUnavailableError, ModelDownloadError) as exc:
                    logger.warning("warm-up: %s not loaded: %s", mid, exc.message)

    # ---------------------------------------------------------------- infer
    def infer(self, task: Task, image: Image, **options: Any) -> Result:
        if not self.supports(task):  # pragma: no cover - every task is supported
            raise BackendUnavailableError(f"{self.name} does not support {task.value!r}")
        model_id = self.model_for(task, options.pop("model", None))
        spec = models.get_spec(model_id)
        if not spec.serves(task.value):
            raise ValidationError(f"model {model_id!r} does not serve task {task.value!r}")
        opts = check_options(task.value, options)
        pil = load_rgb(image)
        start = time.perf_counter()
        result: Result = getattr(self, f"_{task.value}")(pil, model_id, **opts)
        width, height = pil_size(pil)
        return result.model_copy(
            update={
                "latency_ms": (time.perf_counter() - start) * 1000.0,
                "model": ModelInfo(id=spec.id, licence=spec.licence, licence_class=spec.licence_class.value),
                "image": ImageInfo(width=width, height=height),
            }
        )

    def _runner_as(self, model_id: str, kind: type[R]) -> R:
        """`runner(model_id)` typed as `kind` (tests inject duck-typed fakes)."""
        return cast(R, self.runner(model_id))

    def _detect(self, pil: Any, model_id: str, **opts: Any) -> DetectionResult:
        detections = self._runner_as(model_id, RFDetrRunner).detect(pil, **opts)
        return DetectionResult(backend=self.name, latency_ms=0.0, detections=detections)

    def _segment(self, pil: Any, model_id: str, **opts: Any) -> SegmentationResult:
        segments = self._runner_as(model_id, RFDetrSegRunner).segment(pil, **opts)
        return SegmentationResult(backend=self.name, latency_ms=0.0, segments=segments)

    def _classify(
        self, pil: Any, model_id: str, *, top_k: int = 5, labels: list[str] | None = None, mode: str = "softmax"
    ) -> ClassificationResult:
        ranked = self._runner_as(model_id, SiglipRunner).classify(pil, top_k=top_k, labels=labels, mode=mode)
        entries = [ClassificationEntry(label=label, confidence=Confidence(value=min(1.0, max(0.0, p)))) for label, p in ranked]
        return ClassificationResult(
            backend=self.name, latency_ms=0.0, entries=entries, mode=cast(Literal["softmax", "sigmoid"], mode)
        )

    def _ocr(self, pil: Any, model_id: str, **opts: Any) -> OcrResult:
        regions = self._runner_as(model_id, PPOCRRunner).read(pil, **opts)
        return OcrResult(backend=self.name, latency_ms=0.0, regions=regions)

    def _face(self, pil: Any, model_id: str, *, max_det: int | None = None, **opts: Any) -> FaceResult:
        faces = self._runner_as(model_id, BlazeFaceRunner).faces(pil, **opts)
        return FaceResult(backend=self.name, latency_ms=0.0, faces=faces[:max_det] if max_det else faces)

    def _moderate(self, pil: Any, model_id: str) -> ModerationResult:
        scores: dict[str, float] = {}
        siglip_id = "siglip2-base-224"
        if model_id == "marqo-nsfw-384":
            scores["nsfw"] = self._runner_as(model_id, MarqoNsfwRunner).nsfw_score(pil)
            siglip_id = models.COMPANIONS[model_id][0]
        elif model_id != siglip_id:
            raise ValidationError(f"model {model_id!r} cannot moderate")
        scores.update(self._runner_as(siglip_id, SiglipRunner).moderation_scores(pil))
        moderation = load_moderation_config()
        thresholds = moderation["thresholds"]
        labels = [
            ModerationLabel(
                category=category,
                confidence=Confidence(value=min(1.0, max(0.0, score))),
                flagged=score >= thresholds.get(category, 0.5),
            )
            for category, score in scores.items()
        ]
        return ModerationResult(
            backend=self.name, latency_ms=0.0, labels=labels, thresholds_calibrated=moderation["calibrated"]
        )

    def _pose(self, pil: Any, model_id: str, *, conf: float = 0.5, max_det: int = 10) -> PoseResult:
        """Detect people, then run the single-person pose model on each person's crop."""
        pose_runner = self._runner_as(model_id, MediaPipePoseRunner)
        width, height = pil_size(pil)
        people: list[tuple[BoundingBox, float]] = []
        try:
            detections = self._runner_as(self._defaults["detect"], RFDetrRunner).detect(
                pil, conf=conf, max_det=max_det, classes=["person"]
            )
            people = [(d.box, d.confidence.value) for d in detections]
        except (BackendUnavailableError, ModelDownloadError) as exc:
            logger.warning("pose: person detector unavailable (%s); using the whole image, one pose", exc.message)
        poses: list[Pose] = []
        if not people:
            keypoints = pose_runner.keypoints(pil)
            if keypoints:
                poses.append(_pose_from_keypoints(keypoints, None, width, height, "whole_image"))
        for box, score in people:
            keypoints, source, tried = None, "", False
            for source, (x0, y0, x1, y1) in zip(("square_crop", "tight_crop"), _pose_crops(box, width, height)):
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                tried = True
                crop = pil.crop((x0, y0, x1, y1))  # outside the image, PIL pads with black
                keypoints = pose_runner.keypoints(crop, offset=(float(x0), float(y0)))
                if keypoints:
                    break
            if keypoints:
                poses.append(_pose_from_keypoints(keypoints, (box, score), width, height, source))
            else:
                # Every detected person is returned; unposed ones say why.
                poses.append(
                    Pose(
                        label="person", confidence=Confidence(value=min(1.0, max(0.0, score))), box=box,
                        keypoints=[], pose=None, reason="not_found" if tried else "too_small",
                    )
                )
        return PoseResult(backend=self.name, latency_ms=0.0, poses=poses, keypoint_schema="mediapipe-33")

    def _depth(self, pil: Any, model_id: str, *, output: str = "png16", size: int = 518) -> DepthResult:
        runner = self._runner_as(model_id, DepthAnythingRunner)
        depth_map, stats = DepthAnythingRunner.encode(runner.predict(pil, size=size), output)
        return DepthResult(backend=self.name, latency_ms=0.0, depth=depth_map, stats=stats)


def _pose_crops(box: BoundingBox, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Crops to try for one person, best first.

    MediaPipe's pose detector works on square inputs and needs context around the body,
    so first a square of ``POSE_SQUARE_SCALE`` x the box's longer side, centred on the box
    (padded where it leaves the image); then the box plus ``POSE_CROP_MARGIN``, clipped to the
    image. On the bench photos this poses 17 of 21 detected people, against 15 with the
    tight crop alone.
    """
    cx, cy = (box.x_min + box.x_max) / 2, (box.y_min + box.y_max) / 2
    side = max(box.x_max - box.x_min, box.y_max - box.y_min) * POSE_SQUARE_SCALE
    square = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
    mx = (box.x_max - box.x_min) * POSE_CROP_MARGIN
    my = (box.y_max - box.y_min) * POSE_CROP_MARGIN
    tight = (
        max(0, int(box.x_min - mx)), max(0, int(box.y_min - my)),
        min(width, int(box.x_max + mx) + 1), min(height, int(box.y_max + my) + 1),
    )
    return [square, tight]


def _pose_from_keypoints(
    keypoints: list[Any], person: tuple[BoundingBox, float] | None, width: int, height: int, source: str
) -> Pose:
    if person is not None:
        box, score = person
    else:
        xs = [min(max(k.x, 0.0), float(width)) for k in keypoints]
        ys = [min(max(k.y, 0.0), float(height)) for k in keypoints]
        box = BoundingBox(x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys))
        score = sum(k.confidence.value for k in keypoints) / len(keypoints)
    mean = sum(k.confidence.value for k in keypoints) / len(keypoints)
    return Pose(
        label="person", confidence=Confidence(value=min(1.0, max(0.0, score))), box=box, keypoints=keypoints,
        pose=PoseInfo(mean_confidence=mean, source=source),  # type: ignore[arg-type]
    )
