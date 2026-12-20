"""`Engine`: local inference with no API keys.

    >>> from perceptos import Engine
    >>> eng = Engine()                         # default models, loaded lazily
    >>> eng.detect("bus.jpg", conf=0.4)        # DetectionResult, the JSON the API returns
    >>> eng.depth("room.jpg", output="stats")

Every method returns a :class:`~perceptos.foundation.schemas.Result` whose
``to_dict()`` is the versioned response schema (``schema_version`` "1"): the
envelope (``task``, ``backend``, ``model``, ``latency_ms``, ``image``, ...) plus
the task's items. The HTTP server returns exactly this.

Inputs: a file path, bytes, a PIL image, a numpy array (RGB), a
``data:image/...;base64,`` string, `image_base64=...`, or an http(s) URL when the
engine was built with ``allow_urls=True`` (fetched with a timeout and size limit,
private and reserved IPs blocked). EXIF orientation is applied; HEIC is decoded
through pillow-heif.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any, TypeVar

from perceptos import models
from perceptos.backend.base import Backend
from perceptos.backend.default_backend import DefaultBackend
from perceptos.backend.registry import BackendRegistry
from perceptos.foundation.config import Config
from perceptos.foundation.errors import BackendUnavailableError, ValidationError
from perceptos.foundation.imaging import (
    ImageInput,
    decode_base64,
    decode_image,
    fetch_url,
    to_image,
)
from perceptos.foundation.schemas import (
    ClassificationResult,
    DepthResult,
    DetectionResult,
    FaceResult,
    Image,
    ImageInfo,
    ModelInfo,
    ModerationResult,
    OcrResult,
    PoseResult,
    Result,
    SegmentationResult,
    Task,
)
from perceptos.orchestration.hooks import Hooks
from perceptos.orchestration.pipeline import Pipeline

R = TypeVar("R", bound=Result)

#: Accepted task names, including the plural alias ``faces`` for ``face``.
TASK_ALIASES = {"faces": "face"}


def parse_task(task: str | Task) -> Task:
    if isinstance(task, Task):
        return task
    try:
        return Task(TASK_ALIASES.get(task, task))
    except ValueError:
        raise ValidationError(f"unknown task {task!r}; tasks: {', '.join(t.value for t in Task)}") from None


class Engine:
    """Runs the eight tasks locally on the default (or named) models. No keys, no quotas.

    Args:
        config: Engine configuration (input limits, URL policy, routing). Default:
            `Config.default()`.
        backends: Extra backends to register (e.g. the restricted extras'
            adapters). The default backend is always registered as ``perceptos``.
        allow_urls: Shortcut for ``config.inputs.allow_urls``.
        hooks: Pipeline hooks.
        default_backend: Replaces the default backend (tests inject fakes here).
        registry: Share an existing registry (the server does, for a `Client`).
    """

    def __init__(
        self,
        *,
        config: Config | None = None,
        backends: Sequence[Backend] = (),
        allow_urls: bool | None = None,
        hooks: Hooks | None = None,
        default_backend: Backend | None = None,
        registry: BackendRegistry | None = None,
    ) -> None:
        config = config or Config.default()
        if allow_urls is not None:
            config = config.model_copy(
                update={"inputs": config.inputs.model_copy(update={"allow_urls": allow_urls})}
            )
        self._config = config
        shared = registry is not None
        self._registry = registry if registry is not None else BackendRegistry()
        if not shared:
            self._registry.configure(
                device=config.device,
                max_loaded=config.max_loaded_models,
                auto_download_models=config.auto_download_models,
            )
        existing = self._registry.names()
        if default_backend is None and "perceptos" in existing:
            self._default = self._registry.get("perceptos")
        else:
            self._default = default_backend or DefaultBackend()
            self._registry.register(self._default)
        for backend in backends:
            self._registry.register(backend)
        self._pipeline = Pipeline(config=config, registry=self._registry, hooks=hooks)

    # ------------------------------------------------------------ plumbing
    @property
    def config(self) -> Config:
        return self._config

    @property
    def registry(self) -> BackendRegistry:
        return self._registry

    @property
    def hooks(self) -> Hooks:
        return self._pipeline.hooks

    def load_image(
        self,
        image: ImageInput | None = None,
        *,
        image_url: str | None = None,
        image_base64: str | None = None,
    ) -> Image:
        """Decode exactly one of `image`, `image_url` or `image_base64` under the input policy."""
        given = [x is not None for x in (image, image_url, image_base64)]
        if sum(given) != 1:
            raise ValidationError("pass exactly one of image, image_url or image_base64")
        policy = self._config.inputs
        if image_url is not None:
            if not policy.allow_urls:
                raise ValidationError("URL inputs are disabled on this engine (allow_urls=False)")
            data = fetch_url(image_url, timeout=policy.url_timeout_seconds, max_bytes=policy.max_bytes, policy=policy)
            pil = decode_image(data, policy)
            return Image(source=image_url, pixels=pil, width=pil.width, height=pil.height)
        if image_base64 is not None:
            pil = decode_image(decode_base64(image_base64, policy), policy)
            return Image(source="<base64>", pixels=pil, width=pil.width, height=pil.height)
        return to_image(image, policy)

    def backend_for(self, task: Task, model: str | None = None, backend: str | None = None) -> tuple[Backend, str | None]:
        """Return the backend that would serve the call and the registry id of the model it runs."""
        if model is not None:
            spec = models.get_spec(model)
            if not spec.serves(task.value):
                raise ValidationError(f"model {model!r} does not serve task {task.value!r}")
            if model in DefaultBackend.model_ids() and backend in (None, self._default.name):
                return self._default, model
            for name in self._registry.names():
                candidate = self._registry.get(name)
                if candidate.model_id == model and (backend is None or backend == name):
                    return candidate, model
            raise BackendUnavailableError(
                f"model {model!r} is not available here"
                + (f"; install perceptos[{spec.extra}] and register its backend" if spec.extra else "")
            )
        if backend is not None:
            chosen = self._registry.get(backend)
            if not chosen.supports(task):
                raise BackendUnavailableError(f"backend {backend!r} does not support {task.value!r}")
        else:
            chosen = self._registry.resolve(
                task,
                preferred=None,
                default=self._config.default_backend,
                order=self._config.backend_order.get(task.value, []),
                fallback=self._config.fallback_order,
            )
        return chosen, chosen.model_for(task)

    def model_spec(self, task: str | Task, model: str | None = None, backend: str | None = None) -> models.ModelSpec | None:
        """The registry entry of the model that would serve `task` (None for unregistered backends)."""
        _, model_id = self.backend_for(parse_task(task), model, backend)
        return models.REGISTRY.get(model_id) if model_id else None

    def run(
        self,
        task: str | Task,
        image: ImageInput | None = None,
        *,
        model: str | None = None,
        backend: str | None = None,
        image_url: str | None = None,
        image_base64: str | None = None,
        **options: Any,
    ) -> Result:
        """Run `task` on one image and return its result (the v1 response schema)."""
        parsed = parse_task(task)
        img = image if isinstance(image, Image) and image.pixels is not None else self.load_image(
            image, image_url=image_url, image_base64=image_base64
        )
        chosen, model_id = self.backend_for(parsed, model, backend)
        if chosen is self._default and model_id is not None:
            options["model"] = model_id
        result = self._pipeline.run(parsed, img, backend=chosen.name, **options)
        update: dict[str, Any] = {}
        if result.image is None and img.width and img.height:
            update["image"] = ImageInfo(width=img.width, height=img.height)
        if result.model is None and model_id in models.REGISTRY:
            spec = models.REGISTRY[model_id]
            update["model"] = ModelInfo(id=spec.id, licence=spec.licence, licence_class=spec.licence_class.value)
        return result.model_copy(update=update) if update else result

    def warm_up(self) -> None:
        """Load the default models now (missing or unexported ones are logged and skipped)."""
        self._default.warm_up()

    # -------------------------------------------------------------- tasks
    def detect(self, image: ImageInput | None = None, **kw: Any) -> DetectionResult:
        """Objects: options ``conf, iou, max_det, classes``."""
        return self._typed(Task.DETECT, DetectionResult, image, kw)

    def classify(self, image: ImageInput | None = None, **kw: Any) -> ClassificationResult:
        """Zero-shot labels: ``top_k``, and ``labels`` (custom, up to 100) or the fixed list."""
        return self._typed(Task.CLASSIFY, ClassificationResult, image, kw)

    def ocr(self, image: ImageInput | None = None, **kw: Any) -> OcrResult:
        """Text: ``min_confidence``, ``level`` ("line" or "word")."""
        return self._typed(Task.OCR, OcrResult, image, kw)

    def faces(self, image: ImageInput | None = None, **kw: Any) -> FaceResult:
        """Faces (detection only): ``conf, landmarks, max_det``."""
        return self._typed(Task.FACE, FaceResult, image, kw)

    face = faces

    def moderate(self, image: ImageInput | None = None, **kw: Any) -> ModerationResult:
        """Moderation labels with a top-level ``flagged``: ``thresholds {category: 0..1}``."""
        return self._typed(Task.MODERATE, ModerationResult, image, kw)

    def pose(self, image: ImageInput | None = None, **kw: Any) -> PoseResult:
        """Body keypoints (MediaPipe 33); people are detected first, then posed per crop."""
        return self._typed(Task.POSE, PoseResult, image, kw)

    def segment(self, image: ImageInput | None = None, **kw: Any) -> SegmentationResult:
        """Instance masks as polygons: ``conf, iou, max_det, classes``."""
        return self._typed(Task.SEGMENT, SegmentationResult, image, kw)

    def depth(self, image: ImageInput | None = None, **kw: Any) -> DepthResult:
        """Relative depth: ``output`` ("png16", "png8" or "stats"), ``size`` (364 or 518)."""
        return self._typed(Task.DEPTH, DepthResult, image, kw)

    def _typed(self, task: Task, kind: type[R], image: ImageInput | None, kw: dict[str, Any]) -> R:
        result = self.run(task, image, **kw)
        if not isinstance(result, kind):
            raise ValidationError(f"backend returned {type(result).__name__} for {task.value!r}")
        return result


_default_engine: Engine | None = None
_default_lock = threading.Lock()


def get_engine() -> Engine:
    """Return the process-wide default `Engine` used by the module-level functions."""
    global _default_engine
    if _default_engine is None:
        with _default_lock:
            if _default_engine is None:
                _default_engine = Engine()
    return _default_engine


def detect(image: ImageInput | None = None, **kw: Any) -> DetectionResult:
    return get_engine().detect(image, **kw)


def classify(image: ImageInput | None = None, **kw: Any) -> ClassificationResult:
    return get_engine().classify(image, **kw)


def ocr(image: ImageInput | None = None, **kw: Any) -> OcrResult:
    return get_engine().ocr(image, **kw)


def faces(image: ImageInput | None = None, **kw: Any) -> FaceResult:
    return get_engine().faces(image, **kw)


def moderate(image: ImageInput | None = None, **kw: Any) -> ModerationResult:
    return get_engine().moderate(image, **kw)


def pose(image: ImageInput | None = None, **kw: Any) -> PoseResult:
    return get_engine().pose(image, **kw)


def segment(image: ImageInput | None = None, **kw: Any) -> SegmentationResult:
    return get_engine().segment(image, **kw)


def depth(image: ImageInput | None = None, **kw: Any) -> DepthResult:
    return get_engine().depth(image, **kw)
