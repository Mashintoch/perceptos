"""InsightFace SCRFD face detection (extra: ``perceptos[insightface]``).

Restricted: InsightFace's pretrained packs are "available for non-commercial research
purposes only". Detection only; the recognition modules are never loaded.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from perceptos import models
from perceptos.backend._common import to_confidence
from perceptos.backend.base import Backend
from perceptos.foundation.errors import AdapterError, BackendUnavailableError
from perceptos.foundation.imaging import load_rgb
from perceptos.foundation.schemas import BoundingBox, Face, FaceResult, Image, Result, Task

MODEL_ID = "insightface-scrfd"
LANDMARKS = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")


class InsightFaceAdapter(Backend):
    supported_tasks = frozenset({Task.FACE})
    model_id = MODEL_ID

    def __init__(self, *, pack: str = "buffalo_l", det_size: int = 640, name: str = "insightface") -> None:
        self.name = name
        self._pack = pack
        self._det_size = det_size
        self._app: Any = None

    def _load(self) -> Any:
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise BackendUnavailableError(
                "InsightFaceAdapter needs insightface: pip install 'perceptos[insightface]'"
            ) from exc
        models.warn_if_restricted(MODEL_ID)
        app = FaceAnalysis(name=self._pack, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(self._det_size, self._det_size))
        self._app = app
        return app

    def is_loaded(self) -> bool:
        return self._app is not None

    def unload(self) -> None:
        self._app = None

    def warm_up(self) -> None:
        self._load()

    def infer(self, task: Task, image: Image, **options: Any) -> Result:
        if not self.supports(task):
            raise BackendUnavailableError(f"{self.name} does not support {task.value!r}")
        app = self._load()
        conf = float(options.get("conf", 0.5))
        start = time.perf_counter()
        bgr = np.ascontiguousarray(np.asarray(load_rgb(image))[:, :, ::-1])
        try:
            found = app.get(bgr)
        except Exception as exc:  # third-party code: wrap anything
            raise AdapterError(f"insightface failed: {exc}") from exc
        faces = []
        for f in found:
            score = float(f.det_score)
            if score < conf:
                continue
            x0, y0, x1, y1 = (float(v) for v in f.bbox)
            points = None
            if options.get("landmarks", True) and getattr(f, "kps", None) is not None:
                points = {LANDMARKS[i]: (float(x), float(y)) for i, (x, y) in enumerate(f.kps[:5])}
            faces.append(
                Face(label="face", confidence=to_confidence(score),
                     box=BoundingBox(x_min=x0, y_min=y0, x_max=max(x0, x1), y_max=max(y0, y1)), landmarks=points)
            )
        return FaceResult(backend=self.name, latency_ms=(time.perf_counter() - start) * 1000.0, faces=faces)
