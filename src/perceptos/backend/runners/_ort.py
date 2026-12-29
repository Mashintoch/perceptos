"""ONNX Runtime sessions and the array helpers the runners share."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from perceptos.foundation.env import getenv
from perceptos.foundation.errors import BackendUnavailableError

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF = (0.5, 0.5, 0.5)


def import_ort() -> Any:
    try:
        import onnxruntime
    except ImportError as exc:
        raise BackendUnavailableError(
            "onnxruntime is missing; it is part of the base install: pip install perceptos"
        ) from exc
    return onnxruntime


def session(path: Path, *, threads: int | None = None) -> Any:
    """Open an ONNX Runtime CPU session. ``run`` is thread-safe, so one per model per process.

    Threads: `threads`, else ``PERCEPTOS_ORT_THREADS``, else ONNX Runtime's default.
    """
    ort = import_ort()
    options = ort.SessionOptions()
    count = threads if threads is not None else int(getenv("ORT_THREADS", "0") or 0)
    if count > 0:
        options.intra_op_num_threads = count
        options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def metadata(sess: Any) -> dict[str, Any]:
    """Return the model's custom metadata, JSON-decoding values where possible."""
    raw = sess.get_modelmeta().custom_metadata_map or {}
    out: dict[str, Any] = {}
    for key, value in raw.items():
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def to_chw(
    pil: Any,
    size_wh: tuple[int, int],
    mean: tuple[float, ...] | list[float] | None = None,
    std: tuple[float, ...] | list[float] | None = None,
    resample: Any = None,
) -> np.ndarray:
    """Resize an RGB PIL image to `size_wh` and return a ``1x3xHxW`` float32 batch."""
    from PIL import Image as PILImage

    resized = pil.resize(size_wh, resample if resample is not None else PILImage.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
    if mean is not None and std is not None:
        x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def sigmoid(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1.0 / (1.0 + np.exp(-x))
    return out


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    out: np.ndarray = e / np.sum(e, axis=axis, keepdims=True)
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Greedy non-maximum suppression over ``xyxy`` boxes; returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
    return keep
