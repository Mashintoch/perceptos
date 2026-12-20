"""RF-DETR (detect) and RF-DETR-Seg (segment) on ONNX Runtime.

Runs our own exports (``scripts/export/export_rfdetr.py``). Pre- and post-processing
follow the ``rfdetr_inference`` metadata that rfdetr writes into the file, so results
match ``rfdetr``'s own ``predict()``:

* RGB scaled to [0, 1], bilinear resize to the input size **without** antialiasing,
  ImageNet mean/std;
* outputs (found by shape): boxes ``[1, Q, 4]`` (normalised cx, cy, w, h), logits
  ``[1, Q, C]`` and, for Seg, mask logits ``[1, Q, h, w]``;
* sigmoid over every query x class pair, the top ``num_select`` (300) pairs, kept when
  ``score > conf``; boxes scaled to the image and clamped; masks upsampled bilinearly to
  the image size and thresholded at 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from perceptos.backend._common import to_confidence
from perceptos.backend.runners import _ort
from perceptos.backend.runners.base import Runner, pil_size
from perceptos.foundation.errors import AdapterError
from perceptos.foundation.schemas import BoundingBox, Detection, Segment

#: COCO category ids as used by RF-DETR's 91-way head (index = category id).
COCO_CLASSES: dict[int, str] = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train",
    8: "truck", 9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign",
    14: "parking meter", 15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe", 27: "backpack",
    28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
    36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass",
    47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza",
    60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote",
    76: "keyboard", 77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}

DEFAULT_CONF = 0.5
DEFAULT_MAX_DET = 100


def resize_bilinear(pil: Any, size_wh: tuple[int, int]) -> np.ndarray:
    """RGB in [0, 1], resized bilinearly without antialiasing (as torch ``antialias=False``)."""
    import cv2

    rgb = np.asarray(pil.convert("RGB"), dtype=np.float32) * (1.0 / 255.0)
    return np.asarray(cv2.resize(rgb, size_wh, interpolation=cv2.INTER_LINEAR), np.float32)


class RFDetrRunner(Runner):
    """RF-DETR detector."""

    def _load(self, paths: dict[str, Path]) -> None:
        self._sess = _ort.session(paths["model.onnx"])
        meta = _ort.metadata(self._sess)
        raw_info = meta.get("rfdetr_inference")
        info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}
        inputs = self._sess.get_inputs()
        self._input = inputs[0].name
        shape = info.get("input_shape") or inputs[0].shape
        self._size = (int(shape[-1]), int(shape[-2]))  # (width, height)
        self._mean = np.asarray(info.get("means", _ort.IMAGENET_MEAN), np.float32)
        self._std = np.asarray(info.get("stds", _ort.IMAGENET_STD), np.float32)
        self._num_select = int(info.get("num_select", 300))
        names = info.get("class_id_to_name") or meta.get("class_names")
        self._names: dict[int, str] = (
            {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else COCO_CLASSES
        )

    def preprocess(self, pil: Any) -> np.ndarray:
        self.load()
        x = (resize_bilinear(pil, self._size) - self._mean) / self._std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def _forward(self, pil: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        x = self.preprocess(pil)  # loads the model first
        outputs = self._sess.run(None, {self._input: x})
        try:
            boxes = next(o for o in outputs if o.ndim == 3 and o.shape[-1] == 4)
            logits = next(o for o in outputs if o.ndim == 3 and o.shape[-1] > 4)
        except StopIteration as exc:
            raise AdapterError(f"{self.model_id}: unexpected ONNX outputs {[o.shape for o in outputs]}") from exc
        masks = next((o for o in outputs if o.ndim == 4), None)
        return boxes[0], logits[0], (masks[0] if masks is not None else None)

    def _select(
        self,
        pil: Any,
        boxes: np.ndarray,
        logits: np.ndarray,
        *,
        conf: float,
        iou: float | None,
        max_det: int,
        classes: list[str] | None,
    ) -> list[tuple[int, str, float, np.ndarray]]:
        """Rows ``(query, label, score, xyxy)``, highest score first (rfdetr's ``all_logits`` policy)."""
        width, height = pil_size(pil)
        prob = _ort.sigmoid(logits.astype(np.float32)).reshape(-1)
        n_cls = logits.shape[-1]
        order = np.argsort(-prob, kind="stable")[: min(self._num_select, prob.size)]
        order = order[prob[order] > conf]
        scale = np.array([width, height, width, height], np.float32)
        rows: list[tuple[int, str, float, np.ndarray]] = []
        wanted = {c.lower() for c in classes} if classes else None
        for flat in order:
            query, cls = divmod(int(flat), n_cls)
            label = self._names.get(cls, str(cls))
            if wanted is not None and label.lower() not in wanted:
                continue
            cx, cy, w, h = boxes[query]
            xyxy = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], np.float32) * scale
            rows.append((query, label, float(prob[flat]), np.clip(xyxy, 0, scale)))
        if iou is not None and rows:
            kept: list[tuple[int, str, float, np.ndarray]] = []
            for label in {r[1] for r in rows}:
                group = [r for r in rows if r[1] == label]
                idx = _ort.nms(np.stack([r[3] for r in group]), np.array([r[2] for r in group]), iou)
                kept += [group[j] for j in idx]
            rows = sorted(kept, key=lambda r: -r[2])
        return rows[:max_det]

    @staticmethod
    def _box(xyxy: np.ndarray) -> BoundingBox:
        return BoundingBox(x_min=float(xyxy[0]), y_min=float(xyxy[1]), x_max=float(xyxy[2]), y_max=float(xyxy[3]))

    def detect(
        self,
        pil: Any,
        *,
        conf: float = DEFAULT_CONF,
        iou: float | None = None,
        max_det: int = DEFAULT_MAX_DET,
        classes: list[str] | None = None,
    ) -> list[Detection]:
        boxes, logits, _ = self._forward(pil)
        rows = self._select(pil, boxes, logits, conf=conf, iou=iou, max_det=max_det, classes=classes)
        return [
            Detection(label=label, confidence=to_confidence(score), box=self._box(xyxy))
            for _, label, score, xyxy in rows
        ]


class RFDetrSegRunner(RFDetrRunner):
    """RF-DETR-Seg instance segmentation: boxes plus mask polygons."""

    def masks(self, pil: Any, **opts: Any) -> list[tuple[str, float, np.ndarray, np.ndarray]]:
        """``(label, score, xyxy, boolean mask at image size)`` per kept detection."""
        import cv2

        boxes, logits, masks = self._forward(pil)
        if masks is None:
            raise AdapterError(f"{self.model_id}: the ONNX file has no mask output")
        width, height = pil_size(pil)
        out = []
        for query, label, score, xyxy in self._select(pil, boxes, logits, **opts):
            logit = cv2.resize(masks[query].astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
            out.append((label, score, xyxy, logit > 0))
        return out

    def segment(
        self,
        pil: Any,
        *,
        conf: float = DEFAULT_CONF,
        iou: float | None = None,
        max_det: int = DEFAULT_MAX_DET,
        classes: list[str] | None = None,
    ) -> list[Segment]:
        import cv2

        out: list[Segment] = []
        for label, score, xyxy, mask in self.masks(pil, conf=conf, iou=iou, max_det=max_det, classes=classes):
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polygon: list[tuple[float, float]] = []
            if contours:
                largest = max(contours, key=cv2.contourArea)
                epsilon = 0.002 * cv2.arcLength(largest, True)
                approx = cv2.approxPolyDP(largest, epsilon, True).reshape(-1, 2)
                if len(approx) >= 3:
                    polygon = [(float(x), float(y)) for x, y in approx]
            out.append(
                Segment(
                    label=label, confidence=to_confidence(score), box=self._box(xyxy),
                    polygon=polygon, pixel_share=float(mask.mean()),
                )
            )
        return out
