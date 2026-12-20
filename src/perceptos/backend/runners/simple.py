"""Runners for Marqo NSFW, PP-OCRv5 (RapidOCR), BlazeFace, MediaPipe Pose and Depth Anything V2."""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from perceptos.backend._common import polygon_to_box, to_confidence
from perceptos.backend.runners import _ort
from perceptos.backend.runners.base import Runner, pil_size
from perceptos.foundation.errors import AdapterError, BackendUnavailableError, ValidationError
from perceptos.foundation.schemas import (
    MEDIAPIPE_POSE_KEYPOINTS,
    BoundingBox,
    DepthMap,
    DepthStats,
    Face,
    Keypoint,
    TextRegion,
)


# ------------------------------------------------------------------- Marqo NSFW
class MarqoNsfwRunner(Runner):
    """Marqo nsfw-image-detection-384 (our ONNX export); returns P(NSFW).

    Preprocessing is the model card's (timm's eval transform, stored in the export's
    metadata): bicubic resize of the shorter side to ``resolution / crop_pct``, centre crop
    to ``resolution``, mean/std 0.5. The centre crop drops the edges of very wide or tall
    images, as the original model does.
    """

    def _load(self, paths: dict[str, Path]) -> None:
        self._sess = _ort.session(paths["model.onnx"])
        meta = _ort.metadata(self._sess)
        self._input = self._sess.get_inputs()[0].name
        self._size = int(meta.get("resolution", 384))
        self._crop_pct = float(meta.get("crop_pct", 1.0))
        self._mean = np.asarray(meta.get("mean", list(_ort.HALF)), np.float32)
        self._std = np.asarray(meta.get("std", list(_ort.HALF)), np.float32)
        labels = [str(x).lower() for x in meta.get("labels", ["nsfw", "sfw"])]
        self._nsfw_index = labels.index("nsfw") if "nsfw" in labels else 0

    def preprocess(self, pil: Any) -> np.ndarray:
        from PIL import Image as PILImage

        self.load()
        img = pil.convert("RGB")
        width, height = img.size
        short = int(self._size / self._crop_pct)
        # torchvision Resize(int): the shorter side becomes `short`, the longer one is truncated.
        if width <= height:
            new_w, new_h = short, int(short * height / width)
        else:
            new_w, new_h = int(short * width / height), short
        img = img.resize((new_w, new_h), PILImage.Resampling.BICUBIC)
        # torchvision CenterCrop rounding.
        top = round((new_h - self._size) / 2.0)
        left = round((new_w - self._size) / 2.0)
        img = img.crop((left, top, left + self._size, top + self._size))
        x = (np.asarray(img, np.float32) * (1.0 / 255.0) - self._mean) / self._std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def nsfw_score(self, pil: Any) -> float:
        x = self.preprocess(pil)  # loads the model first
        logits = self._sess.run(None, {self._input: x})[0][0]
        return float(_ort.softmax(np.asarray(logits, np.float32))[self._nsfw_index])


# --------------------------------------------------------------------- PP-OCRv5
class PPOCRRunner(Runner):
    """PP-OCRv5 mobile detection + recognition through RapidOCR on ONNX Runtime."""

    def _load(self, paths: dict[str, Path]) -> None:
        try:
            from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as exc:
            raise BackendUnavailableError(
                "rapidocr is missing; it is part of the base install: pip install perceptos"
            ) from exc
        keys = self._keys_file(paths["rec.yml"])
        self._engine = RapidOCR(
            params={
                "Global.use_cls": False,
                "Global.log_level": "error",
                "Global.return_word_box": True,
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": ModelType.MOBILE,
                "Det.model_path": str(paths["det.onnx"]),
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": LangRec.CH,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.model_path": str(paths["rec.onnx"]),
                "Rec.rec_keys_path": str(keys),
            }
        )

    @staticmethod
    def _keys_file(yml: Path) -> Path:
        """Write the recogniser's character dictionary (from inference.yml) as one char per line."""
        import yaml

        keys = yml.with_name("rec_keys.txt")
        if not keys.is_file():
            data = yaml.safe_load(yml.read_text(encoding="utf-8"))
            chars = data["PostProcess"]["character_dict"]
            tmp = keys.with_suffix(".tmp")
            tmp.write_text("\n".join(str(c) for c in chars) + "\n", encoding="utf-8", newline="\n")
            tmp.replace(keys)
        return keys

    def read(self, pil: Any, *, min_confidence: float = 0.0, level: str = "line") -> list[TextRegion]:
        if level not in ("line", "word"):
            raise ValidationError("level must be 'line' or 'word'")
        self.load()
        bgr = np.ascontiguousarray(np.asarray(pil.convert("RGB"))[:, :, ::-1])
        out = self._engine(bgr)
        boxes = getattr(out, "boxes", None)
        texts = getattr(out, "txts", None)
        scores = getattr(out, "scores", None)
        if boxes is None or texts is None:
            return []
        lines: list[TextRegion] = []
        words: list[TextRegion] = []
        word_results = getattr(out, "word_results", None) or ()
        for index, (poly, text, score) in enumerate(zip(boxes, texts, scores or [1.0] * len(texts))):
            if float(score) < min_confidence:
                continue
            polygon = [(float(x), float(y)) for x, y in np.asarray(poly).reshape(-1, 2)]
            lines.append(
                TextRegion(
                    text=str(text), confidence=to_confidence(float(score)), box=polygon_to_box(polygon),
                    polygon=polygon, line_index=index, level="line",
                )
            )
            if level == "word" and index < len(word_results):
                for item in word_results[index] or ():
                    try:
                        w_text, w_score, w_box = item
                    except (TypeError, ValueError):
                        continue
                    w_poly = [(float(x), float(y)) for x, y in np.asarray(w_box).reshape(-1, 2)]
                    words.append(
                        TextRegion(
                            text=str(w_text), confidence=to_confidence(float(w_score)),
                            box=polygon_to_box(w_poly), polygon=w_poly, line_index=index, level="word",
                        )
                    )
        return words if level == "word" and words else lines


# -------------------------------------------------------------------- BlazeFace
BLAZEFACE_KEYPOINTS = (
    "right_eye", "left_eye", "nose_tip", "mouth_center", "right_ear_tragion", "left_ear_tragion",
)


#: Linux packages (Debian/Ubuntu names) for the EGL/GLES/GL libraries MediaPipe's native
#: code loads; headless servers and slim containers often lack them.
MEDIAPIPE_LINUX_PACKAGES = ("libegl1", "libgles2", "libgl1")
_GL_LIBRARY = re.compile(r"lib(?:EGL|GLES|GL)\b")


@contextmanager
def _mediapipe_native() -> Iterator[None]:
    """Turn MediaPipe's "libEGL.so.1: cannot open shared object file" into a clear error."""
    try:
        yield
    except OSError as exc:
        if not _GL_LIBRARY.search(str(exc)):
            raise
        packages = " ".join(MEDIAPIPE_LINUX_PACKAGES)
        raise BackendUnavailableError(
            f"mediapipe could not load a system graphics library ({exc}). "
            f"Install {packages}; on Debian/Ubuntu: "
            f"sudo apt-get update && sudo apt-get install -y {packages}"
        ) from exc


def _mediapipe() -> tuple[Any, Any, Any]:
    try:
        with _mediapipe_native():
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
    except ImportError as exc:
        raise BackendUnavailableError(
            "mediapipe is missing; it is part of the base install: pip install perceptos"
        ) from exc
    return mp, BaseOptions, vision


def _mp_image(mp: Any, pil: Any) -> Any:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(pil.convert("RGB"))))


class BlazeFaceRunner(Runner):
    """MediaPipe BlazeFace full-range face detector (6 keypoints)."""

    MIN_SCORE = 0.2

    def _load(self, paths: dict[str, Path]) -> None:
        mp, BaseOptions, vision = _mediapipe()
        self._mp = mp
        with _mediapipe_native():
            self._detector = vision.FaceDetector.create_from_options(
                vision.FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_buffer=paths["blaze_face_full_range.tflite"].read_bytes()),
                    running_mode=vision.RunningMode.IMAGE,
                    min_detection_confidence=self.MIN_SCORE,
                )
            )

    def faces(self, pil: Any, *, conf: float = 0.5, landmarks: bool = True) -> list[Face]:
        self.load()
        width, height = pil_size(pil)
        result = self._detector.detect(_mp_image(self._mp, pil))
        out: list[Face] = []
        for det in result.detections:
            score = float(det.categories[0].score) if det.categories else 0.0
            if score < conf:
                continue
            bb = det.bounding_box
            x0, y0 = max(0.0, float(bb.origin_x)), max(0.0, float(bb.origin_y))
            x1, y1 = min(float(width), x0 + float(bb.width)), min(float(height), y0 + float(bb.height))
            points = None
            if landmarks and det.keypoints:
                points = {
                    BLAZEFACE_KEYPOINTS[i]: (float(kp.x) * width, float(kp.y) * height)
                    for i, kp in enumerate(det.keypoints[: len(BLAZEFACE_KEYPOINTS)])
                }
            out.append(
                Face(
                    label="face", confidence=to_confidence(score),
                    box=BoundingBox(x_min=x0, y_min=y0, x_max=max(x0, x1), y_max=max(y0, y1)),
                    landmarks=points,
                )
            )
        return sorted(out, key=lambda f: -f.confidence.value)


# ------------------------------------------------------------- MediaPipe Pose
class MediaPipePoseRunner(Runner):
    """MediaPipe Pose Landmarker Full: one person per call (run it on person crops)."""

    def _load(self, paths: dict[str, Path]) -> None:
        mp, BaseOptions, vision = _mediapipe()
        self._mp = mp
        with _mediapipe_native():
            self._landmarker = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=paths["pose_landmarker_full.task"].read_bytes()),
                    running_mode=vision.RunningMode.IMAGE,
                    num_poses=1,
                    output_segmentation_masks=False,
                )
            )

    def keypoints(self, pil: Any, *, offset: tuple[float, float] = (0.0, 0.0)) -> list[Keypoint] | None:
        """Return the 33 keypoints of the most prominent person in `pil`, shifted by `offset`."""
        self.load()
        width, height = pil_size(pil)
        result = self._landmarker.detect(_mp_image(self._mp, pil))
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks[0]
        if len(landmarks) != len(MEDIAPIPE_POSE_KEYPOINTS):
            raise AdapterError(f"expected 33 pose landmarks, got {len(landmarks)}")
        return [
            Keypoint(
                name=name,
                x=float(lm.x) * width + offset[0],
                y=float(lm.y) * height + offset[1],
                confidence=to_confidence(float(getattr(lm, "visibility", None) or 0.0)),
            )
            for name, lm in zip(MEDIAPIPE_POSE_KEYPOINTS, landmarks)
        ]


# --------------------------------------------------------------------- Depth
class DepthAnythingRunner(Runner):
    """Depth Anything V2 (relative inverse depth; larger is nearer)."""

    def _load(self, paths: dict[str, Path]) -> None:
        self._sess = _ort.session(paths["model.onnx"])
        self._input = self._sess.get_inputs()[0].name

    @staticmethod
    def _size_for(height: int, width: int, target: int, multiple: int = 14) -> tuple[int, int]:
        # As the DPT image processor with keep_aspect_ratio: the scale closer to 1, rounded to 14.
        sh, sw = target / height, target / width
        scale = sw if abs(1 - sw) < abs(1 - sh) else sh
        return (
            max(multiple, round(height * scale / multiple) * multiple),
            max(multiple, round(width * scale / multiple) * multiple),
        )

    def predict(self, pil: Any, *, size: int = 518) -> np.ndarray:
        from PIL import Image as PILImage

        if size not in (364, 518):
            raise ValidationError("size must be 364 or 518")
        self.load()
        width, height = pil_size(pil)
        nh, nw = self._size_for(height, width, size)
        x = _ort.to_chw(pil, (nw, nh), _ort.IMAGENET_MEAN, _ort.IMAGENET_STD, PILImage.Resampling.BICUBIC)
        out = self._sess.run(None, {self._input: x})[0]
        return np.asarray(out, np.float32).reshape(out.shape[-2], out.shape[-1])

    @staticmethod
    def encode(depth: np.ndarray, output: str) -> tuple[DepthMap | None, DepthStats | None]:
        from PIL import Image as PILImage

        lo, hi = float(depth.min()), float(depth.max())
        height, width = depth.shape
        if output == "stats":
            return None, DepthStats(
                width=width, height=height, min=lo, max=hi,
                mean=float(depth.mean()), median=float(np.median(depth)),
            )
        if output not in ("png16", "png8"):
            raise ValidationError("output must be 'png16', 'png8' or 'stats'")
        norm = (depth - lo) / max(hi - lo, 1e-6)
        if output == "png16":
            image = PILImage.fromarray((norm * 65535).round().astype(np.uint16))
        else:
            image = PILImage.fromarray((norm * 255).round().astype(np.uint8))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return (
            DepthMap(
                width=width, height=height, encoding=output,  # type: ignore[arg-type]
                data=base64.b64encode(buf.getvalue()).decode("ascii"), min=lo, max=hi,
            ),
            None,
        )
