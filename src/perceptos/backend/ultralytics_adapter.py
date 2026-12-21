from __future__ import annotations

import time
from typing import Any

import numpy as np

from perceptos import models
from perceptos.backend.base import Backend
from perceptos.foundation.errors import AdapterError, BackendUnavailableError, PerceptosError
from perceptos.foundation.imaging import download_video_to_tempfile, load_rgb
from perceptos.foundation.schemas import (
    COCO_KEYPOINTS,
    BoundingBox,
    ClassificationEntry,
    ClassificationResult,
    Confidence,
    Detection,
    DetectionResult,
    FrameDetections,
    Image,
    Keypoint,
    Pose,
    PoseInfo,
    PoseResult,
    Result,
    Segment,
    SegmentationResult,
    Task,
    Video,
    VideoDetectionResult,
)
from perceptos.viz import _open_video_writer

MODEL_ID = "ultralytics-yolo11"


class UltralyticsAdapter(Backend):
    """`Backend` that runs Ultralytics YOLO models (extra: ``perceptos[ultralytics]``).

    Restricted: Ultralytics is AGPL-3.0, so serving it over a network obliges you
    to publish your source. It is never a default, it warns when loaded, and
    ``perceptos serve`` refuses it unless ``PERCEPTOS_ALLOW_NONCOMMERCIAL=1``.

    Args:
        detect_model: Path or model identifier for the detection model
            (e.g. `"yolo11n.pt"`).
        classify_model: Path or model identifier for the classification
            model (e.g. `"yolo11n-cls.pt"`).
        name: Registry name; defaults to `"ultralytics"`.
    """

    model_id = MODEL_ID
    supported_tasks = frozenset(
        {Task.DETECT, Task.CLASSIFY, Task.SEGMENT, Task.POSE}
    )
    supported_video_tasks = frozenset({Task.DETECT})
    supported_video_annotate_tasks = frozenset({Task.DETECT})

    def __init__(
        self,
        *,
        detect_model: str = "yolo11n.pt",
        classify_model: str = "yolo11n-cls.pt",
        name: str = "ultralytics",
        segment_model: str = "yolo11n-seg.pt",
        pose_model: str = "yolo11n-pose.pt",
    ) -> None:
        self.name = name
        self._detect_model_path = detect_model
        self._classify_model_path = classify_model
        self._detect_model: Any = None
        self._classify_model: Any = None
        self._segment_model_path = segment_model
        self._pose_model_path = pose_model
        self._segment_model: Any = None
        self._pose_model: Any = None

    def _load_ultralytics(self) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise BackendUnavailableError(
                "UltralyticsAdapter needs the ultralytics package: pip install 'perceptos[ultralytics]'"
            ) from exc
        models.warn_if_restricted(MODEL_ID)
        return YOLO

    def is_loaded(self) -> bool:
        return any(
            m is not None
            for m in (
                self._detect_model,
                self._classify_model,
                self._segment_model,
                self._pose_model,
            )
        )

    def unload(self) -> None:
        self._detect_model = None
        self._classify_model = None
        self._segment_model = None
        self._pose_model = None

    def _with_device(self, options: dict[str, Any]) -> dict[str, Any]:
        """Set Ultralytics' ``device`` option from the effective device, unless it is auto."""
        device = {"cpu": "cpu", "cuda": "cuda:0", "mps": "mps"}.get(self.effective_device())
        return options if device is None or "device" in options else {**options, "device": device}

    def warm_up(self) -> None:
        YOLO = self._load_ultralytics()
        if self._detect_model is None:
            self._detect_model = YOLO(self._detect_model_path)
        if self._classify_model is None:
            self._classify_model = YOLO(self._classify_model_path)

    def infer(self, task: Task, image: Image, **options: Any) -> Result:
        if not self.supports(task):
            raise BackendUnavailableError(
                f"UltralyticsAdapter does not support task {task.value!r}"
            )
        options = self._with_device(options)
        start = time.perf_counter()
        result: Result
        try:
            if task is Task.DETECT:
                result = self._infer_detect(image, **options)
            elif task is Task.CLASSIFY:
                result = self._infer_classify(image, **options)
            elif task is Task.SEGMENT:
                result = self._infer_segment(image, **options)
            else:
                result = self._infer_pose(image, **options)
        except PerceptosError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"Ultralytics inference failed for task {task.value!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        return result.model_copy(update={"latency_ms": latency_ms})

    def infer_video(self, task: Task, video: Video, **options: Any) -> Result:
        if not self.supports_video(task):
            raise BackendUnavailableError(
                f"UltralyticsAdapter does not support video for task {task.value!r}"
            )
        options = self._with_device(options)
        start = time.perf_counter()
        try:
            result = self._infer_detect_video(video, **options)
        except PerceptosError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"Ultralytics video inference failed for task {task.value!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        return result.model_copy(update={"latency_ms": latency_ms})

    def infer_video_and_annotate(
        self, task: Task, video: Video, *, output_path: Any, **options: Any
    ) -> tuple[Result, object]:
        if not self.supports_video_annotate(task):
            raise BackendUnavailableError(
                f"UltralyticsAdapter does not support combined video "
                f"detect-and-annotate for task {task.value!r}"
            )
        options = self._with_device(options)
        start = time.perf_counter()
        try:
            result, out_path = self._infer_detect_video_and_annotate(
                video, output_path=output_path, **options
            )
        except PerceptosError:
            raise
        except Exception as exc:
            raise AdapterError(
                f"Ultralytics video detect-and-annotate failed for task {task.value!r}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        return result.model_copy(update={"latency_ms": latency_ms}), out_path

    def _infer_detect_video_and_annotate(
        self,
        video: Video,
        *,
        output_path: Any,
        show_labels: bool = True,
        show_confidence: bool = True,
        box_color: tuple[int, int, int] | None = None,
        text_color: tuple[int, int, int] = (255, 255, 255),
        line_width: int = 3,
        font_size: int = 16,
        **options: Any,
    ) -> tuple[VideoDetectionResult, Any]:
        """Run inference and write the annotated video in one decode pass.

        Draws on the frame Ultralytics already decoded (`raw.orig_img`)
        instead of reading the video a second time.
        """
        import os
        from pathlib import Path as _Path

        from perceptos.viz import (
            _draw_boxes,
            _load_cv2,
        )

        cv2 = _load_cv2()
        from PIL import Image as PILImage

        YOLO = self._load_ultralytics()
        if self._detect_model is None:
            self._detect_model = YOLO(self._detect_model_path)

        sample_every_n_frames = int(options.pop("sample_every_n_frames", 1))
        source, temp_file = self._video_source_for(video)

        probe = cv2.VideoCapture(source)
        fps = video.fps or (probe.get(cv2.CAP_PROP_FPS) or 30.0)
        probe.release()

        out_path = _Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = None
        frames: list[FrameDetections] = []

        try:
            stream = self._detect_model(source, stream=True, verbose=False, **options)
            for idx, raw in enumerate(stream):
                orig_bgr = raw.orig_img
                if writer is None:
                    height, width = orig_bgr.shape[:2]
                    writer = _open_video_writer(cv2, str(out_path), fps, width, height)

                detections: list[Detection] = []
                if idx % sample_every_n_frames == 0:
                    names = raw.names
                    for box in raw.boxes:
                        xyxy = box.xyxy[0].tolist()
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = (
                            names.get(cls_id, str(cls_id))
                            if isinstance(names, dict)
                            else str(cls_id)
                        )
                        detection = Detection(
                            label=label,
                            confidence=Confidence(value=conf),
                            box=BoundingBox(
                                x_min=xyxy[0], y_min=xyxy[1], x_max=xyxy[2], y_max=xyxy[3]
                            ),
                        )
                        detections.append(detection)
                    frames.append(FrameDetections(frame_index=idx, detections=detections))

                frame_to_write = orig_bgr
                if detections:
                    frame_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
                    annotated_pil = _draw_boxes(
                        PILImage.fromarray(frame_rgb),
                        detections,
                        show_labels=show_labels,
                        show_confidence=show_confidence,
                        box_color=box_color,
                        text_color=text_color,
                        line_width=line_width,
                        font_size=font_size,
                    )
                    frame_to_write = cv2.cvtColor(np.array(annotated_pil), cv2.COLOR_RGB2BGR)

                writer.write(frame_to_write)
        finally:
            if writer is not None:
                writer.release()
            if temp_file is not None:
                os.unlink(temp_file)

        result = VideoDetectionResult(
            backend=self.name, latency_ms=0.0, frames=frames, frame_count=len(frames), fps=fps
        )
        return result, out_path

    def _source_for(self, image: Image) -> Any:
        """Return the validated, upright RGB pixels as a PIL image."""
        return load_rgb(image)

    def _video_source_for(self, video: Video) -> tuple[Any, str | None]:
        """Return ``(source, temp_path_or_None)`` for Ultralytics.

        Ultralytics decodes video itself and needs a file path or URL, not an
        in-memory buffer. Paths pass through. URLs are downloaded with the
        image-URL SSRF checks, and raw bytes are written, to a temporary file,
        which the caller deletes.
        """
        if video.path is not None:
            return str(video.path), None
        if video.data is None and video.url is not None:
            temp_path = download_video_to_tempfile(video.url)
            return temp_path, temp_path
        if video.data is not None:
            import tempfile

            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp:
                temp.write(video.data)
                return temp.name, temp.name
        raise AdapterError("video has neither `path`, `url` nor `data` set")

    def _infer_detect(self, image: Image, **options: Any) -> DetectionResult:
        YOLO = self._load_ultralytics()
        if self._detect_model is None:
            self._detect_model = YOLO(self._detect_model_path)
        raw = self._detect_model(self._source_for(image), verbose=False, **options)[0]

        detections: list[Detection] = []
        names = raw.names
        for box in raw.boxes:
            xyxy = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            detection = Detection(
                label=label,
                confidence=Confidence(value=conf),
                box=BoundingBox(x_min=xyxy[0], y_min=xyxy[1], x_max=xyxy[2], y_max=xyxy[3]),
            )
            detections.append(detection)
        return DetectionResult(backend=self.name, latency_ms=0.0, detections=detections)

    @staticmethod
    def _raw_boxes(raw: Any) -> list[tuple[str, float, list[float]]]:
        """``(label, confidence, xyxy)`` for each box in an Ultralytics result."""
        names = raw.names
        out: list[tuple[str, float, list[float]]] = []
        for box in raw.boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            out.append((label, float(box.conf[0]), box.xyxy[0].tolist()))
        return out

    def _infer_segment(self, image: Image, **options: Any) -> SegmentationResult:
        YOLO = self._load_ultralytics()
        if self._segment_model is None:
            self._segment_model = YOLO(self._segment_model_path)
        raw = self._segment_model(self._source_for(image), verbose=False, **options)[0]
        polygons = (
            []
            if raw.masks is None
            else [[(float(x), float(y)) for x, y in np.asarray(p)] for p in raw.masks.xy]
        )
        segments = [
            Segment(
                label=label,
                confidence=Confidence(value=conf),
                box=BoundingBox(x_min=xy[0], y_min=xy[1], x_max=xy[2], y_max=xy[3]),
                polygon=polygon,
            )
            for (label, conf, xy), polygon in zip(self._raw_boxes(raw), polygons, strict=False)
        ]
        return SegmentationResult(backend=self.name, latency_ms=0.0, segments=segments)

    def _infer_pose(self, image: Image, **options: Any) -> PoseResult:
        YOLO = self._load_ultralytics()
        if self._pose_model is None:
            self._pose_model = YOLO(self._pose_model_path)
        raw = self._pose_model(self._source_for(image), verbose=False, **options)[0]
        kp = raw.keypoints
        points = np.asarray(kp.xy) if kp is not None else np.zeros((0, 0, 2))
        scores = np.asarray(kp.conf) if kp is not None and kp.conf is not None else None
        poses: list[Pose] = []
        for i, (label, conf, xy) in enumerate(self._raw_boxes(raw)):
            person = points[i] if i < len(points) else []
            names = COCO_KEYPOINTS if len(person) == len(COCO_KEYPOINTS) else None
            keypoints = [
                Keypoint(
                    name=names[k] if names else f"kp{k}",
                    x=float(x),
                    y=float(y),
                    confidence=Confidence(value=float(scores[i][k]) if scores is not None else 1.0),
                )
                for k, (x, y) in enumerate(person)
            ]
            poses.append(
                Pose(
                    label=label,
                    confidence=Confidence(value=conf),
                    box=BoundingBox(x_min=xy[0], y_min=xy[1], x_max=xy[2], y_max=xy[3]),
                    keypoints=keypoints,
                    pose=PoseInfo(
                        mean_confidence=sum(k.confidence.value for k in keypoints) / len(keypoints),
                        source="model",
                    )
                    if keypoints
                    else None,
                    reason=None if keypoints else "not_found",
                )
            )
        return PoseResult(
            backend=self.name, latency_ms=0.0, poses=poses,
            keypoint_schema="coco-17" if any(len(p.keypoints) == len(COCO_KEYPOINTS) for p in poses) else None,
        )

    def _infer_classify(self, image: Image, **options: Any) -> ClassificationResult:
        YOLO = self._load_ultralytics()
        if self._classify_model is None:
            self._classify_model = YOLO(self._classify_model_path)
        raw = self._classify_model(self._source_for(image), verbose=False, **options)[0]

        entries: list[ClassificationEntry] = []
        names = raw.names
        probs = raw.probs
        if probs is not None:
            for idx, score in zip(probs.top5, probs.top5conf.tolist(), strict=False):
                label = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
                entries.append(
                    ClassificationEntry(label=label, confidence=Confidence(value=float(score)))
                )
        return ClassificationResult(backend=self.name, latency_ms=0.0, entries=entries)

    def _infer_detect_video(self, video: Video, **options: Any) -> VideoDetectionResult:
        import os

        YOLO = self._load_ultralytics()
        if self._detect_model is None:
            self._detect_model = YOLO(self._detect_model_path)

        sample_every_n_frames = int(options.pop("sample_every_n_frames", 1))
        source, temp_file = self._video_source_for(video)

        frames: list[FrameDetections] = []
        try:
            stream = self._detect_model(
                source, stream=True, verbose=False, vid_stride=sample_every_n_frames, **options
            )
            for i, raw in enumerate(stream):
                actual_idx = i * sample_every_n_frames
                names = raw.names
                detections: list[Detection] = []
                for box in raw.boxes:
                    xyxy = box.xyxy[0].tolist()
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    label = (
                        names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                    )
                    detection = Detection(
                        label=label,
                        confidence=Confidence(value=conf),
                        box=BoundingBox(x_min=xyxy[0], y_min=xyxy[1], x_max=xyxy[2], y_max=xyxy[3]),
                    )
                    detections.append(detection)
                frames.append(FrameDetections(frame_index=actual_idx, detections=detections))
        finally:
            if temp_file is not None:
                os.unlink(temp_file)

        return VideoDetectionResult(
            backend=self.name,
            latency_ms=0.0,
            frames=frames,
            frame_count=len(frames),
            fps=video.fps,
        )
