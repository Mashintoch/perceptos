from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Generic, Literal, Self, TypeVar
from urllib.parse import urlparse

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    computed_field,
    field_validator,
)

from perceptos.foundation.errors import PerceptosError, ValidationError

logger = logging.getLogger(__name__)


class Task(str, Enum):
    """The task an inference call performs."""

    DETECT = "detect"
    CLASSIFY = "classify"
    OCR = "ocr"
    FACE = "face"
    MODERATE = "moderate"
    SEGMENT = "segment"
    POSE = "pose"
    DEPTH = "depth"


#: Version of the response schema. Within "1" changes are additive only.
SCHEMA_VERSION = "1"


class ModelInfo(BaseModel):
    """The model that produced a result, with its licence (``model`` in responses)."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    id: str
    licence: str
    licence_class: str = Field(
        validation_alias=AliasChoices("licence_class", "class"), serialization_alias="class"
    )


class ImageInfo(BaseModel):
    """Size of the input image after EXIF orientation, in pixels."""

    model_config = ConfigDict(frozen=True)

    width: int
    height: int


class Confidence(BaseModel):
    """A confidence score in ``[0.0, 1.0]``."""

    model_config = ConfigDict(frozen=True)

    value: float = Field(ge=0.0, le=1.0)

    def __float__(self) -> float:
        return self.value

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"Confidence({self.value:.4f})"


class Image(BaseModel):
    """Input image, held as a path, encoded bytes or decoded pixels.

    Build one with the ``from_*`` constructors or let the public API do it.
    Backends read pixels through :func:`perceptos.foundation.imaging.load_rgb`,
    never ``path`` or ``data``, so size limits and EXIF orientation apply.

    Attributes:
        source: Original source identifier: a path, URL, ``"<bytes>"``, etc.
        path: Local file path, when the image came from one.
        data: Encoded image bytes, when supplied and not yet decoded.
        pixels: Decoded, upright RGB ``PIL.Image`` once the image was loaded.
        width, height: Decoded size in pixels, once known.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    source: str = Field(description="Original source identifier: a path, URL, or '<bytes>'.")
    path: str | Path | None = None
    data: bytes | None = None
    pixels: Any = Field(default=None, exclude=True, repr=False)
    width: int | None = None
    height: int | None = None

    @classmethod
    def from_path(cls, path: str | Path) -> Image:
        """Wrap a local file path. URLs are rejected; use `from_url` explicitly."""
        path_str = str(path)
        if urlparse(path_str).scheme in ("http", "https"):
            raise ValidationError(
                f"{path_str!r} is a URL; use Image.from_url() (network fetch is opt-in)"
            )
        return cls(source=path_str, path=Path(path))

    @classmethod
    def from_bytes(cls, data: bytes, *, source: str = "<bytes>") -> Image:
        return cls(source=source, data=data)

    @classmethod
    def from_base64(cls, text: str) -> Image:
        """Decode a base64 image (optionally a ``data:image/...;base64,`` URL)."""
        from perceptos.foundation.imaging import decode_base64

        return cls(source="<base64>", data=decode_base64(text))

    @classmethod
    def from_pil(cls, image: Any) -> Image:
        """Wrap a ``PIL.Image.Image`` (decoded and EXIF-corrected immediately)."""
        from perceptos.foundation.imaging import to_image

        return to_image(image)

    @classmethod
    def from_array(cls, array: Any) -> Image:
        """Wrap a numpy array in RGB order (see :func:`~perceptos.foundation.imaging.array_to_image`)."""
        from perceptos.foundation.imaging import to_image

        return to_image(array)

    @classmethod
    def from_url(cls, url: str, *, timeout: float = 30.0, max_bytes: int = 20 * 1024 * 1024) -> Image:
        """Fetch `url` and wrap the downloaded bytes as a `Image`.

        Calling this is an explicit opt-in to a network request.

        Raises:
            ValidationError: if the URL cannot be fetched or exceeds `max_bytes`.
        """
        from perceptos.foundation.imaging import fetch_url

        return cls(source=url, data=fetch_url(url, timeout=timeout, max_bytes=max_bytes))

    @classmethod
    def from_source(cls, source: str, *, allow_urls: bool = False) -> Image:
        """Build a `Image` from a local file path, or a URL if `allow_urls` is True."""
        if source.startswith(("http://", "https://")):
            if not allow_urls:
                raise ValidationError(
                    "URL inputs are disabled; pass allow_urls=True or set "
                    "Config.inputs.allow_urls"
                )
            return cls.from_url(source)
        return cls.from_path(source)


def _check_url_is_video(url: str, *, timeout: float) -> None:
    """Raise if `url` reports a content type that is clearly not video.

    Tries HEAD, then a 1-byte ranged GET because some servers reject HEAD.
    Both requests get the same SSRF checks as image URLs, so a URL that points
    at a private or reserved address raises. If the server answers neither,
    the check is skipped rather than rejecting a URL that could not be checked.
    """
    from perceptos.foundation.imaging import probe_video_url

    content_type = probe_video_url(url, timeout=timeout)
    if content_type is None:
        logger.debug("video URL check got no answer from %s", url)
        return

    normalized = content_type.split(";")[0].strip().lower()
    if normalized.startswith("video/") or normalized == "application/octet-stream":
        return

    raise ValidationError(
        f"URL is not a direct link to a video file (content type {content_type!r}); "
        "link the raw file, or pass verify=False to skip this check"
    )


class Video(BaseModel):
    """Input video, held as a path, URL or encoded bytes."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    source: str = Field(description="Original source identifier: a path, URL, or '<bytes>'.")
    path: Path | None = None
    url: str | None = None
    data: bytes | None = None
    fps: float | None = Field(default=None, description="Frames per second, if known.")

    @classmethod
    def from_path(cls, path: str | Path) -> Video:
        p = Path(path)
        return cls(source=str(p), path=p)

    @classmethod
    def from_bytes(cls, data: bytes, *, source: str = "<bytes>") -> Video:
        return cls(source=source, data=data)

    @classmethod
    def from_url(cls, url: str, *, verify: bool = True, timeout: float = 10.0) -> Video:
        """Wrap a video URL. Nothing is downloaded here.

        When the video is used, the URL is downloaded with the same checks as
        image URLs (public addresses only, redirects validated) and decoded
        from a local file; see `InputPolicy.max_video_bytes`.

        Args:
            url: Direct link to a video file, not a web page or player.
            verify: Check up front that the URL serves video (HEAD, falling
                back to a 1-byte ranged GET), so a bad link fails here rather
                than inside the backend. Skipped if the server answers neither.
            timeout: Seconds to wait for the check.

        Raises:
            ValidationError: if the URL is not http(s), or `verify` is set
                and the URL is blocked (a private or reserved address) or
                serves something other than video, such as an HTML page.
        """
        if urlparse(url).scheme not in ("http", "https"):
            raise ValidationError(f"only http(s) video URLs are supported: {url!r}")
        if verify:
            _check_url_is_video(url, timeout=timeout)
        return cls(source=url, url=url)

    @classmethod
    def from_source(cls, source: str) -> Video:
        """Build a `Video` from a URL or a local file path."""
        if source.startswith(("http://", "https://")):
            return cls.from_url(source)
        return cls.from_path(source)


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box, ``(x_min, y_min, x_max, y_max)``."""

    model_config = ConfigDict(frozen=True)

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @field_validator("x_max")
    @classmethod
    def _x_order(cls, v: float, info: Any) -> float:
        x_min = info.data.get("x_min")
        if x_min is not None and v < x_min:
            raise ValueError("x_max must be >= x_min")
        return v


Point = tuple[float, float]


class TextRegion(BaseModel):
    """A word or line of text found by OCR.

    Attributes:
        text: The recognized string.
        confidence: Recognition confidence.
        box: Axis-aligned bounding box.
        polygon: The tight outline as 4+ ``(x, y)`` points, when the engine
            provides one (rotated or skewed text).
        line_index: Zero-based reading-order line this region belongs to.
        level: ``"word"`` for engine segments, ``"line"`` for merged lines.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    confidence: Confidence
    box: BoundingBox | None = None
    polygon: list[Point] | None = None
    line_index: int | None = None
    level: Literal["word", "line"] = "word"


class Result(BaseModel):
    """Base class for results returned by the public API.

    Every task's response is this envelope plus the task's item list (``detections``,
    ``entries``, ...). Fields are snake_case and, within schema version 1, only ever
    added.

    Attributes:
        schema_version: Response schema version (`SCHEMA_VERSION`).
        task: Task that produced this result.
        backend: Name of the backend adapter that produced the result.
        model: The model used, with its licence and class, when known.
        latency_ms: Wall-clock inference time in milliseconds.
        created_at: Unix timestamp when the result was constructed.
        image: Input size after EXIF orientation, when known.
        request_id: Set by the server.
        credits: Credits charged for the call; set by the server.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    schema_version: str = SCHEMA_VERSION
    task: Task
    backend: str
    model: ModelInfo | None = None
    latency_ms: float
    created_at: float = Field(default_factory=time.time)
    image: ImageInfo | None = None
    request_id: str | None = None
    credits: int | None = None

    # Name of the list field holding this result's items (used by `filter`).
    _items_field: ClassVar[str | None] = None

    def to_dict(self) -> dict[str, Any]:
        """Return the result as JSON-compatible Python data."""
        return self.model_dump(mode="json", by_alias=True)

    def to_json(self, *, indent: int | None = None) -> str:
        """Return the result as a JSON string."""
        return self.model_dump_json(indent=indent, by_alias=True)

    def filter(
        self, *, min_conf: float | None = None, labels: Iterable[str] | None = None
    ) -> Self:
        """Return a copy keeping only items that match.

        Args:
            min_conf: Keep items with confidence >= this.
            labels: Keep items whose label (class name, OCR text, or
                moderation category) is in this collection.

        Results without an item list are returned unchanged.
        """
        field = self._items_field
        if field is None:
            return self
        wanted = set(labels) if labels is not None else None
        kept = [
            item
            for item in getattr(self, field)
            if (min_conf is None or item.confidence.value >= min_conf)
            and (wanted is None or _label_of(item) in wanted)
        ]
        return self.model_copy(update={field: kept})

    def draw(self, image: Any, **options: Any) -> Any:
        """Return a PIL image with this result drawn on `image` (nothing is saved).

        Images need only Pillow; video needs the ``viz`` extra. Extra
        `options` go to the drawing code
        (``show_labels``, ``show_confidence``, ``box_color``, ``line_width``,
        ``font_size``, ``text_color``).
        """
        from perceptos.viz import draw_result

        return draw_result(image, self, **options)


def _label_of(item: Any) -> str:
    for attr in ("label", "category", "text"):
        value = getattr(item, attr, None)
        if isinstance(value, str):
            return value
    return ""


class Detection(BaseModel):
    """A single detected object instance."""

    model_config = ConfigDict(frozen=True)

    label: str
    confidence: Confidence
    box: BoundingBox
    #: Always null. Demographic estimation was removed from detect; the field stays
    #: so the v1 wire format (which the site renders) does not change.
    face_estimate: None = None


class DetectionResult(Result):
    """Object-detection result."""

    task: Task = Task.DETECT
    detections: list[Detection] = Field(default_factory=list)
    _items_field: ClassVar[str | None] = "detections"

    def to_coco(
        self,
        *,
        image_id: int = 1,
        file_name: str | None = None,
        width: int | None = None,
        height: int | None = None,
        category_ids: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Export as a COCO-format dict (``images``, ``annotations``, ``categories``).

        Boxes become ``[x, y, width, height]``. Category ids come from
        `category_ids` if given, otherwise 1..N over the sorted labels seen.
        The model score is kept as an extra ``score`` field on each annotation.
        """
        return detections_to_coco(
            [(image_id, file_name, width, height, self.detections)], category_ids=category_ids
        )

    def annotate(
        self,
        image: Any,
        *,
        show_labels: bool = True,
        show_confidence: bool = True,
        output_path: Any = None,
        **options: Any,
    ) -> Any:
        """Draw `self.detections` on `image` and return the annotated image.

        Requires the ``viz`` extra.
        """
        from perceptos.viz import render_detections

        return render_detections(
            image,
            self,
            show_labels=show_labels,
            show_confidence=show_confidence,
            output_path=output_path,
            **options,
        )


class FrameDetections(BaseModel):
    """Detections found in a single sampled frame of a video.

    With tracking, those that belong to a track are
    :class:`~perceptos.tracking.TrackedDetection` items, which add ``track_id``,
    ``age_s`` and ``hits``.
    """

    model_config = ConfigDict(frozen=True)

    frame_index: int
    timestamp_s: float | None = None
    # SerializeAsAny: a TrackedDetection keeps its extra fields; a plain one is unchanged.
    detections: list[SerializeAsAny[Detection]] = Field(default_factory=list)


class VideoDetectionResult(Result):
    """Object-detection result over a video.

    `frames` holds one :class:`FrameDetections` per processed frame, not per
    source frame; see `sample_every_n_frames` on `ObjectDetector.detect_video`.
    """

    task: Task = Task.DETECT
    frames: list[FrameDetections] = Field(default_factory=list)
    frame_count: int = 0
    fps: float | None = None

    def filter(
        self, *, min_conf: float | None = None, labels: Iterable[str] | None = None
    ) -> Self:
        """Filter the detections in every frame; the frames are kept."""
        wanted = set(labels) if labels is not None else None
        frames = [
            f.model_copy(
                update={
                    "detections": [
                        d
                        for d in f.detections
                        if (min_conf is None or d.confidence.value >= min_conf)
                        and (wanted is None or d.label in wanted)
                    ]
                }
            )
            for f in self.frames
        ]
        return self.model_copy(update={"frames": frames})

    def to_coco(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        category_ids: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Export as COCO, one image per processed frame (id = frame index + 1)."""
        return detections_to_coco(
            [
                (f.frame_index + 1, f"frame_{f.frame_index:06d}", width, height, f.detections)
                for f in self.frames
            ],
            category_ids=category_ids,
        )

    def annotate(
        self,
        video: Any,
        *,
        output_path: Any,
        show_labels: bool = True,
        show_confidence: bool = True,
        **options: Any,
    ) -> Any:
        """Draw `self.frames` onto `video` and write an annotated video file.

        Requires the ``viz`` extra. `video` is decoded again, separately from
        the `detect_video` call that produced this result.
        """
        from perceptos.viz import render_video

        return render_video(
            video,
            self,
            output_path=output_path,
            show_labels=show_labels,
            show_confidence=show_confidence,
            **options,
        )


class ClassificationEntry(BaseModel):
    """A single label/score pair from an image classification task."""

    model_config = ConfigDict(frozen=True)

    label: str
    confidence: Confidence


class ClassificationResult(Result):
    """Image-classification result.

    Attributes:
        mode: How confidences were computed: ``"softmax"`` (choose-one; they sum to 1 over
            the candidate labels) or ``"sigmoid"`` (multi-label; independent per label).
            ``None`` for backends that do not say.
    """

    task: Task = Task.CLASSIFY
    entries: list[ClassificationEntry] = Field(default_factory=list)
    mode: Literal["softmax", "sigmoid"] | None = None
    _items_field: ClassVar[str | None] = "entries"

    @property
    def top(self) -> ClassificationEntry | None:
        if not self.entries:
            return None
        return max(self.entries, key=lambda e: e.confidence.value)


class OcrResult(Result):
    """OCR result.

    ``regions`` are word-level, in reading order. When they carry a
    ``line_index``, :attr:`lines` merges them into lines and :attr:`text`
    separates lines with newlines.
    """

    task: Task = Task.OCR
    regions: list[TextRegion] = Field(default_factory=list)
    _items_field: ClassVar[str | None] = "regions"

    @property
    def lines(self) -> list[TextRegion]:
        """Line-level regions (text joined left to right, mean confidence, union box)."""
        grouped: dict[int, list[TextRegion]] = {}
        for g in self.regions:
            if g.line_index is not None:
                grouped.setdefault(g.line_index, []).append(g)
        out: list[TextRegion] = []
        for idx in sorted(grouped):
            words = grouped[idx]
            boxes = [w.box for w in words if w.box is not None]
            union = (
                BoundingBox(
                    x_min=min(b.x_min for b in boxes),
                    y_min=min(b.y_min for b in boxes),
                    x_max=max(b.x_max for b in boxes),
                    y_max=max(b.y_max for b in boxes),
                )
                if boxes
                else None
            )
            mean = sum(w.confidence.value for w in words) / len(words)
            out.append(
                TextRegion(
                    text=" ".join(w.text for w in words),
                    confidence=Confidence(value=mean),
                    box=union,
                    line_index=idx,
                    level="line",
                )
            )
        return out

    @property
    def text(self) -> str:
        lines = self.lines
        if lines and all(g.line_index is not None for g in self.regions):
            return "\n".join(line.text for line in lines)
        return " ".join(g.text for g in self.regions)


class Face(Detection):
    """A detected face: a box plus optional landmarks.

    Detection only; no identity is recognized or inferred.

    Attributes:
        landmarks: Named ``(x, y)`` points. BlazeFace (default): ``right_eye``,
            ``left_eye``, ``nose_tip``, ``mouth_center``, ``right_ear_tragion``,
            ``left_ear_tragion``. YuNet: ``right_eye``, ``left_eye``, ``nose``,
            ``mouth_right``, ``mouth_left``. "Right" is the person's right, which
            is the viewer's left.
    """

    landmarks: dict[str, Point] | None = None


class FaceResult(Result):
    """Face-detection result."""

    task: Task = Task.FACE
    faces: list[Face] = Field(default_factory=list)
    _items_field: ClassVar[str | None] = "faces"

    def annotate(
        self,
        image: Any,
        *,
        show_labels: bool = True,
        show_confidence: bool = True,
        output_path: Any = None,
        **options: Any,
    ) -> Any:
        """Draw `self.faces` on `image` and return the annotated image."""
        from perceptos.viz import render_faces

        return render_faces(
            image,
            self,
            show_labels=show_labels,
            show_confidence=show_confidence,
            output_path=output_path,
            **options,
        )


class ModerationLabel(BaseModel):
    """A single content-moderation category and its score."""

    model_config = ConfigDict(frozen=True)

    category: str
    confidence: Confidence
    flagged: bool


class ModerationResult(Result):
    """Content-moderation result."""

    task: Task = Task.MODERATE
    labels: list[ModerationLabel] = Field(default_factory=list)
    #: Moderation is beta: thresholds may change after calibration; don't rely on it alone.
    beta: bool = True
    #: Whether the flag thresholds came from a calibration run (``moderation.yaml``).
    thresholds_calibrated: bool | None = None
    _items_field: ClassVar[str | None] = "labels"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def flagged(self) -> bool:
        """True if any label is flagged (serialized as a top-level ``flagged``)."""
        return any(label.flagged for label in self.labels)

    @property
    def is_flagged(self) -> bool:
        return self.flagged


def detections_to_coco(
    images: Iterable[tuple[int, str | None, int | None, int | None, list[Detection]]],
    *,
    category_ids: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a COCO detection dict from ``(image_id, file_name, width, height, detections)``."""
    entries = list(images)
    if category_ids is None:
        labels = sorted({d.label for _, _, _, _, dets in entries for d in dets})
        category_ids = {name: i for i, name in enumerate(labels, start=1)}
    coco_images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    next_id = 1
    for image_id, file_name, width, height, dets in entries:
        record: dict[str, Any] = {"id": image_id}
        if file_name is not None:
            record["file_name"] = file_name
        if width is not None:
            record["width"] = width
        if height is not None:
            record["height"] = height
        coco_images.append(record)
        for d in dets:
            if d.label not in category_ids:
                continue
            w = d.box.x_max - d.box.x_min
            h = d.box.y_max - d.box.y_min
            annotations.append(
                {
                    "id": next_id,
                    "image_id": image_id,
                    "category_id": category_ids[d.label],
                    "bbox": [d.box.x_min, d.box.y_min, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    "score": d.confidence.value,
                }
            )
            next_id += 1
    return {
        "images": coco_images,
        "annotations": annotations,
        "categories": [{"id": cid, "name": name} for name, cid in category_ids.items()],
    }


T = TypeVar("T")


@dataclass(frozen=True)
class BatchItem(Generic[T]):
    """Outcome for one input of a ``*_batch`` call: a result or an error, never both.

    Attributes:
        index: Position of the input in the submitted list.
        source: Short description of the input (path, ``"<bytes>"``, ...).
        result: The result, when the item succeeded.
        error: The `PerceptosError` that stopped this item (quota, validation, backend...).
    """

    index: int
    source: str
    result: T | None = None
    error: PerceptosError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def unwrap(self) -> T:
        """Return the result, or raise this item's error."""
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


class FrameResult(BaseModel):
    """Detections for one frame of a stream, with its position in the source."""

    model_config = ConfigDict(frozen=True)

    frame_index: int
    timestamp_s: float
    result: DetectionResult


class Segment(Detection):
    """A detected instance with its outline.

    Attributes:
        polygon: The instance mask's contour as ``(x, y)`` pixel points.
        pixel_share: Fraction of the image's pixels covered by the mask.
    """

    polygon: list[Point] = Field(default_factory=list)
    pixel_share: float | None = None


class SegmentationResult(Result):
    """Instance-segmentation result."""

    task: Task = Task.SEGMENT
    segments: list[Segment] = Field(default_factory=list)
    _items_field: ClassVar[str | None] = "segments"


COCO_KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


class Keypoint(BaseModel):
    """One body landmark in pixel coordinates."""

    model_config = ConfigDict(frozen=True)

    name: str
    x: float
    y: float
    confidence: Confidence


class PoseInfo(BaseModel):
    """How a person's pose was found.

    Attributes:
        mean_confidence: Mean keypoint confidence (visibility).
        source: The input the pose model saw: ``"square_crop"`` or ``"tight_crop"`` around
            the person box, ``"whole_image"`` (no person detector), or ``"model"`` (a
            multi-person pose model such as YOLO-pose).
    """

    model_config = ConfigDict(frozen=True)

    mean_confidence: float
    source: Literal["square_crop", "tight_crop", "whole_image", "model"]


class Pose(Detection):
    """A detected person, with body keypoints when the pose model found them.

    Every detected person is returned. When no pose was found, ``pose`` is null,
    ``keypoints`` is empty and ``reason`` says why (see `POSE_REASONS`).
    """

    keypoints: list[Keypoint] = Field(default_factory=list)
    pose: PoseInfo | None = None
    reason: str | None = None


#: Why a detected person has ``pose: null``.
POSE_REASONS: dict[str, str] = {
    "not_found": "the pose model found no body in the person's crop; common for people "
    "facing away, far off, small, or heavily occluded",
    "too_small": "the person's box is under 8 px on a side",
}


class PoseResult(Result):
    """Pose-estimation result.

    Attributes:
        keypoint_schema: ``"mediapipe-33"`` (default model) or ``"coco-17"``.
    """

    task: Task = Task.POSE
    poses: list[Pose] = Field(default_factory=list)
    keypoint_schema: str | None = None
    _items_field: ClassVar[str | None] = "poses"


MEDIAPIPE_POSE_KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)


class DepthMap(BaseModel):
    """A depth map encoded as a base64 PNG.

    Attributes:
        width, height: Size of the encoded map (model resolution, not the input's).
        encoding: ``"png16"`` (16-bit grayscale) or ``"png8"``.
        data: Base64 PNG. Pixel values map linearly from `min` (0) to `max` (65535
            or 255).
        min, max: The raw model output range the PNG was scaled from.
        unit: ``"relative"``: inverse relative depth, larger is nearer.
    """

    model_config = ConfigDict(frozen=True)

    width: int
    height: int
    encoding: Literal["png16", "png8"]
    data: str
    min: float
    max: float
    unit: Literal["relative"] = "relative"


class DepthStats(BaseModel):
    """Summary of a depth map (``output: "stats"``)."""

    model_config = ConfigDict(frozen=True)

    width: int
    height: int
    min: float
    max: float
    mean: float
    median: float
    unit: Literal["relative"] = "relative"


class DepthResult(Result):
    """Monocular depth result: a map (`depth`) or a summary (`stats`)."""

    task: Task = Task.DEPTH
    depth: DepthMap | None = None
    stats: DepthStats | None = None
