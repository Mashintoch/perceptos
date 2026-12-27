"""`detect_video` on backends without their own video support."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perceptos.foundation.errors import BackendUnavailableError, QuotaExceededError, ValidationError
from perceptos.foundation.imaging import load_rgb
from perceptos.foundation.schemas import (
    BoundingBox,
    Confidence,
    Detection,
    DetectionResult,
    FrameDetections,
    Image,
    Result,
    Task,
    Video,
    VideoDetectionResult,
)
from perceptos.tracking import TrackedDetection
from tests.conftest import FakeBackend
from tests.unit.test_tier3 import make_client

cv2 = pytest.importorskip("cv2")


class BlobBackend(FakeBackend):
    """Finds the red square, and always reports a weak box in the corner."""

    def __init__(self) -> None:
        super().__init__()
        self.options: list[dict[str, object]] = []

    def infer(self, task: Task, image: Image, **options: object) -> Result:
        self.options.append(options)
        pixels = np.asarray(load_rgb(image)).astype(int)
        rows, cols = np.nonzero(pixels[..., 0] - pixels[..., 2] > 100)
        found = [(0.9, cols.min(), rows.min(), cols.max() + 1, rows.max() + 1), (0.2, 0, 0, 8, 8)]
        return DetectionResult(
            backend=self.name,
            latency_ms=2.0,
            detections=[
                Detection(label="square", confidence=Confidence(value=c),
                          box=BoundingBox(x_min=a, y_min=b, x_max=x, y_max=y))
                for c, a, b, x, y in found
            ],
        )


class NativeVideoBackend(FakeBackend):
    supported_video_tasks = frozenset({Task.DETECT})

    def infer_video(self, task: Task, video: Video, **options: object) -> Result:
        return VideoDetectionResult(backend="native", latency_ms=1.0, frame_count=len(options))


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """2 s at 10 fps: a red square moving 6 px per frame."""
    path = tmp_path_factory.mktemp("clips") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (192, 96))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v video")
    for i in range(20):
        frame = np.zeros((96, 192, 3), dtype=np.uint8)
        frame[32:64, 16 + 6 * i : 48 + 6 * i] = (0, 0, 255)  # BGR
        writer.write(frame)
    writer.release()
    return path


def test_frames_run_through_the_image_backend(clip: Path) -> None:
    backend = BlobBackend()
    result = make_client(limit=1, backends=[backend]).detection.detect_video(
        clip, api_key="k", sample_every_n_frames=5, options={"conf": 0.1}
    )
    assert [f.frame_index for f in result.frames] == [0, 5, 10, 15]
    assert [f.timestamp_s for f in result.frames] == pytest.approx([0, 0.5, 1.0, 1.5], abs=1e-3)
    assert (result.frame_count, result.fps, result.latency_ms, result.backend) == (4, 10.0, 8.0, "fake")
    assert backend.options == [{"conf": 0.1}] * 4
    # RGB pixels at the right place: the square was found, and it moved.
    assert [f.detections[0].box.x_min for f in result.frames] == pytest.approx([16, 46, 76, 106], abs=3)
    assert "track_id" not in result.to_json()


def test_fps_and_tracking(clip: Path) -> None:
    client = make_client(backends=[BlobBackend()])
    result = client.detection.detect_video(clip.read_bytes(), api_key="k", fps=5, track=True)
    assert [f.frame_index for f in result.frames] == list(range(0, 20, 2))
    squares, corners = zip(*(f.detections for f in result.frames), strict=True)
    assert [getattr(d, "track_id", None) for d in squares] == [None] + [1] * 9
    assert not any(isinstance(d, TrackedDetection) for d in corners)  # weak: kept, not tracked
    wire = json.loads(result.to_json())["frames"][-1]["detections"]
    assert (wire[0]["track_id"], wire[0]["hits"], wire[0]["age_s"]) == (1, 10, 1.8)
    assert set(wire[1]) == {"label", "confidence", "box", "face_estimate"}


def test_native_video_is_still_preferred(clip: Path) -> None:
    client = make_client(backends=[BlobBackend(), NativeVideoBackend("native")])
    assert client.detection.detect_video(clip, api_key="k").backend == "native"
    assert client.detection.detect_video(clip, api_key="k").frame_count == 1  # only the sampling option
    assert client.detection.detect_video(clip, api_key="k", backend="fake").backend == "fake"
    assert client.detection.detect_video(clip, api_key="k", fps=1).backend == "fake"


def test_errors_and_temporary_files(clip: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    client = make_client(limit=1, backends=[BlobBackend()])
    calls: list[dict[str, Any]] = [
        {"video": b"not a video"},
        {"video": "missing.mp4"},
        {"video": clip, "fps": 2, "sample_every_n_frames": 2},
    ]
    for kwargs in calls:
        with pytest.raises(ValidationError):
            client.detection.detect_video(**kwargs, api_key="k")
    with pytest.raises(BackendUnavailableError):
        client.detection.detect_video(clip, api_key="k", backend="nope")
    client.detection.detect_video(clip.read_bytes(), api_key="k", fps=1)  # failures cost nothing
    assert os.listdir(tmp_path) == []
    with pytest.raises(QuotaExceededError):
        client.detection.detect_video(clip, api_key="k")


def test_the_wire_format_without_tracking_is_unchanged() -> None:
    plain = Detection(label="a", confidence=Confidence(value=0.5), box=BoundingBox(x_min=0, y_min=0, x_max=1, y_max=1))
    assert FrameDetections(frame_index=3, detections=[plain]).model_dump(mode="json") == {
        "frame_index": 3,
        "timestamp_s": None,
        "detections": [{"label": "a", "confidence": {"value": 0.5},
                        "box": {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0}, "face_estimate": None}],
    }
