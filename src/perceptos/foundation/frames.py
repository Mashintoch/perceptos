"""Frame iteration over video files and cameras (extra: ``perceptos[video]``)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from perceptos.foundation.errors import ValidationError, VisualizationUnavailableError


def _default_capture(source: str | int) -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise VisualizationUnavailableError(
            "video streaming needs OpenCV: pip install 'perceptos[video]'"
        ) from exc
    return cv2.VideoCapture(source)


def iter_frames(
    source: str | int | Path,
    *,
    every_n_frames: int = 1,
    max_frames: int | None = None,
    capture_factory: Callable[[str | int], Any] | None = None,
) -> Iterator[tuple[int, float, Any]]:
    """Yield ``(frame_index, timestamp_seconds, rgb_array)`` for sampled frames.

    The capture is released when the generator finishes or is closed.

    Args:
        source: A video file path, or an ``int`` camera index (webcam).
        every_n_frames: Yield one frame out of every N read (1 = all). Skipped
            frames are still decoded, since video codecs require it.
        max_frames: Stop after yielding this many frames (a webcam never ends
            on its own).
        capture_factory: Builds a ``cv2.VideoCapture``-like object (for tests).

    Raises:
        ValidationError: if the source cannot be opened or `every_n_frames` < 1.
        VisualizationUnavailableError: if OpenCV is not installed.
    """
    if every_n_frames < 1:
        raise ValidationError("every_n_frames must be >= 1")
    target: str | int = source if isinstance(source, int) else str(source)
    capture = (capture_factory or _default_capture)(target)
    if not capture.isOpened():
        capture.release()
        raise ValidationError(f"cannot open video source {source!r}")
    try:
        fps = float(capture.get(5)) or 0.0  # cv2.CAP_PROP_FPS
        started = time.monotonic()
        yielded = 0
        index = -1
        while max_frames is None or yielded < max_frames:
            ok, bgr = capture.read()
            if not ok:
                return
            index += 1
            if index % every_n_frames:
                continue
            if isinstance(source, int) or fps <= 0:
                stamp = time.monotonic() - started
            else:
                stamp = index / fps
            yield index, stamp, bgr[..., ::-1]
            yielded += 1
    finally:
        capture.release()


#: Frame rates outside (0, MAX_FPS] are treated as wrong metadata.
MAX_FPS = 240.0
#: Assumed only to give frames a time when a file has neither timestamps nor a frame rate.
_FALLBACK_FPS = 30.0
#: Containers round timestamps, often to 1 ms, so a frame this close to a boundary is on it.
_TIME_SLACK_S = 0.001


@dataclass(frozen=True, eq=False)
class VideoFrame:
    """One decoded frame.

    Attributes:
        index: Position in the source, from 0, counting skipped frames too.
        t: Time in seconds. Never decreases from one frame to the next.
        bgr: ``(height, width, 3)`` uint8 pixels in OpenCV's channel order. Use
            ``bgr[..., ::-1]`` for RGB.
        sampled: False for the in-between frames that ``every_frame=True`` adds.
    """

    index: int
    t: float
    bgr: Any
    sampled: bool


@dataclass(frozen=True)
class VideoInfo:
    """Basic facts about a video file.

    Attributes:
        width, height: Frame size in pixels, after any rotation stored in the file.
        fps: Average frames per second, in (0, 240].
        frame_count: Number of frames.
        duration_s: Length in seconds.
        codec: Four-character code reported by OpenCV, e.g. ``"h264"``; "" if unknown.
    """

    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    codec: str


def _open_file(path: str | Path, threads: int | None) -> Any:
    """Open a local video file. Never opens a URL, which would skip the SSRF checks."""
    if threads is not None and threads < 1:
        raise ValidationError("threads must be >= 1")
    if not Path(path).is_file():
        raise ValidationError(f"video file not found: {path}")
    if threads is None:
        capture = _default_capture(str(path))
    else:
        capture = _capture_with_threads(str(path), threads)
    if not capture.isOpened():
        capture.release()
        raise ValidationError(f"cannot open video file {path}")
    return capture


def _capture_with_threads(path: str, threads: int) -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise VisualizationUnavailableError(
            "video decoding needs OpenCV: pip install 'perceptos[video]'"
        ) from exc
    # Per capture, unlike OPENCV_FFMPEG_CAPTURE_OPTIONS=threads;N, which OpenCV 5 ignores
    # and which would affect every other capture in the process.
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])


def _stream_fps(capture: Any) -> float | None:
    """The frame rate the file reports, or None if it is missing or implausible."""
    fps = float(capture.get(5))  # cv2.CAP_PROP_FPS
    return fps if 0.0 < fps <= MAX_FPS else None


def _frame_time(capture: Any, index: int, fps: float | None, previous: float) -> float:
    """Time of the frame just grabbed: its timestamp, or ``index / fps`` without one."""
    stamp = float(capture.get(0)) / 1000.0  # cv2.CAP_PROP_POS_MSEC
    if index > 0 and not 0.0 < stamp < math.inf:
        stamp = index / (fps or _FALLBACK_FPS)
    elif index == 0 and not 0.0 <= stamp < math.inf:
        stamp = 0.0
    return max(stamp, previous)


def sample_frames(
    path: str | Path,
    *,
    fps: float | None = None,
    every_n: int = 1,
    max_frames: int | None = None,
    max_decoded: int | None = None,
    every_frame: bool = False,
    threads: int | None = None,
) -> Iterator[VideoFrame]:
    """Yield frames of a local video file, sampled by time or by count.

    Unlike :func:`iter_frames`, this can sample at a rate in frames per second, uses
    the file's own timestamps (so variable frame rates work) and yields BGR frames.
    Frames that aren't yielded skip the conversion to pixels. The file is closed
    when the generator finishes or is closed.

    Args:
        path: A local file. URLs are refused; see
            :func:`perceptos.foundation.imaging.download_video_url`.
        fps: Sample the first frame at or after each multiple of ``1 / fps`` seconds.
            A video with fewer frames per second than this has every frame sampled.
        every_n: Sample one frame out of every N. Not together with `fps`.
        max_frames: Stop after this many sampled frames.
        max_decoded: Stop after reading this many frames from the file, sampled or
            not, whatever length the file claims to have.
        every_frame: Also yield the frames in between, with ``sampled=False``, for
            code that writes a complete video.
        threads: Decoder threads. None leaves the choice to OpenCV.

    Raises:
        ValidationError: if an argument is out of range, or the file is missing or
            cannot be opened.
        VisualizationUnavailableError: if OpenCV is not installed.
    """
    if fps is not None and not 0.0 < fps < math.inf:
        raise ValidationError("fps must be a number > 0")
    if every_n < 1:
        raise ValidationError("every_n must be >= 1")
    if fps is not None and every_n != 1:
        raise ValidationError("pass either fps or every_n, not both")
    for name, limit in (("max_frames", max_frames), ("max_decoded", max_decoded)):
        if limit is not None and limit < 1:
            raise ValidationError(f"{name} must be >= 1")
    # Not a generator itself, so bad arguments raise here rather than on the first frame.
    return _sample(path, fps, every_n, max_frames, max_decoded, every_frame, threads)


def _sample(
    path: str | Path,
    fps: float | None,
    every_n: int,
    max_frames: int | None,
    max_decoded: int | None,
    every_frame: bool,
    threads: int | None,
) -> Iterator[VideoFrame]:
    capture = _open_file(path, threads)
    try:
        source_fps = _stream_fps(capture)
        t = 0.0
        last_slot = -1  # number of the last 1/fps interval a frame was sampled in
        sampled = 0
        index = -1
        while max_decoded is None or index + 1 < max_decoded:
            if not capture.grab():
                return
            index += 1
            t = _frame_time(capture, index, source_fps, t)
            slot = index // every_n if fps is None else math.floor((t + _TIME_SLACK_S) * fps)
            due = slot > last_slot
            if not due and not every_frame:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                continue  # a damaged frame: the next good one takes its place
            if due:
                last_slot = slot
                sampled += 1
            yield VideoFrame(index=index, t=t, bgr=bgr, sampled=due)
            if due and sampled == max_frames:
                return
    finally:
        capture.release()


def probe_video(
    path: str | Path, *, threads: int | None = None, max_scan_frames: int = 200_000
) -> VideoInfo:
    """Read a local video file's size, frame rate, length and codec.

    Normally this only reads the header. When the header has no usable frame rate or
    frame count (common in WebM recorded by browsers), the whole file is decoded once to
    measure them.

    Args:
        path: A local file. URLs are refused.
        threads: Decoder threads. None leaves the choice to OpenCV.
        max_scan_frames: Give up measuring after this many frames.

    Raises:
        ValidationError: if the file is missing, cannot be opened, has no frames or no
            valid frame size or rate, or is too long to measure.
        VisualizationUnavailableError: if OpenCV is not installed.
    """
    capture = _open_file(path, threads)
    try:
        width, height = int(capture.get(3)), int(capture.get(4))
        if width <= 0 or height <= 0:
            raise ValidationError(f"video {path} has no valid frame size ({width}x{height})")
        fps = _stream_fps(capture)
        reported = float(capture.get(7))  # cv2.CAP_PROP_FRAME_COUNT
        count = int(reported) if 0.0 < reported < 1e12 else 0
        codec = _fourcc(capture.get(6))
        if fps is not None and count > 0:
            duration = count / fps
        else:
            fps, count, duration = _measure(capture, path, fps, max_scan_frames)
    finally:
        capture.release()
    return VideoInfo(width, height, fps, count, duration, codec)


def _measure(
    capture: Any, path: str | Path, fps: float | None, max_frames: int
) -> tuple[float, int, float]:
    """Count the frames and derive ``(fps, frame_count, duration_s)`` from their times."""
    count, first, last = 0, 0.0, 0.0
    while capture.grab():
        last = _frame_time(capture, count, fps, last)
        if count == 0:
            first = last
        count += 1
        if count > max_frames:
            raise ValidationError(f"video {path} has more than {max_frames} frames to measure")
    if count == 0:
        raise ValidationError(f"video {path} has no frames")
    if fps is None:
        fps = (count - 1) / (last - first) if last > first else 0.0
        if not 0.0 < fps <= MAX_FPS:
            raise ValidationError(f"video {path} has no valid frame rate")
    return fps, count, last - first + 1.0 / fps


def _fourcc(value: float) -> str:
    code = int(value) if math.isfinite(value) else 0
    text = "".join(chr((code >> shift) & 0xFF) for shift in (0, 8, 16, 24)).strip("\0 ")
    return text if text.isascii() and text.isprintable() else ""
