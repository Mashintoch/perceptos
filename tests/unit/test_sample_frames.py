"""Time-based frame sampling and probing, on clips written here with OpenCV."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perceptos.foundation import frames
from perceptos.foundation.errors import ValidationError, VisualizationUnavailableError
from perceptos.foundation.frames import probe_video, sample_frames

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """3 s at 30 fps, 64x48; frame i is filled with the grey level 2 * i."""
    path = tmp_path_factory.mktemp("clips") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4v video")
    for i in range(90):
        writer.write(np.full((48, 64, 3), 2 * i, dtype=np.uint8))
    writer.release()
    return path


class FakeCapture:
    """A `cv2.VideoCapture` stand-in with chosen timestamps (ms) and header values."""

    def __init__(self, stamps: list[float], damaged: tuple[int, ...] = (), **header: float) -> None:
        self.stamps, self.damaged, self.index, self.released = stamps, damaged, -1, False
        self.header = {3: 64, 4: 48, 5: header.get("fps", 30.0), 6: header.get("codec", 0.0),
                       7: header.get("count", len(stamps))}
        self.header.update({3: header.get("width", 64)})
        self.retrieved: list[int] = []

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        return self.stamps[self.index] if prop == 0 else self.header[prop]

    def grab(self) -> bool:
        self.index += 1
        return self.index < len(self.stamps)

    def retrieve(self) -> tuple[bool, Any]:
        self.retrieved.append(self.index)
        return self.index not in self.damaged, np.zeros((48, 64, 3), dtype=np.uint8)

    def release(self) -> None:
        self.released = True


def _fake(monkeypatch: pytest.MonkeyPatch, capture: FakeCapture) -> FakeCapture:
    monkeypatch.setattr(frames, "_open_file", lambda path, threads: capture)
    return capture


@pytest.mark.parametrize(("fps", "step"), [(1, 30), (2, 15), (5, 6), (30, 1), (100, 1)])
def test_fps_sampling(clip: Path, fps: float, step: int) -> None:
    out = list(sample_frames(clip, fps=fps))
    assert [f.index for f in out] == list(range(0, 90, step))
    assert [f.t for f in out] == pytest.approx([i / 30 for i in range(0, 90, step)], abs=1e-3)
    assert all(f.sampled for f in out)
    for f in out:  # the right pixels, not only the right index
        assert f.bgr.shape == (48, 64, 3) and abs(float(f.bgr.mean()) - 2 * f.index) < 4


def test_every_n_and_max_frames(clip: Path) -> None:
    assert [f.index for f in sample_frames(clip, every_n=40)] == [0, 40, 80]
    assert [f.index for f in sample_frames(str(clip), every_n=10, max_frames=3)] == [0, 10, 20]
    assert len(list(sample_frames(clip))) == 90


def test_every_frame_keeps_the_order_and_marks_the_samples(clip: Path) -> None:
    out = list(sample_frames(clip, fps=5, every_frame=True))
    assert [f.index for f in out] == list(range(90))
    assert [f.index for f in out if f.sampled] == list(range(0, 90, 6))
    out = list(sample_frames(clip, fps=5, every_frame=True, max_frames=2))
    assert [f.index for f in out] == list(range(7))


def test_max_decoded_counts_skipped_frames_too(clip: Path) -> None:
    assert [f.index for f in sample_frames(clip, fps=2, max_decoded=31)] == [0, 15, 30]
    assert [f.index for f in sample_frames(clip, fps=2, max_decoded=30)] == [0, 15]
    assert len(list(sample_frames(clip, every_frame=True, every_n=50, max_decoded=10))) == 10


def test_threads_applies_to_this_capture(clip: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
    capture = frames._open_file(clip, 1)
    assert capture.get(cv2.CAP_PROP_N_THREADS) == 1
    capture.release()
    assert len(list(sample_frames(clip, fps=1, threads=1))) == 3
    assert probe_video(clip, threads=1) == probe_video(clip)


def test_variable_frame_rate_follows_the_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = _fake(monkeypatch, FakeCapture([0, 100, 499.6, 510, 1700, 1800, 2000]))
    out = list(sample_frames("v", fps=2))
    # 499.6 ms is on the 0.5 s boundary; one frame covers the skipped 1.0 and 1.5.
    assert [f.index for f in out] == [0, 2, 4, 6]
    assert capture.retrieved == [0, 2, 4, 6] and capture.released  # skipped frames are only grabbed


def test_missing_timestamps_use_the_frame_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, FakeCapture([0.0] * 21, fps=10))
    assert [(f.index, f.t) for f in sample_frames("v", fps=1)] == [(0, 0.0), (10, 1.0), (20, 2.0)]
    _fake(monkeypatch, FakeCapture([0, 100, 50, float("nan"), 400], fps=10))
    assert [f.t for f in sample_frames("v")] == pytest.approx([0, 0.1, 0.1, 0.3, 0.4])  # never backwards


def test_a_damaged_frame_is_replaced_by_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake(monkeypatch, FakeCapture([i * 100.0 for i in range(12)], damaged=(5,)))
    assert [f.index for f in sample_frames("v", fps=2)] == [0, 6, 10]


def test_closing_early_releases_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    capture = _fake(monkeypatch, FakeCapture([0, 100, 200]))
    stream = sample_frames("v")
    next(stream)
    stream.close()  # type: ignore[attr-defined]
    assert capture.released


def test_bad_arguments_and_files(clip: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for options in ({"fps": 0}, {"fps": float("nan")}, {"every_n": 0}, {"fps": 1, "every_n": 2},
                    {"max_frames": 0}, {"max_decoded": 0}):
        with pytest.raises(ValidationError):
            sample_frames(clip, **options)  # type: ignore[arg-type]
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    for path in ("http://cdn.test/v.mp4", tmp_path / "missing.mp4", broken):
        with pytest.raises(ValidationError):
            next(sample_frames(path))
        with pytest.raises(ValidationError):
            probe_video(path)
    with pytest.raises(ValidationError, match="threads"):
        probe_video(clip, threads=0)
    monkeypatch.setitem(sys.modules, "cv2", None)
    for threads in (None, 1):
        with pytest.raises(VisualizationUnavailableError):
            probe_video(clip, threads=threads)


def test_probe_reads_the_header(clip: Path) -> None:
    info = probe_video(clip)
    assert (info.width, info.height, info.fps, info.frame_count) == (64, 48, 30.0, 90)
    assert info.duration_s == pytest.approx(3.0) and len(info.codec) == 4


def test_probe_measures_what_the_header_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    stamps = [i * 40.0 for i in range(50)]  # 25 fps for 2 s
    # What browsers' WebM recordings report: a 1000 fps time base and no frame count.
    _fake(monkeypatch, FakeCapture(stamps, fps=1000, count=-1))
    info = probe_video("v")
    assert (info.frame_count, info.codec) == (50, "")
    assert (info.fps, info.duration_s) == pytest.approx((25.0, 2.0))
    _fake(monkeypatch, FakeCapture(stamps, fps=25, count=0))
    assert probe_video("v").duration_s == pytest.approx(2.0)
    for capture in (
        FakeCapture(stamps, width=0),
        FakeCapture([], fps=0, count=0),
        FakeCapture([0.0], fps=0, count=1),  # one frame has no rate
        FakeCapture([i * 1.0 for i in range(20)], fps=0),  # really 1000 fps
    ):
        _fake(monkeypatch, capture)
        with pytest.raises(ValidationError):
            probe_video("v")
        assert capture.released
    _fake(monkeypatch, FakeCapture(stamps, fps=0))
    with pytest.raises(ValidationError, match="more than 10 frames"):
        probe_video("v", max_scan_frames=10)
