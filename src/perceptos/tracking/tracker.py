"""Multi-object tracking by detection, after ByteTrack (Zhang et al., ECCV 2022).

Written from the paper's algorithm; see ``docs/tracking.md`` for the exact rules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from perceptos.foundation.errors import ValidationError
from perceptos.foundation.schemas import Detection
from perceptos.tracking._rounding import round_ms
from perceptos.tracking.assignment import assign
from perceptos.tracking.kalman import KalmanBoxFilter

STATE_VERSION = 1
#: Slack when comparing times, so 0.1 + 0.2 style sums don't end a track early.
TIME_EPSILON = 1e-9


class TrackedDetection(Detection):
    """A `Detection` that belongs to a confirmed track.

    Attributes:
        track_id: 1, 2, 3, ... in the order tracks were confirmed.
        age_s: Seconds since the track's first detection.
        hits: Detections matched to the track so far, the first one included.
    """

    track_id: int
    age_s: float
    hits: int


@dataclass(slots=True)
class _Track:
    label: str
    filter: KalmanBoxFilter
    first_t: float
    last_t: float
    hits: int = 1
    track_id: int | None = None
    lost: bool = False


def _usable(detection: Detection) -> bool:
    """Whether the box is finite and has a positive width and height."""
    box = detection.box
    return (
        all(math.isfinite(v) for v in (box.x_min, box.y_min, box.x_max, box.y_max))
        and box.x_max > box.x_min
        and box.y_max > box.y_min
    )


class ByteTracker:
    """Give detections stable track ids across the frames of one video.

    Args:
        track_thresh: Detections at or above this confidence are matched first and
            can start tracks.
        low_thresh: Detections from here up to `track_thresh` can only continue a
            track that was seen in the previous frame. Lower ones are ignored, so
            run the detector with a confidence threshold of about this value.
        match_thresh: Largest cost (1 - IoU) for matching a high detection.
        second_match_thresh: Largest cost for matching a low detection.
        new_track_thresh: Confidence an unmatched detection needs to start a track.
        max_lost_s: Seconds a track may stay unmatched before it is removed.
        min_hits: Consecutive detections, the first one included, before a track is
            confirmed and gets its public id.
        per_label: Match only detections with the track's label.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        second_match_thresh: float = 0.5,
        new_track_thresh: float = 0.6,
        max_lost_s: float = 1.0,
        min_hits: int = 2,
        per_label: bool = True,
    ) -> None:
        if not 0.0 <= low_thresh <= track_thresh <= 1.0:
            raise ValidationError("thresholds must satisfy 0 <= low_thresh <= track_thresh <= 1")
        for name, value in (
            ("match_thresh", match_thresh),
            ("second_match_thresh", second_match_thresh),
            ("new_track_thresh", new_track_thresh),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValidationError(f"{name} must be in [0, 1], got {value!r}")
        if not (math.isfinite(max_lost_s) and max_lost_s >= 0):
            raise ValidationError("max_lost_s must be a number >= 0")
        if min_hits < 1:
            raise ValidationError("min_hits must be >= 1")
        self.track_thresh = track_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.second_match_thresh = second_match_thresh
        self.new_track_thresh = new_track_thresh
        self.max_lost_s = max_lost_s
        self.min_hits = min_hits
        self.per_label = per_label
        self._tracks: list[_Track] = []
        self._last_t: float | None = None
        self._next_id = 1

    def update(self, detections: Sequence[Detection], t: float) -> list[TrackedDetection]:
        """Process one frame.

        Args:
            detections: The frame's detections, with pixel boxes.
            t: The frame's time in seconds. Frames may be any time apart, but `t`
                must not go backwards.

        Returns:
            The detections that belong to a confirmed track, in input order.

        Raises:
            ValidationError: if `t` is not finite or is before the previous frame.
        """
        t = float(t)
        if not math.isfinite(t):
            raise ValidationError(f"frame time must be finite, got {t!r}")
        if self._last_t is not None and t < self._last_t:
            raise ValidationError(f"frame time went backwards: {t} after {self._last_t}")
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t

        self._tracks = [k for k in self._tracks if not (k.lost and self._expired(k, t))]
        for track in self._tracks:
            if track.lost:
                track.filter.hold_shape()
            track.filter.predict(dt)

        usable = [i for i, d in enumerate(detections) if _usable(d)]
        high = [i for i in usable if detections[i].confidence.value >= self.track_thresh]
        low = [
            i for i in usable if self.low_thresh <= detections[i].confidence.value < self.track_thresh
        ]
        confirmed = [k for k in self._tracks if k.track_id is not None]
        unconfirmed = [k for k in self._tracks if k.track_id is None]
        matched: dict[int, _Track] = {}

        rest, high = self._match(confirmed, high, detections, self.match_thresh, t, matched)
        rest, _ = self._match(
            [k for k in rest if not k.lost],
            low, detections, self.second_match_thresh, t, matched,
        )  # fmt: skip
        for track in rest:
            track.lost = True
        missed, high = self._match(unconfirmed, high, detections, self.match_thresh, t, matched)
        dropped = {id(k) for k in missed}
        self._tracks = [
            k for k in self._tracks
            if id(k) not in dropped and not (k.lost and self._expired(k, t))
        ]  # fmt: skip
        for i in high:
            if detections[i].confidence.value >= self.new_track_thresh:
                track = _Track(detections[i].label, KalmanBoxFilter(detections[i].box), t, t)
                self._tracks.append(track)
                matched[i] = track
        for track in self._tracks:
            if track.track_id is None and track.hits >= self.min_hits:
                track.track_id = self._next_id
                self._next_id += 1
        tracked: list[TrackedDetection] = []
        for i, track in sorted(matched.items(), key=lambda item: item[0]):
            if track.track_id is None:
                continue
            tracked.append(
                TrackedDetection(
                    label=detections[i].label,
                    confidence=detections[i].confidence,
                    box=detections[i].box,
                    track_id=track.track_id,
                    age_s=round_ms(t - track.first_t),
                    hits=track.hits,
                )
            )
        return tracked

    def _expired(self, track: _Track, t: float) -> bool:
        return t - track.last_t > self.max_lost_s + TIME_EPSILON

    def _match(
        self,
        tracks: list[_Track],
        candidates: list[int],
        detections: Sequence[Detection],
        gate: float,
        t: float,
        matched: dict[int, _Track],
    ) -> tuple[list[_Track], list[int]]:
        """Match `tracks` to the detections at `candidates` and update the matched tracks.

        Returns:
            The tracks and the detection indices left over.
        """
        if not tracks or not candidates:
            return tracks, candidates
        overlap = _iou(
            np.array([k.filter.xyxy for k in tracks], dtype=np.float64),
            np.array(
                [
                    (b.x_min, b.y_min, b.x_max, b.y_max)
                    for b in (detections[i].box for i in candidates)
                ],
                dtype=np.float64,
            ),
        )
        allowed = overlap > 0.0
        if self.per_label:
            allowed &= np.array(
                [[k.label == detections[i].label for i in candidates] for k in tracks], dtype=np.bool_
            )
        pairs = assign(1.0 - overlap, gate, allowed)
        for row, col in pairs:
            track, detection = tracks[row], detections[candidates[col]]
            track.filter.update(detection.box)
            track.label = detection.label
            track.last_t = t
            track.hits += 1
            track.lost = False
            matched[candidates[col]] = track
        used_rows = {row for row, _ in pairs}
        used_cols = {col for _, col in pairs}
        return (
            [k for row, k in enumerate(tracks) if row not in used_rows],
            [i for col, i in enumerate(candidates) if col not in used_cols],
        )

    def reset(self) -> None:
        """Forget every track and restart ids at 1, for a new video."""
        self._tracks = []
        self._last_t = None
        self._next_id = 1

    def state_dict(self) -> dict[str, Any]:
        """The settings and every live track as JSON-ready data (see `from_state`)."""
        return {
            "version": STATE_VERSION,
            "params": {
                "track_thresh": self.track_thresh,
                "low_thresh": self.low_thresh,
                "match_thresh": self.match_thresh,
                "second_match_thresh": self.second_match_thresh,
                "new_track_thresh": self.new_track_thresh,
                "max_lost_s": self.max_lost_s,
                "min_hits": self.min_hits,
                "per_label": self.per_label,
            },
            "last_t": self._last_t,
            "next_id": self._next_id,
            "tracks": [
                {
                    "label": k.label,
                    "filter": k.filter.state_dict(),
                    "first_t": k.first_t,
                    "last_t": k.last_t,
                    "hits": k.hits,
                    "track_id": k.track_id,
                    "lost": k.lost,
                }
                for k in self._tracks
            ],
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> ByteTracker:
        """Rebuild a tracker from `state_dict`; it continues exactly where that one was.

        Raises:
            ValidationError: if `state` is from another version or is malformed.
        """
        if state.get("version") != STATE_VERSION:
            raise ValidationError(f"unsupported tracker state version {state.get('version')!r}")
        try:
            tracker = cls(**state["params"])
            tracker._last_t = state["last_t"]
            tracker._next_id = state["next_id"]
            tracker._tracks = [
                _Track(**{**k, "filter": KalmanBoxFilter.from_state(k["filter"])})
                for k in state["tracks"]
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"malformed tracker state: {exc!r}") from exc
        return tracker


def _iou(a: Any, b: Any) -> Any:
    """IoU of every xyxy box in `a` with every one in `b`. All areas are positive."""
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(right - left, 0.0) * np.maximum(bottom - top, 0.0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)
