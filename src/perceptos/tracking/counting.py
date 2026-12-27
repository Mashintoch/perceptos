"""Count tracks that cross lines and enter zones; rules in ``docs/tracking.md``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from perceptos.foundation.errors import ValidationError
from perceptos.foundation.schemas import Point
from perceptos.tracking._rounding import round_ms
from perceptos.tracking.tracker import TrackedDetection

Anchor = Literal["bottom_center", "center"]

STATE_VERSION = 1
#: Pixels a point must be past a line before it counts as being on that side.
MIN_PAST_LINE_PX = 2.0


def _check_points(points: Sequence[Point], normalized: bool, what: str) -> None:
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValidationError(f"{what} has a point that is not finite")
        if normalized and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValidationError(
                f"{what} has a point outside 0-1; pass normalized=False for pixel coordinates"
            )


@dataclass(frozen=True)
class Line:
    """A counting line from `p1` to `p2`.

    Looking from `p1` to `p2` on the screen, crossing from left to right is ``in``.

    Args:
        id: Name used in events and the summary.
        p1, p2: End points, as fractions of the frame size or in pixels.
        normalized: True if the points are fractions (0 to 1), False for pixels.
    """

    id: str
    p1: Point
    p2: Point
    normalized: bool = True

    def __post_init__(self) -> None:
        _check_points((self.p1, self.p2), self.normalized, f"line {self.id!r}")
        if tuple(self.p1) == tuple(self.p2):
            raise ValidationError(f"line {self.id!r} has zero length")


@dataclass(frozen=True)
class Zone:
    """A polygon area. The last point connects back to the first.

    Args:
        id: Name used in events and the summary.
        polygon: Three or more points, as fractions of the frame size or in pixels.
        normalized: True if the points are fractions (0 to 1), False for pixels.
    """

    id: str
    polygon: Sequence[Point]
    normalized: bool = True

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValidationError(f"zone {self.id!r} needs at least 3 points")
        _check_points(self.polygon, self.normalized, f"zone {self.id!r}")


def _pixels(point: Point, normalized: bool, frame_size: tuple[int, int]) -> Point:
    if normalized:
        return point[0] * frame_size[0], point[1] * frame_size[1]
    return point


def _anchor_point(detection: TrackedDetection, anchor: Anchor) -> Point:
    box = detection.box
    x = (box.x_min + box.x_max) / 2.0
    return (x, box.y_max) if anchor == "bottom_center" else (x, (box.y_min + box.y_max) / 2.0)


def _check_setup(ids: Sequence[str], anchor: str) -> None:
    if len(set(ids)) != len(ids):
        raise ValidationError("line and zone ids must be unique within a counter")
    if anchor not in ("bottom_center", "center"):
        raise ValidationError(f"anchor must be 'bottom_center' or 'center', got {anchor!r}")


def _check_state(state: Mapping[str, Any], kind: str, ids: Sequence[str]) -> None:
    if state.get("version") != STATE_VERSION or state.get("kind") != kind:
        raise ValidationError(f"not a version {STATE_VERSION} {kind} state")
    if state.get("ids") != list(ids):
        raise ValidationError(f"the {kind} state is for {state.get('ids')!r}, not {list(ids)!r}")


@dataclass(slots=True)
class _LineTrack:
    """The last point of a track that was clearly on one side of a line."""

    x: float
    y: float
    counted: list[str] = field(default_factory=list)


class LineCounter:
    """Count tracks crossing lines, once per track and direction.

    Args:
        lines: The lines to watch.
        anchor: The point of the box that must cross: ``"bottom_center"`` (where a
            person or vehicle touches the ground) or ``"center"``.
    """

    def __init__(self, lines: Sequence[Line], *, anchor: Anchor = "bottom_center") -> None:
        self.lines = list(lines)
        self.anchor = anchor
        _check_setup([line.id for line in self.lines], anchor)
        self._tracks: list[dict[int, _LineTrack]] = [{} for _ in self.lines]

    def update(
        self, tracked: Sequence[TrackedDetection], t: float, frame_size: tuple[int, int]
    ) -> list[dict[str, Any]]:
        """Process one frame of `ByteTracker.update` output.

        Args:
            t: The frame's time in seconds, copied into the events.
            frame_size: ``(width, height)`` in pixels.

        Returns:
            ``{"type": "line_cross", "id", "track_id", "t", "direction"}`` per counted
            crossing, where ``direction`` is ``"in"`` or ``"out"``.
        """
        events: list[dict[str, Any]] = []
        for detection in tracked:
            x, y = _anchor_point(detection, self.anchor)
            for line, tracks in zip(self.lines, self._tracks, strict=True):
                direction = self._step(line, tracks, detection.track_id, x, y, frame_size)
                if direction is not None:
                    events.append(
                        {
                            "type": "line_cross",
                            "id": line.id,
                            "track_id": detection.track_id,
                            "t": float(t),
                            "direction": direction,
                        }
                    )
        return events

    @staticmethod
    def _step(
        line: Line,
        tracks: dict[int, _LineTrack],
        track_id: int,
        x: float,
        y: float,
        frame_size: tuple[int, int],
    ) -> str | None:
        """Move one track relative to one line; return the direction if it counts."""
        x1, y1 = _pixels(line.p1, line.normalized, frame_size)
        x2, y2 = _pixels(line.p2, line.normalized, frame_size)
        dx, dy = x2 - x1, y2 - y1
        length = math.sqrt(dx * dx + dy * dy)
        if length == 0.0:
            return None
        # Signed distance to the line in pixels; y points down, so right of p1->p2 is positive.
        now = (dx * (y - y1) - dy * (x - x1)) / length
        if abs(now) < MIN_PAST_LINE_PX:
            return None
        known = tracks.get(track_id)
        if known is None:
            tracks[track_id] = _LineTrack(x, y)
            return None
        before = (dx * (known.y - y1) - dy * (known.x - x1)) / length
        old_x, old_y = known.x, known.y
        known.x, known.y = x, y
        if (before < 0.0) == (now < 0.0):
            return None
        # Where the straight path from the old point to the new one meets the line (0 = p1, 1 = p2).
        part = before / (before - now)
        hit_x = old_x + part * (x - old_x)
        hit_y = old_y + part * (y - old_y)
        along = ((hit_x - x1) * dx + (hit_y - y1) * dy) / (length * length)
        direction = "in" if now > 0.0 else "out"
        if not 0.0 <= along <= 1.0 or direction in known.counted:
            return None
        known.counted.append(direction)
        return direction

    def summary(self) -> dict[str, Any]:
        """``{"lines": [{"id", "in", "out"}]}``, in the order the lines were given."""
        return {
            "lines": [
                {
                    "id": line.id,
                    "in": sum("in" in k.counted for k in tracks.values()),
                    "out": sum("out" in k.counted for k in tracks.values()),
                }
                for line, tracks in zip(self.lines, self._tracks, strict=True)
            ]
        }

    def state_dict(self) -> dict[str, Any]:
        """The counts and positions as JSON-ready data (see `load_state`)."""
        return {
            "version": STATE_VERSION,
            "kind": "line_counter",
            "ids": [line.id for line in self.lines],
            "tracks": [
                [[i, k.x, k.y, list(k.counted)] for i, k in tracks.items()] for tracks in self._tracks
            ],
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Continue from the `state_dict` of a counter built with the same lines.

        Raises:
            ValidationError: if `state` belongs to other lines or another version.
        """
        _check_state(state, "line_counter", [line.id for line in self.lines])
        self._tracks = [
            {i: _LineTrack(x, y, list(counted)) for i, x, y, counted in tracks}
            for tracks in state["tracks"]
        ]


def _inside(x: float, y: float, polygon: Sequence[Point]) -> bool:
    """Even-odd rule: count the edges crossed by a ray from the point to the right."""
    inside = False
    ax, ay = polygon[-1]
    for bx, by in polygon:
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            inside = not inside
        ax, ay = bx, by
    return inside


@dataclass(slots=True)
class _ZoneTrack:
    """One track's visits to one zone. `entered` is None while it is outside."""

    entered: float | None
    seen: float
    dwell: float = 0.0

    def total(self) -> float:
        return self.dwell + (self.seen - self.entered if self.entered is not None else 0.0)


class ZoneCounter:
    """Count tracks in zones and how long they stay.

    Args:
        zones: The zones to watch. They may overlap.
        anchor: The point of the box that must be inside: ``"bottom_center"`` or ``"center"``.
    """

    def __init__(self, zones: Sequence[Zone], *, anchor: Anchor = "bottom_center") -> None:
        self.zones = list(zones)
        self.anchor = anchor
        _check_setup([zone.id for zone in self.zones], anchor)
        self._tracks: list[dict[int, _ZoneTrack]] = [{} for _ in self.zones]
        self._last_t: float | None = None

    def update(
        self, tracked: Sequence[TrackedDetection], t: float, frame_size: tuple[int, int]
    ) -> list[dict[str, Any]]:
        """Process one frame of `ByteTracker.update` output.

        A track first seen inside a zone enters it at that moment. A track that
        disappears causes no event: its visit ends at the last time it was seen,
        unless it comes back.

        Args:
            t: The frame's time in seconds.
            frame_size: ``(width, height)`` in pixels.

        Returns:
            ``{"type": "zone_enter" | "zone_exit", "id", "track_id", "t"}`` per event.
        """
        t = float(t)
        self._last_t = t
        polygons = [[_pixels(p, z.normalized, frame_size) for p in z.polygon] for z in self.zones]
        events: list[dict[str, Any]] = []
        for detection in tracked:
            x, y = _anchor_point(detection, self.anchor)
            for zone, polygon, tracks in zip(self.zones, polygons, self._tracks, strict=True):
                visit = tracks.get(detection.track_id)
                was_inside = visit is not None and visit.entered is not None
                is_inside = _inside(x, y, polygon)
                if is_inside and visit is None:
                    tracks[detection.track_id] = _ZoneTrack(entered=t, seen=t)
                elif visit is not None:
                    if is_inside and visit.entered is None:
                        visit.entered = t
                    elif not is_inside and visit.entered is not None:
                        visit.dwell += t - visit.entered
                        visit.entered = None
                    visit.seen = t
                if is_inside != was_inside:
                    events.append(
                        {
                            "type": "zone_enter" if is_inside else "zone_exit",
                            "id": zone.id,
                            "track_id": detection.track_id,
                            "t": t,
                        }
                    )
        return events

    def summary(self) -> dict[str, Any]:
        """Totals per zone, in the order the zones were given.

        Each has ``id``, ``unique_tracks`` (tracks that entered), ``inside_now`` (tracks
        inside in the latest frame), ``mean_dwell_s`` and ``dwell_s`` (seconds inside per
        track, keyed by the track id as a string).
        """
        zones = []
        for zone, tracks in zip(self.zones, self._tracks, strict=True):
            totals = {i: tracks[i].total() for i in sorted(tracks)}
            whole = 0.0
            for total in totals.values():  # not sum(): from Python 3.12 it rounds differently
                whole += total
            zones.append(
                {
                    "id": zone.id,
                    "unique_tracks": len(tracks),
                    "inside_now": sum(
                        k.entered is not None and k.seen == self._last_t for k in tracks.values()
                    ),
                    "mean_dwell_s": round_ms(whole / len(totals)) if totals else 0.0,
                    "dwell_s": {str(i): round_ms(total) for i, total in totals.items()},
                }
            )
        return {"zones": zones}

    def state_dict(self) -> dict[str, Any]:
        """The visits as JSON-ready data (see `load_state`)."""
        return {
            "version": STATE_VERSION,
            "kind": "zone_counter",
            "ids": [zone.id for zone in self.zones],
            "last_t": self._last_t,
            "tracks": [
                [[i, k.entered, k.seen, k.dwell] for i, k in tracks.items()] for tracks in self._tracks
            ],
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Continue from the `state_dict` of a counter built with the same zones.

        Raises:
            ValidationError: if `state` belongs to other zones or another version.
        """
        _check_state(state, "zone_counter", [zone.id for zone in self.zones])
        self._last_t = state["last_t"]
        self._tracks = [
            {i: _ZoneTrack(entered, seen, dwell) for i, entered, seen, dwell in tracks}
            for tracks in state["tracks"]
        ]
