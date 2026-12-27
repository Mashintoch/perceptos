"""Tracking: the filter, the solver, the tracker and the golden cases shared with ports."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perceptos.foundation.errors import ValidationError
from perceptos.foundation.schemas import BoundingBox, Confidence, Detection
from perceptos.tracking import ByteTracker, KalmanBoxFilter, Line, LineCounter, Zone, ZoneCounter
from perceptos.tracking.assignment import COST_SCALE, assign

FIXTURES = sorted((Path(__file__).parents[1] / "fixtures" / "tracking").glob("*.json"))
CASES = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in FIXTURES}


def box(cx: float, cy: float = 200, w: float = 40, h: float = 80) -> BoundingBox:
    return BoundingBox(x_min=cx - w / 2, y_min=cy - h / 2, x_max=cx + w / 2, y_max=cy + h / 2)


def det(cx: float, conf: float = 0.9, label: str = "person", **kw: float) -> Detection:
    return Detection(label=label, confidence=Confidence(value=conf), box=box(cx, **kw))


# Kalman filter


def test_kalman_predicts_a_constant_velocity_box_exactly() -> None:
    state = KalmanBoxFilter(box(100)).state_dict()
    state["vel"] = [2.0, -1.0, 0.0, 0.0]  # px per 1/30 s
    kf = KalmanBoxFilter.from_state(state)
    for _ in range(4):
        kf.predict(0.25)
    assert kf.mean[:4].tolist() == [100 + 60, 200 - 30, 0.5, 80]
    assert kf.xyxy == (140, 130, 180, 210)


def test_kalman_learns_the_velocity_at_irregular_times() -> None:
    kf, last = KalmanBoxFilter(box(0)), 0.0
    for t in np.cumsum([0.03, 0.1, 0.04, 0.2] * 15):
        kf.predict(float(t) - last)
        kf.update(box(90 * float(t)))
        last = float(t)
    assert kf.mean[4] == pytest.approx(3.0, rel=0.01)  # 90 px/s = 3 px per step
    kf.predict(0.5)
    assert kf.mean[0] == pytest.approx(90 * (last + 0.5), rel=0.01)


def test_kalman_equals_the_textbook_matrix_form() -> None:
    kf = KalmanBoxFilter(box(100))
    mean, cov = kf.mean, kf.covariance
    observe = np.eye(4, 8)
    for i, dt in enumerate([1 / 30, 0.2, 0.05, 0.5]):
        n, h = dt * 30, mean[3]
        move = np.eye(8) + np.diag([n] * 4, 4)
        std = np.array([h / 20, h / 20, 1e-2, h / 20, h / 160, h / 160, 1e-5, h / 160])
        mean, cov = move @ mean, move @ cov @ move.T + n * np.diag(std**2)
        kf.predict(dt)
        np.testing.assert_allclose(kf.mean, mean, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(kf.covariance, cov, rtol=1e-9, atol=1e-9)
        h = mean[3]
        total = observe @ cov @ observe.T + np.diag([h / 20, h / 20, 1e-1, h / 20]) ** 2
        projected, spread = kf.project()
        np.testing.assert_allclose(projected, mean[:4], rtol=1e-9)
        np.testing.assert_allclose(spread, total, rtol=1e-9)
        seen = box(110 + 9 * i, 205 - i, 42 + i, 81)
        measured = np.array([110 + 9 * i, 205 - i, (42 + i) / 81, 81])
        gain = cov @ observe.T @ np.linalg.inv(total)
        mean, cov = mean + gain @ (measured - observe @ mean), cov - gain @ total @ gain.T
        kf.update(seen)
        np.testing.assert_allclose(kf.mean, mean, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(kf.covariance, cov, rtol=1e-9, atol=1e-9)


# Assignment


def _all_matchings(cols: int, rows: int, used: frozenset[int] = frozenset()) -> Iterator[tuple[int, ...]]:
    """Every matching in lexicographic order; column `cols` means "unmatched"."""
    if rows == 0:
        yield ()
        return
    for col in range(cols + 1):
        if col == cols or col not in used:
            for rest in _all_matchings(cols, rows - 1, used | {col} if col < cols else used):
                yield (col, *rest)


@pytest.mark.parametrize("levels", [4, 1000])  # 4 levels gives many equal totals
def test_assignment_matches_brute_force_on_random_6x6(levels: int) -> None:
    rng = np.random.default_rng(levels)
    choices = np.array(list(_all_matchings(6, 6)))  # lexicographic, so argmin takes the first of equals
    for _ in range(150):
        units = rng.integers(0, levels, (6, 6)) * (COST_SCALE // levels)
        gate = float(rng.choice([0.25, 0.5, 0.75]))
        allowed = rng.random((6, 6)) < 0.8
        gate_units = int(gate * COST_SCALE)
        table = np.full((6, 7), 10**12, dtype=np.int64)
        table[:, :6] = np.where(allowed & (units <= gate_units), units, 10**12)
        table[:, 6] = gate_units
        best = choices[int(np.argmin(table[np.arange(6), choices].sum(axis=1)))]
        expected = [(r, int(c)) for r, c in enumerate(best) if c < 6]
        assert assign(units / COST_SCALE, gate, allowed) == expected


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (0, 4), (4, 0)])
def test_assignment_handles_any_shape(shape: tuple[int, int]) -> None:
    pairs = assign(np.zeros(shape), 0.5)
    assert pairs == [(i, i) for i in range(min(shape))]


def test_assignment_prefers_one_good_match_to_two_poor_ones() -> None:
    assert assign(np.array([[0.05, 0.79], [0.79, 0.95]]), 0.8) == [(0, 0)]


# Tracker


def test_confirmation_ids_hits_and_age() -> None:
    tracker = ByteTracker(min_hits=3)
    assert tracker.update([det(100)], 5.0) == [] and tracker.update([det(100)], 5.1) == []
    (first,) = tracker.update([det(100)], 5.2)
    assert (first.track_id, first.hits, first.age_s) == (1, 3, 0.2)
    assert first.label == "person" and first.box == box(100)
    (instant,) = ByteTracker(min_hits=1).update([det(100)], 0.0)
    assert (instant.track_id, instant.hits, instant.age_s) == (1, 1, 0.0)


def test_an_unconfirmed_track_that_misses_is_removed() -> None:
    tracker = ByteTracker()
    tracker.update([det(100)], 0.0)
    tracker.update([], 0.1)
    assert tracker.update([det(100)], 0.2) == []
    assert tracker.update([det(100)], 0.3)[0].track_id == 1


def test_birth_needs_new_track_thresh() -> None:
    tracker = ByteTracker(min_hits=1)
    assert tracker.update([det(100, 0.55)], 0.0) == []
    assert len(tracker.update([det(100, 0.6)], 0.1)) == 1


def test_low_detections_do_not_revive_a_lost_track() -> None:
    tracker = ByteTracker(min_hits=1)
    tracker.update([det(100)], 0.0)
    tracker.update([], 0.1)
    assert tracker.update([det(100, 0.3)], 0.2) == []
    assert tracker.update([det(100, 0.9)], 0.3)[0].track_id == 1


def test_a_track_seen_in_the_previous_frame_survives_slow_sampling() -> None:
    tracker = ByteTracker(max_lost_s=1.0)
    ids = [[d.track_id for d in tracker.update([det(100)], t)] for t in (0.0, 3.0, 6.0)]
    assert ids == [[], [1], [1]]
    tracker.update([], 6.5)
    assert tracker.update([det(100)], 7.0)[0].track_id == 1  # exactly 1 s: not yet over
    tracker.update([], 7.5)
    assert tracker.update([det(100)], 8.1) == []


def test_per_label_off_matches_across_labels() -> None:
    for per_label, expected in ((True, []), (False, [("dog", 1)])):
        tracker = ByteTracker(min_hits=1, new_track_thresh=1.0, per_label=per_label)
        tracker.update([det(100, 1.0)], 0.0)
        out = tracker.update([det(100, 0.9, "dog")], 0.1)
        assert [(d.label, d.track_id) for d in out] == expected


def test_unusable_boxes_are_ignored() -> None:
    tracker = ByteTracker(min_hits=1)
    flat, endless = det(100, w=0), det(100, w=float("inf"))
    assert [d.box for d in tracker.update([flat, det(300), endless], 0.0)] == [box(300)]


def test_time_and_settings_are_validated() -> None:
    tracker = ByteTracker()
    tracker.update([], 1.0)
    tracker.update([], 1.0)
    for bad in (0.9, float("nan")):
        with pytest.raises(ValidationError):
            tracker.update([], bad)
    bad_settings: list[dict[str, Any]] = [
        {"low_thresh": 0.6}, {"match_thresh": 1.5}, {"max_lost_s": -1.0}, {"min_hits": 0},
    ]
    for settings in bad_settings:
        with pytest.raises(ValidationError):
            ByteTracker(**settings)


def test_reset_starts_a_new_video() -> None:
    tracker = ByteTracker(min_hits=1)
    tracker.update([det(100), det(300)], 9.0)
    tracker.reset()
    assert [d.track_id for d in tracker.update([det(500)], 0.0)] == [1]


def _random_frames(seed: int, count: int = 60) -> list[tuple[float, list[Detection]]]:
    rng = random.Random(seed)
    objects = [[rng.uniform(0, 600), rng.uniform(-90, 90), rng.choice(["person", "car"])] for _ in range(8)]
    t, frames = 0.0, []
    for _ in range(count):
        dt = rng.choice([0.0, 0.03, 0.1, 0.4, 1.3])
        t += dt
        for item in objects:
            item[0] += item[1] * dt
        seen = [o for o in objects if rng.random() < 0.8]
        rng.shuffle(seen)
        frames.append((t, [det(o[0] + rng.gauss(0, 3), rng.uniform(0.05, 1), o[2]) for o in seen]))
    return frames


@pytest.mark.parametrize("seed", range(12))
def test_ids_are_never_duplicated_or_reused(seed: int) -> None:
    tracker, first_seen, labels, highest = ByteTracker(), {}, {}, 0
    for t, detections in _random_frames(seed):
        out = tracker.update(detections, t)
        ids = [d.track_id for d in out]
        assert len(set(ids)) == len(ids)
        new = sorted(i for i in ids if i not in first_seen)
        assert new == list(range(highest + 1, highest + 1 + len(new)))  # 1, 2, 3, ... without gaps
        highest += len(new)
        for d in out:
            # A reused id would show up as a different start time or label.
            assert first_seen.setdefault(d.track_id, t - d.age_s) == pytest.approx(t - d.age_s, abs=2e-3)
            assert labels.setdefault(d.track_id, d.label) == d.label
    assert highest > 0


@pytest.mark.parametrize("seed", range(3))
def test_a_checkpoint_continues_exactly(seed: int) -> None:
    frames = _random_frames(seed)
    whole, part = ByteTracker(max_lost_s=2.0), ByteTracker(max_lost_s=2.0)
    for t, detections in frames[:30]:
        assert whole.update(detections, t) == part.update(detections, t)
    part = ByteTracker.from_state(json.loads(json.dumps(part.state_dict())))
    for t, detections in frames[30:]:
        assert whole.update(detections, t) == part.update(detections, t)
    assert whole.state_dict() == part.state_dict()
    for bad in ({}, {"version": 99}, {"version": 1, "params": {"nope": 1}}):
        with pytest.raises(ValidationError):
            ByteTracker.from_state(bad)


# Golden cases


def _replay(case: dict[str, Any], checkpoint_at: int | None = None) -> tuple[list[list[int | None]], list[Any], Any]:
    def counters() -> tuple[LineCounter, ZoneCounter]:
        return (
            LineCounter([Line(**line) for line in case["lines"]], anchor=case["anchor"]),
            ZoneCounter([Zone(**zone) for zone in case["zones"]], anchor=case["anchor"]),
        )

    tracker, (lines, zones) = ByteTracker(**case["tracker"]), counters()
    size = tuple(case["frame_size"])
    ids, events = [], []
    for index, frame in enumerate(case["frames"]):
        if index == checkpoint_at:
            saved = json.loads(json.dumps([tracker.state_dict(), lines.state_dict(), zones.state_dict()]))
            tracker, (lines, zones) = ByteTracker.from_state(saved[0]), counters()
            lines.load_state(saved[1])
            zones.load_state(saved[2])
        detections = [
            Detection(
                label=d["label"],
                confidence=Confidence(value=d["confidence"]),
                box=BoundingBox(**dict(zip(("x_min", "y_min", "x_max", "y_max"), d["box"], strict=True))),
            )
            for d in frame["detections"]
        ]
        tracked = tracker.update(detections, frame["t"])
        by_box = {id(d.box): d.track_id for d in tracked}
        ids.append([by_box.get(id(d.box)) for d in detections])
        events.append(lines.update(tracked, frame["t"], size) + zones.update(tracked, frame["t"], size))
    return ids, events, {**lines.summary(), **zones.summary()}


@pytest.mark.parametrize("name", CASES)
def test_golden_case(name: str) -> None:
    case = CASES[name]
    expected = (
        [f["expected_track_ids"] for f in case["frames"]],
        [f["expected_events"] for f in case["frames"]],
        case["expected_summary"],
    )
    assert _replay(case) == expected
    assert _replay(case, checkpoint_at=len(case["frames"]) // 2) == expected


def _ids_of(name: str, near: Any) -> list[int | None]:
    """The id given in each frame to the detection for which ``near(frame, detection)`` holds."""
    return [
        track_id
        for frame in CASES[name]["frames"]
        for detection, track_id in zip(frame["detections"], frame["expected_track_ids"], strict=True)
        if near(frame, detection)
    ]


def test_golden_cases_say_what_they_were_built_to_say() -> None:
    """Independent of the implementation that wrote the expected values."""
    assert set(CASES) == {
        "crossing_objects", "occlusion_low_confidence", "lane_swap", "max_lost", "irregular_dt",
        "per_label", "tie_breaking", "line_both_directions", "zone_dwell",
    }
    # The two people have different confidences, which identifies them independently of the tracker.
    assert set(_ids_of("crossing_objects", lambda f, d: d["confidence"] == 0.9)[1:]) == {1}
    assert set(_ids_of("crossing_objects", lambda f, d: d["confidence"] == 0.85)[1:]) == {2}
    assert set(_ids_of("lane_swap", lambda f, d: d["confidence"] == 0.9)[1:]) == {1}
    assert set(_ids_of("lane_swap", lambda f, d: d["confidence"] == 0.88)[1:]) == {2}
    assert _ids_of("occlusion_low_confidence", lambda f, d: d["box"][0] < 400) == [None] + [1] * 15
    assert set(_ids_of("occlusion_low_confidence", lambda f, d: d["box"][0] > 400)) == {None}
    assert set(_ids_of("max_lost", lambda f, d: d["box"][0] < 300)[1:]) == {1}
    assert _ids_of("max_lost", lambda f, d: d["box"][0] > 300) == [None] + [2] * 9 + [None] + [3] * 14
    assert _ids_of("irregular_dt", lambda f, d: True) == [None] + [1] * 13
    assert set(_ids_of("per_label", lambda f, d: d["label"] == "person")[1:]) == {1}
    assert set(_ids_of("per_label", lambda f, d: d["label"] == "dog")[1:]) == {2}
    events = [e for f in CASES["line_both_directions"]["frames"] for e in f["expected_events"]]
    assert [(e["id"], e["track_id"], e["direction"]) for e in events] == [
        ("door", 1, "in"), ("gate", 3, "out"), ("door", 1, "out"),
    ]
    shop = CASES["zone_dwell"]["expected_summary"]["zones"][0]
    # Walker: 0.4*640=256 <= 100+150t < 448, so 1.1 s to 2.4 s. Stander: 0.1 to 1.4 s. Last one: 2.1 to 3.0 s.
    assert shop["dwell_s"] == {"1": 1.3, "2": 1.3, "3": 0.9}
    assert (shop["unique_tracks"], shop["inside_now"], shop["mean_dwell_s"]) == (3, 1, 1.167)


# Counting


def _tracked(cx: float, bottom: float, track_id: int = 1) -> Any:
    tracker = ByteTracker(min_hits=1)
    (found,) = tracker.update([det(cx, cy=bottom - 40)], 0.0)
    return found.model_copy(update={"track_id": track_id})


def _cross(counter: LineCounter, points: list[tuple[float, float]]) -> list[str]:
    out: list[str] = []
    for i, (x, y) in enumerate(points):
        out += [e["direction"] for e in counter.update([_tracked(x, y)], i / 10, (640, 480))]
    return out


def test_line_needs_two_pixels_past_and_ignores_going_round_the_end() -> None:
    line = Line("l", (100, 200), (300, 200), normalized=False)
    assert _cross(LineCounter([line]), [(200, 190), (200, 201.9), (200, 199)]) == []
    assert _cross(LineCounter([line]), [(200, 190), (200, 201), (200, 202)]) == ["in"]
    # Down beyond the right end, then back up through the line: only the second one counts.
    assert _cross(LineCounter([line]), [(350, 190), (350, 220), (250, 220), (250, 190)]) == ["out"]
    # First seen past the line: nothing to compare with yet.
    assert _cross(LineCounter([line]), [(200, 220), (200, 230)]) == []


def test_anchor_center_and_normalized_points() -> None:
    line = Line("l", (0, 0.5), (1, 0.5))  # y = 240
    down = [(200.0, 235.0), (200.0, 260.0)]  # the centre goes from 195 to 220
    assert _cross(LineCounter([line]), down) == ["in"]
    assert _cross(LineCounter([line], anchor="center"), down) == []


def test_zone_reentry_adds_up_and_reappearing_inside_continues_the_visit() -> None:
    zone = Zone("z", [(100, 100), (300, 100), (300, 300), (100, 300)], normalized=False)
    counter = ZoneCounter([zone])
    kinds = []
    for t, x in [(0, 50), (1, 200), (2, 200), (3, 50), (4, 200), (5, None), (7, 200)]:
        frame = [] if x is None else [_tracked(x, 200)]
        kinds += [(e["type"], e["t"]) for e in counter.update(frame, t, (640, 480))]
        if x is None:
            assert counter.summary()["zones"][0]["inside_now"] == 0
    assert kinds == [("zone_enter", 1), ("zone_exit", 3), ("zone_enter", 4)]
    assert counter.summary() == {
        "zones": [{"id": "z", "unique_tracks": 1, "inside_now": 1, "mean_dwell_s": 5.0, "dwell_s": {"1": 5.0}}]
    }
    json.dumps(counter.summary())


def test_lines_zones_and_states_are_validated() -> None:
    for build in (
        lambda: Line("l", (0, 0), (0, 0)),
        lambda: Line("l", (0, 0), (300, 200)),
        lambda: Line("l", (0, 0), (float("nan"), 1), normalized=False),
        lambda: Zone("z", [(0, 0), (1, 1)]),
        lambda: LineCounter([Line("l", (0, 0), (1, 1)), Line("l", (0, 1), (1, 0))]),
        lambda: LineCounter([], anchor="top"),  # type: ignore[arg-type]
        lambda: LineCounter([Line("a", (0, 0), (1, 1))]).load_state(LineCounter([]).state_dict()),
        lambda: LineCounter([]).load_state(ZoneCounter([]).state_dict()),
    ):
        with pytest.raises(ValidationError):
            build()
