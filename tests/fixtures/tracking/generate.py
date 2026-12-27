"""Write the golden tracking cases. Run from the repository root:

    python tests/fixtures/tracking/generate.py

The inputs are defined here; the expected values come from the Python implementation.
`tests/unit/test_tracking.py` checks separately, against what each scene was built to
show, that those values are right. Regenerate only for a deliberate change to
docs/tracking.md, and update every port with it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from perceptos.foundation.schemas import BoundingBox, Confidence, Detection
from perceptos.tracking import ByteTracker, Line, LineCounter, Zone, ZoneCounter

HERE = Path(__file__).parent
SIZE = [640, 480]
Frame = tuple[float, list[list[Any]]]


def box(cx: float, bottom: float, conf: float = 0.9, label: str = "person", w: float = 40, h: float = 80) -> list[Any]:
    """``[label, confidence, x_min, y_min, x_max, y_max]`` of a box standing on (cx, bottom)."""
    return [label, conf, round(cx - w / 2, 2), round(bottom - h, 2), round(cx + w / 2, 2), round(bottom, 2)]


def times(n: int, step: float = 0.1) -> list[float]:
    return [round(i * step, 3) for i in range(n)]


def crossing() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(21)):
        a, b = box(150 + 12 * i, 280, 0.9), box(390 - 12 * i, 300, 0.85)
        frames.append((t, [a, b] if i % 2 == 0 else [b, a]))
    return {"description": "Two people walk past each other. The input order alternates; each keeps its id.",
            "frames": frames}


def occlusion() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(16)):
        hidden = 5 <= i <= 9
        detections = [box(100 + 8 * i, 300, 0.3 if hidden else 0.9)]
        if i >= 3:
            detections.append(box(500, 300, 0.35))
        frames.append((t, detections))
    return {"description": "Confidence drops to 0.3 for five frames: stage 2 keeps the id. "
                           "A second box that is always below track_thresh never starts a track.",
            "frames": frames}


def lane_swap() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(25)):
        shift = min(max(i - 6, 0), 12) * 10
        frames.append((t, [box(80 + 15 * i, 200 + shift, 0.9, "car", 80, 40),
                           box(130 + 15 * i, 320 - shift, 0.88, "car", 80, 40)]))
    return {"description": "Two cars drive right and swap lanes, overlapping halfway. Ids follow the cars.",
            "frames": frames}


def max_lost() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(40)):
        detections = []
        if not 5 <= i <= 12:
            detections.append(box(150, 300))
        if not 10 <= i <= 24:
            detections.append(box(450, 300))
        frames.append((t, detections))
    return {"description": "Left: gone for 0.9 s, under max_lost_s, so the id survives. "
                           "Right: gone for 1.6 s, so the track dies and the return gets a new id.",
            "frames": frames}


def irregular() -> dict[str, Any]:
    stamps = [0.0, 0.033, 0.1, 0.3, 0.35, 0.75, 0.8, 1.4, 1.433, 1.9, 2.0, 2.7, 2.75, 3.0]
    return {"description": "One car at a steady 150 px/s sampled at irregular times, including gaps in which it "
                           "moves further than its own width. Motion follows the time difference, not the frame count.",
            "frames": [(t, [box(60 + 150 * t, 260, 0.9, "car", 60, 40)]) for t in stamps]}


def per_label() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(12)):
        person, dog = box(200 + 5 * i, 300, 0.9, "person"), box(202 + 5 * i, 300, 0.8, "dog")
        frames.append((t, [person, dog] if i < 4 else [dog, person] if i < 8 else [dog]))
    return {"description": "A person and a dog share almost the same box. Labels keep them apart, and the dog "
                           "never takes the person's id when the person disappears.",
            "frames": frames}


def ties() -> dict[str, Any]:
    first = [box(100, 300), box(140, 300), box(300, 300), box(300, 300)]
    middle = [box(120, 300), box(120, 300), box(300, 300), box(300, 300)]
    return {"description": "Equal costs in the second and third frames: identical boxes, and boxes exactly halfway "
                           "between two tracks. The oldest track gets the lowest detection index. In the last "
                           "frame tracks 1 and 2 keep the direction they were moving in, so they swap.",
            "frames": [(0.0, first), (0.1, first), (0.2, middle), (0.3, first)]}


def line_both_ways() -> dict[str, Any]:
    walk = [150, 180, 210, 239, 241, 239.5, 241.5, 260, 290, 320, 290, 260, 230, 200, 230, 260, 290]
    frames: list[Frame] = []
    for i, t in enumerate(times(len(walk))):
        frames.append((t, [box(200, walk[i]), box(560, 160 + 10 * i), box(100 + 25 * i, 420)]))
    return {
        "description": "Person 1 dithers within 2 px of the line, crosses it down (in), up (out), then down again "
                       "(already counted). Person 2 passes beyond the end of 'door'. Person 3 crosses 'gate', "
                       "a vertical line in pixels running downwards, left to right on the screen (out).",
        "lines": [{"id": "door", "p1": [0.1, 0.5], "p2": [0.7, 0.5], "normalized": True},
                  {"id": "gate", "p1": [300, 330], "p2": [300, 470], "normalized": False}],
        "frames": frames,
    }


def zone_dwell() -> dict[str, Any]:
    frames: list[Frame] = []
    for i, t in enumerate(times(31)):
        detections = [box(100 + 15 * i, 300)]
        if i <= 14:
            detections.append(box(320, 400))
        if i >= 20:
            detections.append(box(400, 200))
        frames.append((t, detections))
    return {
        "description": "Track 1 walks through 'shop' (enter and exit). Track 2 stands in it and disappears: its dwell "
                       "ends when it was last seen, with no exit event. Track 3 is inside until the end. "
                       "'l-shape' is concave.",
        "zones": [{"id": "shop", "polygon": [[0.4, 0.3], [0.7, 0.3], [0.7, 0.9], [0.4, 0.9]], "normalized": True},
                  {"id": "l-shape", "polygon": [[150, 250], [250, 250], [250, 350], [500, 350], [500, 450], [150, 450]],
                   "normalized": False}],
        "frames": frames,
    }


CASES = {
    "crossing_objects": crossing, "occlusion_low_confidence": occlusion, "lane_swap": lane_swap,
    "max_lost": max_lost, "irregular_dt": irregular, "per_label": per_label, "tie_breaking": ties,
    "line_both_directions": line_both_ways, "zone_dwell": zone_dwell,
}


def build(name: str) -> dict[str, Any]:
    scene = CASES[name]()
    tracker = ByteTracker()
    lines = LineCounter([Line(**line) for line in scene.get("lines", [])])
    zones = ZoneCounter([Zone(**zone) for zone in scene.get("zones", [])])
    frames = []
    for t, rows in scene["frames"]:
        detections = [
            Detection(label=r[0], confidence=Confidence(value=r[1]),
                      box=BoundingBox(x_min=r[2], y_min=r[3], x_max=r[4], y_max=r[5]))
            for r in rows
        ]
        tracked = tracker.update(detections, t)
        ids = {id(d.box): d.track_id for d in tracked}
        size = (SIZE[0], SIZE[1])
        frames.append({
            "t": t,
            "detections": [{"label": r[0], "confidence": r[1], "box": r[2:]} for r in rows],
            "expected_track_ids": [ids.get(id(d.box)) for d in detections],
            "expected_events": lines.update(tracked, t, size) + zones.update(tracked, t, size),
        })
    return {
        "name": name, "description": scene["description"],
        "tracker": tracker.state_dict()["params"], "anchor": "bottom_center", "frame_size": SIZE,
        "lines": scene.get("lines", []), "zones": scene.get("zones", []),
        "frames": frames, "expected_summary": {**lines.summary(), **zones.summary()},
    }


def dump(case: dict[str, Any]) -> str:
    """Readable JSON: one line per frame."""
    frames = ",\n".join("    " + json.dumps(f) for f in case["frames"])
    head = {k: v for k, v in case.items() if k != "frames"}
    return json.dumps(head, indent=2)[:-2] + ',\n  "frames": [\n' + frames + "\n  ]\n}\n"


if __name__ == "__main__":
    for case_name in CASES:
        (HERE / f"{case_name}.json").write_text(dump(build(case_name)), encoding="utf-8", newline="\n")
        print("wrote", case_name)
