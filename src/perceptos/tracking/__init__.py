"""Multi-object tracking and counting for video (numpy only, no extra needed).

`ByteTracker` turns per-frame detections into tracks with stable ids;
`LineCounter` and `ZoneCounter` count those tracks. The exact algorithm, including
tie-breaking and rounding, is specified in ``docs/tracking.md`` so ports to other
languages give the same answers.
"""

from perceptos.tracking.counting import Line, LineCounter, Zone, ZoneCounter
from perceptos.tracking.kalman import KalmanBoxFilter
from perceptos.tracking.tracker import ByteTracker, TrackedDetection

__all__ = [
    "ByteTracker",
    "KalmanBoxFilter",
    "Line",
    "LineCounter",
    "TrackedDetection",
    "Zone",
    "ZoneCounter",
]
