# Tracking and counting

`perceptos.tracking` turns the detections of each video frame into tracks with stable ids
and counts them at lines and in zones. It needs only numpy.

This page is also the specification for ports. An implementation in another language that
follows it gives the same ids, events and summaries; check it against the golden cases in
[`tests/fixtures/tracking/`](https://github.com/Mashintoch/perceptos/tree/main/tests/fixtures/tracking).

## Use

```python
from perceptos import Engine
from perceptos.foundation.frames import probe_video, sample_frames
from perceptos.tracking import ByteTracker, Line, LineCounter, Zone, ZoneCounter

engine = Engine()
info = probe_video("street.mp4")
size = (info.width, info.height)

tracker = ByteTracker()
door = LineCounter([Line("door", (0.1, 0.5), (0.9, 0.5))])
queue = ZoneCounter([Zone("queue", [(0.0, 0.6), (0.5, 0.6), (0.5, 1.0), (0.0, 1.0)])])

for frame in sample_frames("street.mp4", fps=10):
    found = engine.detect(frame.bgr[..., ::-1], conf=0.1, classes=["person"])
    tracked = tracker.update(found.detections, frame.t)
    for event in door.update(tracked, frame.t, size) + queue.update(tracked, frame.t, size):
        print(event)

print(door.summary(), queue.summary())
```

- Run the detector with a confidence threshold near `low_thresh` (0.1). With a higher one the
  tracker never sees the weak detections that carry a track through an occlusion.
- Sample often enough that an object overlaps its previous box, or moves steadily enough for
  its motion to be predicted. 5 to 10 fps suits people and most traffic.
- `ByteTracker.state_dict()` and `from_state()` save and restore a tracker as JSON.
  `LineCounter` and `ZoneCounter` have `state_dict()` and `load_state()`. A restored job
  continues exactly where it stopped.

| `ByteTracker` setting | Default | Meaning |
|---|---|---|
| `track_thresh` | 0.5 | At or above this confidence a detection is *high* |
| `low_thresh` | 0.1 | From here to `track_thresh` it is *low*; below, ignored |
| `match_thresh` | 0.8 | Largest cost (1 − IoU) in stages 1 and 3 |
| `second_match_thresh` | 0.5 | Largest cost in stage 2 |
| `new_track_thresh` | 0.6 | Confidence needed to start a track |
| `max_lost_s` | 1.0 | Seconds a track may stay unmatched |
| `min_hits` | 2 | Consecutive detections needed to confirm, the first included |
| `per_label` | true | Match only within the same label |

## Algorithm

The method is ByteTrack (Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every
Detection Box", ECCV 2022), written from the paper, with time in seconds instead of frames.

All arithmetic is IEEE 754 double precision, done in the order written here.

### Motion model

Each track has a constant-velocity Kalman filter on `[cx, cy, a, h]` (box centre, aspect ratio
`w / h`, height) and their velocities. Time is measured in steps of 1/30 s: a time difference
of `dt` seconds is `n = dt * 30` steps, and velocities are per step.

Every noise matrix is diagonal, so the 8×8 filter splits into four independent ones. For each
of the four values keep the position `x`, velocity `v`, and `Pxx`, `Pxv`, `Pvv`.

Noise is a variance `s * s`, where `s` depends on the current height `h` through
`H = max(h, 1)`:

| Standard deviation `s` | for `cx`, `cy`, `h` | for `a` |
|---|---|---|
| Initial position | `2/20 * H` | 0.01 |
| Initial velocity | `10/160 * H` | 0.00001 |
| Process, position (`Qx`, per step) | `1/20 * H` | 0.01 |
| Process, velocity (`Qv`, per step) | `1/160 * H` | 0.00001 |
| Measurement (`R`) | `1/20 * H` | 0.1 |

**Start** from a box: `x` = the measurement, `v = 0`, `Pxv = 0`, `Pxx` and `Pvv` from the table.

**Predict** by `n` steps (`H` from the height before the step; the right-hand sides use the old
values):

```
x   = x + n*v            then a = max(a, 0.001), h = max(h, 0.001)
Pxx = Pxx + 2*n*Pxv + n*n*Pvv + n*Qx
Pxv = Pxv + n*Pvv
Pvv = Pvv + n*Qv
```

**Update** with a measurement `z` (`H` from the predicted height; the right-hand sides use the
old values):

```
S  = Pxx + R
Kx = Pxx / S             Kv = Pxv / S
x  = x + Kx*(z - x)      v  = v + Kv*(z - x)
Pvv = Pvv - Kv*Pxv       Pxv = Pxv - Kx*Pxv       Pxx = Pxx - Kx*Pxx
```

The box of a state has width `a * h` and height `h`, centred on `cx, cy`.

### One frame

`update(detections, t)` does the following. `t` may repeat but not go backwards.

1. `dt = t -` the previous frame's time (0 for the first frame).
2. Remove every *lost* track with `t - last_t > max_lost_s + 1e-9`, where `last_t` is the time
   it was last matched. A track that was matched in the previous frame isn't lost and always
   gets a chance to match, however long ago that frame was.
3. Predict every track by `dt`. For a lost track, first set the velocities of `a` and `h` to 0,
   so an unseen box keeps its size.
4. Drop detections whose box isn't finite or has no width or height. Split the rest into high
   (`conf >= track_thresh`) and low (`low_thresh <= conf < track_thresh`).
5. **Stage 1.** Match all confirmed tracks, lost ones included, to the high detections, with
   the gate `match_thresh`.
6. **Stage 2.** Match the confirmed tracks left over that aren't lost to the low detections,
   with the gate `second_match_thresh`. Confirmed tracks still unmatched become lost.
7. **Stage 3.** Match the unconfirmed tracks to the high detections left over from stage 1,
   with the gate `match_thresh`. Unconfirmed tracks still unmatched are removed.
8. Remove lost tracks that are now over the limit in step 2.
9. **Birth.** Each high detection still unmatched with `conf >= new_track_thresh` starts an
   unconfirmed track with `hits = 1`, in detection order.
10. **Confirmation.** Go through the tracks from oldest to newest. Each unconfirmed one with
    `hits >= min_hits` gets the next public id: 1, 2, 3, …

A match updates the filter with the detected box, adds 1 to `hits`, sets `last_t = t`, takes the
detection's label, and ends the lost state.

The result is the detections now belonging to a confirmed track, in input order, with their own
(not smoothed) boxes, plus `track_id`, `hits` and `age_s = t -` the time of the track's first
detection. With `min_hits = 2` a new object is therefore reported from its second frame on.

### Matching

Rows are tracks from oldest to newest; columns are detections in input order.

- The cost is `1 - IoU` between the predicted and the detected box. IoU is
  `inter / (areaA + areaB - inter)` on continuous coordinates (no `+ 1`).
- Round costs and the gate to whole millionths: `floor(cost * 1000000 + 0.5)`. All comparisons
  below are between these integers.
- A pair is allowed if IoU > 0, `cost <= gate`, and (with `per_label`) the labels are equal.
- Choose the set of pairs with the lowest total, where every unmatched row costs the gate. So
  one good match beats two poor ones.
- **Ties.** Among solutions with the same total, take the one that gives row 0 the lowest
  column, then row 1 the lowest column, and so on; "unmatched" comes after every column.

This defines one answer, so any exact solver will do. The Python one uses shortest augmenting
paths (Jonker-Volgenant), then moves to the first optimal solution in that order.

### Counting

The *anchor* of a box is its bottom centre, `((x_min + x_max) / 2, y_max)`, or with
`anchor="center"` its centre. Normalised points are multiplied by the frame's width and height.
Tracks are handled in the order given and, for each track, lines or zones in the order they
were defined; events come out in that order.

**Lines.** For a line from `p1` to `p2`, with `d = p2 - p1`:

```
side = (d.x * (y - p1.y) - d.y * (x - p1.x)) / |d|
```

is the anchor's distance to the line in pixels. `y` points down, so it is positive to the right
of someone walking from `p1` to `p2` on the screen.

1. If `|side| < 2`, ignore this position. This stops jitter on the line from counting.
2. If it is the track's first remaining position, remember it and stop.
3. Compare with the remembered position (compute its `side` again, with this frame's size), then
   remember the new one. The same sign: stop.
4. The straight path between the two positions meets the line at
   `old + (new - old) * oldSide / (oldSide - newSide)`. Stop if that point is outside the
   segment from `p1` to `p2`; the ends are included.
5. The direction is `in` from left to right (negative to positive), otherwise `out`. Count it
   and emit an event unless this track already counted in this direction on this line.

For a line drawn from left to right, moving down the screen is `in`.

**Zones.** A point is inside a polygon by the even-odd rule. For each edge from `a` to `b`,
starting with the one from the last point to the first, flip `inside` if

```
(a.y > y) != (b.y > y)  and  x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x
```

- A track seen inside while it was outside, or for the first time, emits `zone_enter`.
- A track seen outside while it was inside emits `zone_exit` and adds `exit time - enter time` to
  its dwell.
- A track that isn't seen emits nothing. Its visit so far lasts until it was last seen, and
  continues if it is next seen inside.
- `inside_now` counts the tracks seen inside in the latest frame. `unique_tracks` counts the
  tracks that ever entered. `mean_dwell_s` is the mean of the total dwell over those tracks,
  added up in order of track id before rounding (0 if there are none).

Lines have a jitter guard and zones don't: a track standing on a zone's edge can enter and leave
repeatedly. That affects events, not `unique_tracks`.

### Rounding

`age_s`, `dwell_s` and `mean_dwell_s` are rounded to milliseconds, halves up:
`floor(seconds * 1000 + 0.5) / 1000`. Event times are the frame times as given. Nothing else is
rounded.

### Output

```json
{"type": "line_cross", "id": "door", "track_id": 1, "t": 0.7, "direction": "in"}
{"type": "zone_enter", "id": "queue", "track_id": 2, "t": 1.1}
{"type": "zone_exit", "id": "queue", "track_id": 2, "t": 2.4}
```

```json
{"lines": [{"id": "door", "in": 1, "out": 1}]}
{"zones": [{"id": "queue", "unique_tracks": 1, "inside_now": 0, "mean_dwell_s": 1.3, "dwell_s": {"2": 1.3}}]}
```

## Golden cases

Each file in `tests/fixtures/tracking/` is one scene:

- `tracker`: the `ByteTracker` settings; `anchor`, `frame_size` (`[width, height]`), `lines` and
  `zones`: the counter setup;
- `frames`: `t`, `detections` (`box` is `[x_min, y_min, x_max, y_max]`), and the expected values:
  `expected_track_ids`, one per detection (null when it isn't part of a confirmed track), and
  `expected_events`, those of the lines followed by those of the zones;
- `expected_summary`: the line and zone summaries merged, after the last frame.

Compare all of them exactly, floats included. `generate.py` in the same folder writes the files.
