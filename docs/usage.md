# Using perceptos

Tasks, inputs, the response schema, models and the cache, the command line, local API keys
and errors. For pipelines see [pipelines.md](pipelines.md); for the HTTP server see
[server.md](server.md).

## Tasks and options

| Task | Default model (`model` id) | Options |
|---|---|---|
| detect | RF-DETR Nano (`rfdetr-nano`; `rfdetr-small`, more accurate, builds locally with `scripts/export`) | `conf, iou, max_det, classes` |
| classify | SigLIP 2 base/16-224, fp32 (`siglip2-base-224`), zero-shot over a fixed label list or your `labels` (up to 100) | `top_k, labels, mode` (`softmax` default, or `sigmoid`) |
| ocr | PP-OCRv5 mobile det + rec via RapidOCR (`ppocrv5-mobile`) | `min_confidence, level` (`line` or `word`) |
| faces | BlazeFace full-range (`blazeface-full-range`), 6 keypoints | `conf, landmarks, max_det` |
| moderate (beta) | Marqo NSFW-384 (`marqo-nsfw-384`) + SigLIP 2 categories (violence, weapons, drugs, gore, hate symbols) | `thresholds {category: 0..1}` |
| pose | MediaPipe Pose Landmarker Full (`mediapipe-pose-full`), 33 keypoints; on multi-person images RF-DETR finds people and pose runs per crop | `conf, max_det` |
| segment | RF-DETR-Seg Nano (`rfdetr-seg-nano`), polygons + `pixel_share` | `conf, iou, max_det, classes` |
| depth | Depth Anything V2 Small (`depth-anything-v2-small`), relative inverse depth | `output` (`png16`, `png8` or `stats`), `size` (364 or 518) |

```python
import perceptos

eng = perceptos.Engine()                 # models load lazily, on first use
eng.classify("shelf.jpg", labels=["forklift", "pallet", "hard hat"], top_k=2)
eng.ocr("sign.jpg", level="line")
eng.faces("group.jpg", landmarks=True)   # detection only, no recognition
eng.moderate("upload.jpg", thresholds={"weapons": 0.6})
eng.pose("runners.jpg")
eng.segment("street.jpg", classes=["car", "person"])
eng.depth("room.jpg", output="stats")
```

Pick another registered model of the same task with `model=` (for example
`eng.faces(img, model="yunet")`). No API keys are needed locally.

### Classification scores

By default (`mode="softmax"`) classify is choose-one: scores are normalised over the
candidate labels and sum to 1. A street photo against `["a city street", "a forklift", "a
cat"]` gives "a city street" 0.990. Use `mode="sigmoid"` for multi-label: each label gets
SigLIP's native, independent probability (the checkpoint's learned scale and bias are
applied), and adding or removing labels doesn't change it. On the same photo "a city
street" scores 0.705 on its own; built-in labels score lower (the top one, "street photo",
0.20), so compare them with each other or against a threshold you have calibrated. The
response's `mode` field says which was used. The moderation categories use the native
sigmoid scores.

### Pose

Pose returns every detected person. When the pose model finds no body for a person, that
item keeps the person's `box` and `confidence` but has `"pose": null`, `"keypoints": []` and a
`reason`: `"not_found"` (no body in the person's crop) or `"too_small"` (the box is under
8 px). MediaPipe Pose finds bodies partly from the face, so people facing away from the
camera, far off, small or heavily occluded are often not posed. On the bench photos it
posed 17 of 21 detected people; on a busy street scene, 2 of 5. `pose.source` says which
input worked (`square_crop`, `tight_crop`, or `whole_image` when no person detector is
available).

### Moderation (beta)

Responses carry `"beta": true`. The thresholds come from
[`config/moderation.yaml`](../src/perceptos/config/moderation.yaml) (override:
`PERCEPTOS_MODERATION_FILE`, or `thresholds` per call), and `thresholds_calibrated` says
whether they came from a calibration run. The shipped values are placeholders, not
calibrated. SigLIP's native scores are small, so at 0.5 the SigLIP categories effectively
never flag. Calibrate them on your own labelled images:

```bash
# <set>/<category>/positive/*.jpg and <set>/<category>/negative/*.jpg
# categories: violence, weapons, drugs, gore, hate_symbols (and optionally nsfw)
python scripts/calibrate/moderation.py <set> --min-precision 0.9 --out moderation.yaml
PERCEPTOS_MODERATION_FILE=moderation.yaml perceptos serve
```

It prints precision and recall per threshold for each category and picks the lowest
threshold reaching `--min-precision`.

## Inputs

Any one of:

- a file path, `bytes`, a PIL image, or an RGB numpy array;
- base64: `image_base64="..."` or a `data:image/...;base64,...` string;
- a URL: `image_url="https://..."`, only when URLs are enabled (`Engine(allow_urls=True)`).
  Fetches have a timeout and a size limit, every resolved address must be public (private,
  loopback, link-local and reserved IPs are blocked), the connection is pinned to the
  checked IP, redirects are re-checked, and URLs with credentials are refused.

Video URLs (`Client.detection.stream`, `detect_video`, `Video.from_url`, `perceptos.viz`)
get the same checks. A video URL string needs `allow_urls`; the video is downloaded (at
most `InputPolicy.max_video_bytes`, default 500 MB, within
`InputPolicy.video_download_timeout_seconds`, default 300) and decoded from a temporary file, so
OpenCV and Ultralytics never open the URL themselves. To download one yourself under the same
checks, use `perceptos.foundation.imaging.download_video_url(url, dest)`.

EXIF orientation is applied, and coordinates refer to the upright image. HEIC/HEIF is
accepted through pillow-heif (decode only). JPEG, PNG, WebP, BMP, GIF (first frame), TIFF
and HEIF are allowed by default (`InputPolicy.allowed_formats`), with byte and pixel limits.

## Video

Video needs the `video` extra. `Client.detection.detect_video` runs detection on a whole video:

```python
result = client.detection.detect_video("street.mp4", api_key=key, fps=5, track=True,
                                       options={"conf": 0.1})
for frame in result.frames:
    print(frame.timestamp_s, [(d.label, getattr(d, "track_id", None)) for d in frame.detections])
```

`fps=` samples by time and `sample_every_n_frames=` by count. With `track=True`, detections that
belong to a track gain `track_id`, `age_s` and `hits`; the others are returned as they are. A
backend with its own video support (Ultralytics) is used for the whole video unless `fps` or
`track` is given.

To work frame by frame, combine these:

- `perceptos.foundation.frames.sample_frames(path, fps=5)` yields `VideoFrame(index, t, bgr,
  sampled)`. `every_frame=True` also yields the frames in between, for writing a complete video;
  `max_decoded=` stops after that many frames whatever the file claims; `threads=1` limits the
  decoder.
- `perceptos.foundation.frames.probe_video(path)` returns the size, frame rate, frame count,
  duration and codec.
- `perceptos.tracking` tracks and counts: see [tracking.md](tracking.md).

## Response schema

Every task returns a `Result` whose `to_dict()` is the v1 response schema. Within
`schema_version` "1", changes are additive only.

```json
{
  "schema_version": "1",
  "task": "detect",
  "backend": "perceptos",
  "model": { "id": "rfdetr-nano", "licence": "Apache-2.0", "class": "amber" },
  "latency_ms": 84.2,
  "created_at": 1764770462.1,
  "image": { "width": 1280, "height": 853 },
  "request_id": "req_6f1c...",
  "credits": 1,
  "detections": [
    { "label": "bus", "confidence": { "value": 0.94 },
      "box": { "x_min": 21.3, "y_min": 229.6, "x_max": 805.2, "y_max": 741.8 },
      "face_estimate": null }
  ]
}
```

`request_id` and `credits` are set by the server (null locally). Items per task:

| Task | Items | Extra top-level fields |
|---|---|---|
| detect | `detections`: `label, confidence, box, face_estimate` (always null; kept so the wire format doesn't change) | |
| classify | `entries`: `label, confidence` | `mode`: `"softmax"` or `"sigmoid"` |
| ocr | `regions`: `text, confidence, box, polygon, line_index, level` | |
| faces | `faces`: detect fields + `landmarks` | |
| moderate | `labels`: `category, confidence, flagged` | `flagged`, `beta: true`, `thresholds_calibrated` |
| pose | `poses`: detect fields + `keypoints`, `pose` (`{mean_confidence, source}` or null), `reason` | `keypoint_schema: "mediapipe-33"` |
| segment | `segments`: detect fields + `polygon`, `pixel_share` | |
| depth | | `depth` (`{width, height, encoding, data, min, max, unit}`) or `stats` |

## Models and the cache

```bash
perceptos models list               # id, task, class, commercial-safe, cached, licence
perceptos models pull               # the default models
perceptos models pull --all         # every downloadable model; or: perceptos models pull <id>
perceptos models verify             # re-check cached files against their SHA-256
```

- `models pull` downloads, verifies the SHA-256, loads each default model once and
  precomputes SigLIP's fixed-label text embeddings, so no request pays the first-call cost
  (about 280 s for SigLIP on a cold cache). Run it at image build time (`--no-prepare` only
  downloads and verifies).
- The registry (`perceptos.models.REGISTRY`) has one entry per model: task, licence class,
  licence and source URLs, pinned file URLs with SHA-256, and `commercial_safe`.
- Cache: `$PERCEPTOS_CACHE_DIR`, else the platform user cache dir, as `<cache>/<model id>/`.
  Downloads are atomic and checksum-verified; a cached file is re-hashed the first time a
  process uses it.
- Our own exports. RF-DETR Nano, RF-DETR-Seg Nano and Marqo NSFW-384 are ONNX exports made
  by this project with [`scripts/export/`](../scripts/export/README.md). They download from
  the PerceptOS model bucket, each next to its NOTICE and licence, and are checked against
  the same SHA-256 pins. The exports are byte-reproducible with the toolchain pinned in
  `scripts/export/requirements.txt`; `scripts/export/parity.py` checks them against the
  original PyTorch models.

Licences for every model: [MODEL_LICENCES.md](MODEL_LICENCES.md).

## Command line

```bash
perceptos detect photo.jpg --json
perceptos classify photo.jpg --options '{"labels": ["cat", "dog"]}'
perceptos depth room.jpg --options '{"output": "stats"}'
perceptos faces group.jpg --model blazeface-full-range
perceptos detect photo.jpg --backend ultralytics      # restricted extra, warns
perceptos backends
```

Commands: `detect classify ocr faces moderate segment pose depth`, `backends`,
`models list|pull|path|verify`, `serve` ([server.md](server.md)), `run` and `pipelines`
([pipelines.md](pipelines.md)).

## Local API keys and quotas (`Client`)

For self-hosters who meter local use, `Client` keeps the keyed API (hashed keys, tiers,
scopes, windowed quotas, token-bucket rate limits in memory, SQLite or Redis):

```python
from perceptos import Client, HashedApiKeyValidator, Tier
from perceptos.server import create_app

validator = HashedApiKeyValidator()
key = validator.issue(principal_id="alice", tier=Tier.PRO, scopes=["detect", "ocr"])
client = Client.build(validator=validator)
client.detection.detect("photo.jpg", api_key=key)
app = create_app(client)          # the server then checks X-API-Key and meters quota
```

Quota and rate-limit units are reserved before a call and refunded if it fails.

## Errors

All errors subclass `PerceptosError` (`perceptos.foundation.errors`): `ValidationError`
(with `UnsupportedMediaTypeError` and `InputTooLargeError`), `InvalidApiKeyError`,
`AccessDeniedError` (`QuotaExceededError`, `RateLimitedError`, `NoncommercialModelError`),
`BackendUnavailableError`, `ModelDownloadError`, `AdapterError`,
`MeteringUnavailableError`, `InferenceTimeoutError`.

## Limits in detail

- Pose: MediaPipe's pose model is single-person, so multi-person pose runs it on square
  crops around each RF-DETR person box (falling back to a tight crop). Google lists multiple
  people as out of the model's scope, so treat it as best-effort.
- The classify label list is version 1 (514 in-house labels; target about 1,000).
- SigLIP runs in fp32: the published int8 towers lost too much (image embeddings 0.69-0.92
  cosine to fp32, the top label changed on 2 of 3 bench photos). fp32 costs about 380 ms
  per image on a laptop (vs 320 ms int8) and 420 ms to embed 3 custom labels (cached after).
- SigLIP memory. The text tower (1.13 GB, 786 MB of it the 256k-token embedding table)
  loads only for custom labels: the fixed labels and moderation prompts are embedded once by
  `perceptos models pull` and cached. When it loads, the table is a memory-mapped `.npy`, so
  only the rows used are read. With every default model in one process: peak RAM 1.5 GB,
  1.8 GB after a custom-label request. Disk: the split adds 1.13 GB next to the original
  file.
- Model downloads don't retry or resume: a dropped connection discards the partial file and
  the next call starts that file again. On a slow link, run `perceptos models pull` until it
  completes; SigLIP's text tower is 1.1 GB.
- No request idempotency store, admission queue, CORS or OpenAPI snapshot yet.

## Development

```bash
pip install -e ".[dev,server]"
pytest                     # offline: fake model runners; downloads are blocked
```

Real-model tests live in `tests/integration/real/` and run with `-m integration`. Backend
plugins register through the `perceptos.backends` entry-point group
([plugins.md](plugins.md)). See also [CONTRIBUTING.md](../CONTRIBUTING.md).
