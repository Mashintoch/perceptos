# PerceptOS Engine

Open-source computer vision for Python: object detection, classification, OCR, face
detection, moderation, pose, segmentation and depth, on **ONNX Runtime and MediaPipe only**
(no torch). One API locally (`Engine`) and over HTTP (`perceptos serve`), with the same
versioned JSON either way.

[PerceptOS Cloud](https://perceptos.mashintoch.com) runs this engine as a hosted API, if you
would rather not run models yourself.

perceptos 1.0.0 · Apache-2.0 · Python 3.11–3.14 on Linux, macOS and Windows · formerly
**horasis** (see [Migrating from horasis](#migrating-from-horasis)).

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Tasks and default models](#tasks-and-default-models)
- [Inputs](#inputs)
- [Response schema](#response-schema)
- [Pipelines](#pipelines)
- [HTTP server: `perceptos serve`](#http-server-perceptos-serve)
- [Models, licences and the cache](#models-licences-and-the-cache)
  - [Model licence table](#model-licence-table)
- [Command line](#command-line)
- [Local API keys and quotas (`Client`)](#local-api-keys-and-quotas-client)
- [Errors](#errors)
- [Development](#development)
- [Status and known limits](#status-and-known-limits)
- [Migrating from horasis](#migrating-from-horasis)

## Install

```bash
pip install perceptos                 # Python 3.11+; ONNX Runtime + MediaPipe, no torch
pip install "perceptos[server]"       # + FastAPI/Uvicorn for `perceptos serve`
```

The base install brings `onnxruntime`, `mediapipe`, `rapidocr`, `tokenizers` and
`pillow-heif` (rapidocr and mediapipe bring OpenCV). Model weights are **not** in the package: each downloads on first use into
the cache and is checked against its SHA-256 (see [Models](#models-licences-and-the-cache)).

**Linux:** MediaPipe (face and pose) loads the system EGL/GLES/GL libraries, which headless
servers and slim containers often lack. On Debian/Ubuntu:
`sudo apt-get install -y libegl1 libgles2 libgl1`. Without them, the face and pose models
fail to load with an error that names these packages.

### Extras

| Extra | Adds | Licence notes |
|---|---|---|
| `server` | FastAPI, Uvicorn, python-multipart | MIT / BSD |
| `remote` | httpx, for `RemoteAdapter` | BSD |
| `video`, `viz` | OpenCV, imageio (video input, annotated output) | Apache-2.0 / BSD |
| `redis`, `otel` | Shared quotas/rate limits; OpenTelemetry | MIT / Apache-2.0 |
| `ocr` | EasyOCR (needs torch), pytesseract | Apache-2.0; optional, non-default OCR backends |
| `moderation` | transformers + torch (Falconsai moderation) | Apache-2.0 weights, undisclosed data |

**Restricted extras.** These are never defaults. Each one warns once per process when its
model loads, `perceptos serve` refuses them unless `PERCEPTOS_ALLOW_NONCOMMERCIAL=1`, and
PerceptOS Cloud never serves them. Check the licence before any commercial or networked use.

| Extra | Model | Class | Why it is restricted |
|---|---|---|---|
| `perceptos[ultralytics]` | Ultralytics YOLO11 (`UltralyticsAdapter`) | Red | AGPL-3.0: serving it over a network obliges you to publish your source |
| `perceptos[deepface]` | DeepFace age/gender (`perceptos.backend.restricted.deepface`) | Red | Weights inherit their data's terms (IMDB-WIKI: academic research only). Not part of detect |
| `perceptos[insightface]` | InsightFace SCRFD (`InsightFaceAdapter`) | Red | Pretrained packs are "for non-commercial research purposes only" |
| `perceptos[yunet]` | YuNet 2023mar (`YuNetFaceAdapter`) | Amber, not commercial-safe | MIT weights, but trained on WIDER FACE (CC BY-NC-ND) |
| `perceptos[noncommercial]` | Non-commercial weights, e.g. `depth-anything-v2-base` | Red | CC BY-NC 4.0 weights |

Licence classes and sources for every model are in
[docs/MODEL_LICENCES.md](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md). This is an engineering survey, not legal advice.

## Quick start

```python
import perceptos

r = perceptos.detect("bus.jpg", conf=0.4)          # the process-wide default Engine
print(r.to_dict())                                 # the same JSON the HTTP API returns

eng = perceptos.Engine()                           # models load lazily, on first use
eng.classify("shelf.jpg", labels=["forklift", "pallet", "hard hat"], top_k=2)
eng.ocr("sign.jpg", level="line")
eng.faces("group.jpg", landmarks=True)             # detection only, no recognition
eng.moderate("upload.jpg", thresholds={"weapons": 0.6})
eng.pose("runners.jpg")                            # people are detected first, then posed per crop
eng.segment("street.jpg", classes=["car", "person"])
eng.depth("room.jpg", output="stats")              # or "png16" / "png8"
```

No API keys are needed locally. `Engine(allow_urls=True)` enables `image_url=` inputs.

## Tasks and default models

| Task | Default model (`model` id) | Class | Options |
|---|---|---|---|
| detect | RF-DETR Nano (`rfdetr-nano`; `rfdetr-small`, more accurate, builds locally with `scripts/export`) | Amber | `conf, iou, max_det, classes` |
| classify | SigLIP 2 base/16-224, fp32 (`siglip2-base-224`), zero-shot over our own fixed label list or your `labels` (≤ 100) | Amber | `top_k, labels, mode` (`softmax` default / `sigmoid`) |
| ocr | PP-OCRv5 mobile det + rec via RapidOCR (`ppocrv5-mobile`) | Amber | `min_confidence, level` (`line`/`word`) |
| faces | BlazeFace full-range (`blazeface-full-range`), 6 keypoints | **Green** | `conf, landmarks, max_det` |
| moderate (**beta**) | Marqo NSFW-384 (`marqo-nsfw-384`) + SigLIP 2 categories (violence, weapons, drugs, gore, hate symbols) | Amber | `thresholds {category: 0..1}` |
| pose | MediaPipe Pose Landmarker Full (`mediapipe-pose-full`), 33 keypoints; on multi-person images, RF-DETR finds people and pose runs per crop; every person is returned, unposed ones with `pose: null` | Amber | `conf, max_det` |
| segment | RF-DETR-Seg Nano (`rfdetr-seg-nano`), polygons + `pixel_share` | Amber | `conf, iou, max_det, classes` |
| depth | Depth Anything V2 Small (`depth-anything-v2-small`), relative inverse depth | Amber | `output` (`png16`/`png8`/`stats`), `size` (364/518) |

**Classification scores.** By default (`mode="softmax"`) classify is choose-one: scores are
normalised over the candidate labels and sum to 1. A street photo against `["a city
street", "a forklift", "a cat"]` gives "a city street" 0.990. Use `mode="sigmoid"` for
multi-label: each label gets SigLIP's native, independent probability (the model is
trained with a sigmoid loss; the checkpoint's learned scale and bias are applied), and
adding or removing labels doesn't change it. On the same photo "a city street" scores 0.705
on its own; built-in labels score lower (the top one, "street photo", 0.20), so compare
them with each other or against a threshold you have calibrated. The response's `mode` field
says which was used. The moderation categories use the native sigmoid scores.

Pick another registered model of the same task with `model=` (for example
`eng.faces(img, model="yunet")`). Amber means permissive weights but research-only or
undisclosed training data; see the [model licence table](#model-licence-table).

## Inputs

Any one of:

- a file path, `bytes`, a PIL image, or an RGB numpy array;
- base64: `image_base64="..."` or a `data:image/...;base64,...` string;
- a URL: `image_url="https://..."`, only when URLs are enabled. Fetches have a timeout and a
  size limit, every resolved address must be public (private, loopback, link-local and
  reserved IPs are blocked), the connection is pinned to the checked IP, redirects are
  re-checked, and URLs with credentials are refused.

EXIF orientation is applied, and coordinates refer to the upright image. HEIC/HEIF is
accepted through pillow-heif (decode only). JPEG, PNG, WebP, BMP, GIF (first frame), TIFF
and HEIF are allowed by default (`InputPolicy.allowed_formats`), with byte and pixel limits.

## Response schema

Every task returns a `Result` whose `to_dict()` is the **v1 response schema**. Within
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
| detect | `detections`: `label, confidence, box, face_estimate` (always null: demographics were removed; kept so the wire format doesn't change) | |
| classify | `entries`: `label, confidence` | `mode`: `"softmax"` (scores sum to 1) or `"sigmoid"` (independent per label) |
| ocr | `regions`: `text, confidence, box, polygon, line_index, level` | |
| faces | `faces`: detect fields + `landmarks` | |
| moderate | `labels`: `category, confidence, flagged` | `flagged`, `beta: true`, `thresholds_calibrated` |
| pose | `poses`: detect fields + `keypoints`, `pose` (`{mean_confidence, source}` or null), `reason` | `keypoint_schema: "mediapipe-33"` |
| segment | `segments`: detect fields + `polygon`, `pixel_share` | |
| depth | | `depth` (`{width, height, encoding, data, min, max, unit}`) or `stats` |

**Pose returns every detected person.** When the pose model finds no body for a person,
that item keeps the person's `box` and `confidence` but has `"pose": null`, `"keypoints": []`
and a `reason`: `"not_found"` (the pose model found no body in the person's crop) or
`"too_small"` (the box is under 8 px). MediaPipe Pose finds bodies partly from the face, so
**people facing away from the camera, far off, small or heavily occluded are often not
posed**. On the bench photos it posed 17 of 21 detected people; on a busy street scene, 2
of 5 (mostly back-facing pedestrians). `pose.source` says which input worked
(`square_crop`, `tight_crop`, or `whole_image` when no person detector is available).

**Moderation is beta.** Responses carry `"beta": true`. The thresholds come from
[`config/moderation.yaml`](https://github.com/Mashintoch/perceptos/blob/main/src/perceptos/config/moderation.yaml) (override:
`PERCEPTOS_MODERATION_FILE`, or `thresholds` per call), and `thresholds_calibrated` says
whether they came from a calibration run. The shipped values are **placeholders, not
calibrated**. SigLIP's native scores are small, so at 0.5 the SigLIP categories effectively
never flag. Calibrate them on your own labelled images:

```bash
# <set>/<category>/positive/*.jpg and <set>/<category>/negative/*.jpg
# categories: violence, weapons, drugs, gore, hate_symbols (and optionally nsfw)
python scripts/calibrate/moderation.py <set> --min-precision 0.9 --out moderation.yaml
PERCEPTOS_MODERATION_FILE=moderation.yaml perceptos serve
```

It prints precision and recall per threshold for each category and picks the lowest threshold
reaching `--min-precision`.

## Pipelines

A pipeline chains tasks in a YAML or JSON spec: run a step on the whole image or on the
crops of an earlier step's detections, filter regions, run steps only when a condition
holds, blur or redact regions, and choose what to return.

```yaml
# examples/pipelines/plate-blur.yaml
version: 1
name: plate-blur
steps:
  - id: vehicles
    task: detect
    options: {classes: [car, truck, bus, motorcycle], conf: 0.4}
  - id: text
    task: ocr
    crops: {from: vehicles, filter: {min_area: 2500, top_k: 12}, padding: 0.05}
  - id: blurred
    transform: blur
    targets: [{from: text, padding: 0.15}]
output:
  steps: [vehicles, text, blurred]
  annotated: {image: blurred, draw: [vehicles]}
```

```bash
perceptos run examples/pipelines/plate-blur.yaml street.jpg --out result.json --annotated out.png
perceptos pipelines validate my.yaml       # every error, with its path
perceptos pipelines plan my.yaml           # worst-case model calls and credits
perceptos pipelines schema                 # the JSON Schema
```

```python
from perceptos import Pipeline

result = Pipeline.from_file("examples/pipelines/people-pose.yaml").run("street.jpg")
result.to_dict()["steps"]["poses"]["crops"][0]["result"]["poses"]
result.annotated            # a PIL image, when the spec asks for one
```

| Part | |
|---|---|
| `input.media` | `image` (default), `video`, `audio`, `document` or `text`. Each step type declares the media it accepts; the built-in ones take images. A new task type is one `register_step_type(...)` call and the spec format stays the same. Only image pipelines run today. |
| Task steps | `task`: `detect`, `segment`, `classify`, `ocr`, `faces`, `pose`, `moderate`, `depth`, with `options` (the same options as the task's endpoint) and an optional `model`. `image` picks the input or an earlier transform's output. |
| `crops` | `{from: <step>, filter: {...}, padding: 0.1}`: run the task once per region of an earlier step (detections, segments, faces, poses, OCR regions, or the crops of an earlier crop step). Results are in input pixels. |
| `filter` | `classes`, `min_score`, `min_area` (pixels), `top_k` (best by score, applied last). |
| `when` | `{flagged: {step, categories}}` (a moderate step flagged something), `{present: {step, classes, min_score, min_count}}`, and `all` / `any` / `not` around them. A false condition skips the step (`status: skipped`, `reason: condition_false`); steps that crop a skipped step are skipped too. |
| Transforms | `blur` (`radius`) and `redact` (`color`) on `targets: [{from, filter, padding}]`; `resize` (`max_side`, or `width`/`height`); `crop` (`options.box`, or the best target region, or all of them with `union: true`). Free: they cost no credits. |
| `output` | `steps`: which steps to return (default: every task step). `annotated: true` or `{image, draw}`: an annotated image of the input or a transform's output, with the regions of the `draw` steps. An annotated image based on a transform that was skipped is not returned, never the unprocessed input. |
| `limits` | `max_steps` (16), `max_crops_per_step` (32), `max_model_calls` (64). Engine-wide values come from `PERCEPTOS_PIPELINE_MAX_STEPS`, `_MAX_CROPS_PER_STEP`, `_MAX_MODEL_CALLS`; a spec can only lower them. |

Validation has two layers: the JSON Schema ([`pipeline.v1.json`](https://github.com/Mashintoch/perceptos/blob/main/src/perceptos/pipelines/schema/pipeline.v1.json),
generated from the spec models) for the shape, then semantic checks (unique ids,
references only to earlier steps, media types, task options, limits). Every problem is
reported at once, with its path (`steps[2].crops.from: 'later' is not an earlier step`).

The call budget is spent in step order: a crop step that would exceed `max_model_calls`
runs on its first crops and says `truncated: true`; a step with nothing left is skipped
with reason `max_model_calls`. So the worst case is known before anything runs
(`Pipeline.plan()`), and it is what the server reserves.

Every model loads once and is shared by all steps and requests. The response is
`{schema_version, kind: "pipeline", pipeline, model_calls, credits, latency_ms, image,
steps: {<id>: {task|transform, status, reason?, model_calls, credits, latency_ms, result |
crops | image}}}`; a crop step has `crops: [{index, source: {label, score, box}, result}]`,
`crops_found` and `truncated`.

Examples, each run on the bench photos: [`plate-blur`](https://github.com/Mashintoch/perceptos/blob/main/examples/pipelines/plate-blur.yaml)
(vehicles, text regions, blur), [`people-pose`](https://github.com/Mashintoch/perceptos/blob/main/examples/pipelines/people-pose.yaml),
[`store-shelf`](https://github.com/Mashintoch/perceptos/blob/main/examples/pipelines/store-shelf.yaml) (detect, then classify each crop with
custom labels) and [`safe-upload`](https://github.com/Mashintoch/perceptos/blob/main/examples/pipelines/safe-upload.yaml) (moderate, then blur
faces only if nothing was flagged).

## HTTP server: `perceptos serve`

```bash
pip install "perceptos[server]"
perceptos models pull                     # download, verify and prepare the default models
perceptos serve --host 127.0.0.1 --port 8000
curl -F image=@bus.jpg -F options='{"conf": 0.4}' http://127.0.0.1:8000/v1/detect
curl -H "Content-Type: application/json" -d '{"image_url": "https://example.com/a.jpg"}' \
     http://127.0.0.1:8000/v1/classify    # needs --allow-urls
```

| Endpoint | |
|---|---|
| `POST /v1/detect`, `/v1/classify`, `/v1/ocr`, `/v1/faces` (alias `/v1/face`), `/v1/moderate`, `/v1/pose`, `/v1/segment`, `/v1/depth` | Inference. Multipart (`image` file, `options` JSON, optional `model`) or JSON (`image_url` / `image_base64`, `options`, `model`) |
| `POST /v1/pipelines/run` | A [pipeline](#pipelines): `pipeline` (the spec as a JSON object, or YAML/JSON text) or `name` (a spec in `$PERCEPTOS_PIPELINES_DIR`, default `./pipelines`; `--pipelines-dir`), plus the image fields above and optional `annotated` (a base64 PNG in `annotated_image`). Invalid specs: 422 `invalid_pipeline` with `errors: [{path, message}]` |
| `GET /v1/models` | Every registered model: licence, class, `commercial_safe`, default, whether this server serves it |
| `GET /health` | Liveness, version, schema version |
| `GET /usage`, `/v1/usage` | Quota left (only with API keys) |

Errors are `{"error": {"type", "message", "request_id", ...}}`: 401 key problems, 403
forbidden (including a non-commercial model), 404 unknown task, 413 too large, 415
unsupported format, 422 invalid input or options, 429 quota/rate limit (`Retry-After`),
500 inference error, 503 `model_unavailable` / `metering_unavailable`, 504 timeout.

- **API keys are optional.** Without `--keys-file` or `PERCEPTOS_API_KEY`, the server needs
  no key; bind it to localhost or put it behind your own auth. With keys, the local tiers,
  quotas and rate limits apply (see [`Client`](#local-api-keys-and-quotas-client)).
- **Metering.** Each request that passes validation calls `meter.reserve(cost)`, then
  `commit` after success or `release` on any failure, timeout or cancellation, so failed
  calls cost nothing. The default `NullMeter` does nothing: self-hosters pay nothing. Plug in
  your own with `perceptos.server.create_app(engine, meter=MyMeter())` (a
  `perceptos.access.metering.Meter`; methods may be sync or async).
- **Credits** per task come from [`credits.yaml`](https://github.com/Mashintoch/perceptos/blob/main/src/perceptos/config/credits.yaml)
  (override: `--credits-file` or `PERCEPTOS_CREDITS_FILE`). Interim values: 1 per call; ocr,
  moderate and depth 2. They are reported in each response's `credits` and passed to the meter.
- **Licences.** The server refuses any model with `commercial_safe=False` (403 per request;
  startup fails if one is configured as a default) unless `PERCEPTOS_ALLOW_NONCOMMERCIAL=1`.
- **Pipeline metering.** `/v1/pipelines/run` reserves the worst case (`Pipeline.plan()`:
  every step runs and every crop step gets its maximum crops, capped by the limits), then
  commits the credits actually used, which releases the rest. If a step fails, everything
  is released and the error names the step (`"step": "text"`), with the status of the
  step's own error.
- **One process.** `perceptos serve` runs one process that holds every model, loaded once
  and shared by all requests. Inference runs in a dedicated thread pool
  (`PERCEPTOS_THREADS`, default: the concurrency); at most `PERCEPTOS_MAX_CONCURRENCY`
  requests (`--concurrency`; default half the CPUs, 1 to 4) run models at once and the
  rest wait for a slot (the wait counts towards the timeout). ONNX Runtime releases the GIL,
  so the threads run in parallel, and `serve` sets `PERCEPTOS_ORT_THREADS` to CPUs /
  concurrency so they do not oversubscribe the cores. There is no `--workers`: several
  worker processes would each load their own copy of every model. Scale out with more
  machines (share quotas through `--redis-url`).
- Timeouts: 15 s per task call, 60 s per pipeline (`create_app(inference_timeout=...,
  pipeline_timeout=...)`). `--warm-up` loads the default models before serving.

## Models, licences and the cache

```bash
perceptos models list               # id, task, class, commercial-safe, cached, licence
perceptos models pull               # the default models (+ SigLIP for moderation, RF-DETR for pose)
perceptos models pull --all         # every downloadable model; or: perceptos models pull <id>
perceptos models verify             # re-check cached files against their SHA-256
```

- `models pull` downloads, verifies the SHA-256, loads each default-backend model once and
  precomputes SigLIP's fixed-label text embeddings, so no request pays the first-call cost
  (about 280 s for SigLIP on a cold cache). Run it at image build time (`--no-prepare` only
  downloads and verifies).
- The registry (`perceptos.models.REGISTRY`) has one entry per model: task, licence class,
  licence and source URLs, pinned file URLs with SHA-256, and `commercial_safe`.
- Cache: `$PERCEPTOS_CACHE_DIR`, else the platform user cache dir, as `<cache>/<model id>/`.
  Downloads are atomic and checksum-verified; a cached file is re-hashed the first time a
  process uses it. Weights are never committed to this repository.
- **Our own exports.** RF-DETR Nano, RF-DETR-Seg Nano and Marqo NSFW-384 are ONNX exports
  made by this project (not third-party conversions) with
  [`scripts/export/`](https://github.com/Mashintoch/perceptos/blob/main/scripts/export/README.md). They download from the PerceptOS model
  bucket like any other model, each next to its NOTICE and licence, and are checked against
  the same SHA-256 pins. The exports are byte-reproducible with the toolchain pinned in
  `scripts/export/requirements.txt`, so you can rebuild and compare them yourself;
  `scripts/export/parity.py` checks them against the original PyTorch models.

### Model licence table

Every model the registry knows (`perceptos models list` prints the same). The weights'
licence is not the whole story: Amber models have permissive weights but research-only or
undisclosed training data. Read [docs/MODEL_LICENCES.md](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md) before
commercial use. This is an engineering summary, not legal advice.

| Model id | Tasks | Weights licence | Class | Commercial-safe | Install | Training data |
|---|---|---|---|---|---|---|
| [`rfdetr-nano`](https://github.com/roboflow/rf-detr) | detect | [Apache-2.0](https://github.com/roboflow/rf-detr/blob/develop/LICENSE) | Amber | yes | default | DINOv2 backbone; Objects365 (academic only) with SAM2 pseudo-masks; COCO fine-tune |
| [`rfdetr-small`](https://github.com/roboflow/rf-detr) | detect | [Apache-2.0](https://github.com/roboflow/rf-detr/blob/develop/LICENSE) | Amber | yes | build locally (`scripts/export`) | DINOv2 backbone; Objects365 (academic only) with SAM2 pseudo-masks; COCO fine-tune |
| [`rfdetr-seg-nano`](https://github.com/roboflow/rf-detr) | segment | [Apache-2.0](https://github.com/roboflow/rf-detr/blob/develop/LICENSE) | Amber | yes | default | DINOv2 backbone; Objects365 (academic only) with SAM2 pseudo-masks; COCO fine-tune |
| [`siglip2-base-224`](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) | classify, moderate | [Apache-2.0](https://huggingface.co/google/siglip2-base-patch16-224) | Amber | yes | default | WebLI (web-scraped image-text pairs; no consent or licence statement) |
| [`ppocrv5-mobile`](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx) | ocr | [Apache-2.0](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE) | Amber | yes | default | PDFs, e-books, synthesis and ERNIE auto-labels; sources not disclosed |
| [`blazeface-full-range`](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) | face | [Apache-2.0](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Full%20Range).pdf) | Green | yes | default | 100K+ consented images (Google) |
| [`marqo-nsfw-384`](https://huggingface.co/Marqo/nsfw-image-detection-384) | moderate | [Apache-2.0](https://huggingface.co/Marqo/nsfw-image-detection-384) | Amber | yes | default | Undisclosed fine-tune dataset; base ViT-Tiny pre-trained on ImageNet-21k/1k (augreg) |
| [`mediapipe-pose-full`](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | pose | [Apache-2.0](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) | Amber | yes | default | 30K consented images; 85K fitness images of unstated source |
| [`depth-anything-v2-small`](https://huggingface.co/onnx-community/depth-anything-v2-small) | depth | [Apache-2.0](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/LICENSE) | Amber | yes | default | Synthetic labels + 62M real unlabeled images including SA-1B (research only) |
| [`yunet`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | face | [MIT](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Amber | **no** | `perceptos[yunet]` | WIDER FACE (CC BY-NC-ND); local extra only, not served by PerceptOS Cloud |
| [`ultralytics-yolo11`](https://github.com/ultralytics/ultralytics) | detect, classify, segment, pose | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | Red | **no** | `perceptos[ultralytics]` | COCO / ImageNet |
| [`deepface-demographics`](https://github.com/serengil/deepface) | demographics | [MIT code; model weights inherit their own terms](https://github.com/serengil/deepface) | Red | **no** | `perceptos[deepface]` | Age models usually trained on IMDB-WIKI (academic research only) |
| [`insightface-scrfd`](https://github.com/deepinsight/insightface) | face | [Non-commercial research only (weights)](https://github.com/deepinsight/insightface) | Red | **no** | `perceptos[insightface]` | WIDER FACE (CC BY-NC-ND) |
| [`depth-anything-v2-base`](https://huggingface.co/onnx-community/depth-anything-v2-base) | depth | [CC-BY-NC-4.0](https://github.com/DepthAnything/Depth-Anything-V2#license) | Red | **no** | `perceptos[noncommercial]` | As V2 Small; the Base weights themselves are non-commercial |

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
`models list|pull|path|verify`, `serve`, `run` (a [pipeline](#pipelines)),
`pipelines`.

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

Quota and rate-limit units are reserved before a call and **refunded if it fails**.

## Errors

All errors subclass `PerceptosError` (`perceptos.foundation.errors`): `ValidationError` (with `UnsupportedMediaTypeError` and `InputTooLargeError`),
`InvalidApiKeyError`, `AccessDeniedError` (`QuotaExceededError`, `RateLimitedError`,
`NoncommercialModelError`), `BackendUnavailableError`, `ModelDownloadError`, `AdapterError`,
`MeteringUnavailableError`, `InferenceTimeoutError`.

## Development

```bash
pip install -e ".[dev,server]"
pytest                     # offline: fake model runners; downloads are blocked
ruff check src tests
mypy
```

Real-model tests live in `tests/integration/real/` and run with `-m integration`. Backend
plugins register through the `perceptos.backends` entry-point group
([docs/plugins.md](https://github.com/Mashintoch/perceptos/blob/main/docs/plugins.md)).

## Status and known limits

- Pose: MediaPipe's pose model is single-person, so multi-person pose runs it on square crops
  around each RF-DETR person box (falling back to a tight crop). People facing away, far off,
  small or occluded are often returned with `pose: null` (see [Response schema](#response-schema)).
  Google lists multiple people as out of the model's scope, so treat it as best-effort.
- The classify label list is version 1 (514 in-house labels; target about 1,000).
- SigLIP runs in fp32: the published int8 towers lost too much (image embeddings 0.69-0.92
  cosine to fp32, the top label changed on 2 of 3 bench photos; text embeddings down to
  0.84). fp32 is slower on a laptop: about 380 ms per image (vs 320 ms int8) and 420 ms to
  embed 3 custom labels (vs 300 ms; cached after).
- SigLIP memory. The text tower (1.13 GB, 786 MB of it the 256k-token embedding table) loads
  only for custom labels: the fixed labels and moderation prompts are embedded once by
  `perceptos models pull` and cached. When it loads, the table is a memory-mapped `.npy`
  (split from the pinned file once, bit-identical outputs), so only the rows used are read.
  Measured on a laptop, every default model in one process, every task run once: peak RAM
  2.8 GB with the whole text tower resident, **1.5 GB** now, 1.8 GB after a custom-label
  request. Text tower alone: +1,103 MB at load before, +355 MB now. A float16 text tower
  also passed (cosine >= 0.999998 on 551 prompts) but used twice the RAM of the split, so it
  is not used. Disk: the split adds 1.13 GB next to the original file.
- Moderation is beta and its shipped thresholds are uncalibrated placeholders (see above).
- Model downloads don't retry or resume: a dropped connection discards the partial file
  (it never reaches the cache) and the next call starts that file again. On a slow or flaky
  link, run `perceptos models pull` until it completes; SigLIP's text tower is 1.1 GB.
- No request idempotency store, admission queue, CORS or OpenAPI snapshot yet.
- Video URLs (`Video.from_url`, `stream`) skip the SSRF checks; accept them only from trusted callers.

## Migrating from horasis

| Before | After |
|---|---|
| `pip install horasis`, `import horasis` | `pip install perceptos`, `import perceptos` |
| `horasis …` CLI | `perceptos …` |
| `HORASIS_*` env vars | `PERCEPTOS_*` |
| `HorasisError` | `PerceptosError` |
| Cache `…/horasis` | Cache `…/perceptos` (new models; nothing to migrate) |
| Ultralytics default | ONNX Runtime / MediaPipe defaults; YOLO via `perceptos[ultralytics]` |
| `estimate_demographics` on detect | Removed; `perceptos[deepface]` → `perceptos.backend.restricted.deepface` |
| segment/pose cost 2 | 1 (credits file) |

`horasis` 2.0.0, the last horasis release, is a shim: it installs perceptos, and
`import horasis`, the `horasis` command, `HorasisError` and `HORASIS_*` variables keep
working with a `FutureWarning`. perceptos itself reads only `PERCEPTOS_*`. Pin `horasis<2`
to keep the old models.

## License

Apache-2.0. Model weights have their own licences; see
[docs/MODEL_LICENCES.md](https://github.com/Mashintoch/perceptos/blob/main/docs/MODEL_LICENCES.md).
