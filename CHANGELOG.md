# Changelog

All notable changes to perceptos (formerly horasis) are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.1.1] - 2026-12-29

### Added

- The model registry records our ONNX conversions of `blazeface-full-range` and
  `mediapipe-pose-full` as `onnx_files`, for runtimes without MediaPipe. The Python engine doesn't
  use them: it downloads and runs the same MediaPipe files as before, with the same results.
- `scripts/export/convert_mediapipe.py` builds and checks those conversions.

## [1.1.0] - 2026-12-27

### Added

- `perceptos.tracking`: multi-object tracking and counting for video, with numpy only.
  `ByteTracker` gives detections stable ids, following the ByteTrack paper but timed in seconds, so
  frames may be sampled irregularly. `LineCounter` counts tracks crossing a `Line` in each
  direction; `ZoneCounter` counts tracks in a `Zone` and how long they stay. All three can be
  saved and restored as JSON. [docs/tracking.md](docs/tracking.md) specifies the exact algorithm
  for ports to other languages, with golden cases in `tests/fixtures/tracking/`.
- `perceptos.foundation.frames.sample_frames`: frames of a local video by frames per second (from
  the file's timestamps) or every Nth, with limits on frames yielded and decoded; and
  `probe_video`: size, frame rate, length and codec.
- `perceptos.foundation.imaging.download_video_url`: streams a video URL to a file, with the same
  checks as `fetch_video_url` and a limit on the whole download, the new
  `InputPolicy.video_download_timeout_seconds` (default 300).
- `detect_video` works with every detection backend, the default one included, not only
  Ultralytics. New options: `fps=`, `track=True` (adds `track_id`, `age_s` and `hits` to tracked
  detections) and `options=` for the backend.

### Changed

- Video URLs read by `Client.detection.stream`, `perceptos.viz` and the Ultralytics backend are
  streamed to disk instead of held in memory, must finish downloading within
  `video_download_timeout_seconds`, and fail if the connection ends early.

## [1.0.2] - 2026-12-21

### Security

- Video URLs now get the same SSRF checks as image URLs: only public addresses, the
  connection pinned to the checked IP, every redirect re-checked, no credentials in the
  URL, and the host allow and deny lists. Before, OpenCV and Ultralytics opened video URLs
  themselves and `Video.from_url` probed them with plain `urllib`, so a caller could reach
  private or internal addresses. A video URL is now downloaded first (at most the new
  `InputPolicy.max_video_bytes`, default 500 MB) and decoded from a temporary file. This
  covers `Client.detection.stream`, `detect_video`, `detect_video_and_annotate`,
  `Video.from_url` and `perceptos.viz`.
- `detect_video` and `detect_video_and_annotate` now need `Config.inputs.allow_urls` for a
  URL string, like images and `stream` already did. A `Video` built with `Video.from_url`
  is still accepted without it, but is downloaded under the same checks.
- `Video.from_url` accepts only http(s) URLs, even with `verify=False`.

### Documentation

- README rewritten: every code example and CLI line checked against the code, all links
  absolute so they work on PyPI, and the horasis migration steps listed in full.

### Removed

- The planned `horasis` 2.0.0 compatibility shim (described under 1.0.0) will not be
  released. Migrate by replacing `horasis` with `perceptos`; see the README.

## [1.0.1] - 2026-12-20

### Documentation

- Rewritten README; CONTRIBUTING added. Long reference material moved to `docs/`
  (`usage.md`, `pipelines.md`, `server.md`; the per-model table is now in
  `MODEL_LICENCES.md`).

## [1.0.0] - 2026-12-20

The first release of **perceptos** (PerceptOS Engine), the successor to horasis 1.0.1.
Releases up to 1.0.1 below were published as `horasis`.

### Changed

- Renamed horasis to **perceptos**: the distribution, the import name, the CLI
  (`perceptos`), the cache directory (`…/perceptos`) and the environment variables
  (`PERCEPTOS_*`). perceptos itself contains no horasis compatibility code; a separate,
  final `horasis` 2.0.0 release is a shim that installs perceptos, re-exports it on
  `import horasis` with a `FutureWarning`, keeps `HorasisError` and the `horasis` command,
  and copies `HORASIS_*` variables to `PERCEPTOS_*`.
- Python 3.11 to 3.14 (3.10 reached end of life in October 2026), tested on Linux, Windows
  and macOS.
- Default models changed (see Added); results differ from horasis 1.x.
- Bytes that aren't an image at all now raise `UnsupportedMediaTypeError` (HTTP 415
  `unsupported_media_type`); a corrupt or truncated file of a supported type stays a
  `ValidationError` (422) that names the format. Decode errors no longer include Python
  object reprs.
- The pipeline JSON Schema `$id` is `https://perceptos.mashintoch.com/schemas/pipeline.v1.json`.
- Runtime dependencies have upper bounds below their next major version.
- SigLIP's tokenizer works with tokenizers 1.x, which removed `Tokenizer.encode_batch`,
  `enable_padding` and `enable_truncation` in favour of `compile()`, as well as 0.x; both
  give identical token ids.

### Known limitations

- Model downloads don't retry or resume; a dropped connection discards the partial file.

### Added

- Model registry (`perceptos.models`): one entry per model with its task, licence class
  (green/amber/red), licence and source URLs, SHA-256 pins and a `commercial_safe` flag.
  Weights download on first use into `<cache>/<model id>/` and are checked against their
  SHA-256 (downloads atomically; cached files re-hashed once per process). Weights are never
  committed. `perceptos models list|pull|path|verify` show and manage them.
- `scripts/export/`: our own ONNX exports of RF-DETR, RF-DETR-Seg and Marqo NSFW-384, with a
  torch-vs-ONNX parity check and a NOTICE file. The exports are hosted at
  `https://perceptos-models.mashintoch.com/<id>/<sha256>/model.onnx` beside their NOTICE and LICENSE, and download
  like every other model. `scripts/check_model_urls.py` checks every registry URL against
  its SHA-256.
- Default models per docs/MODEL_LICENCES.md, on ONNX Runtime and MediaPipe only (no torch in
  the base install): detect RF-DETR Nano, classify SigLIP 2 (fixed in-house label list or custom
  labels), OCR PP-OCRv5 mobile (RapidOCR), faces BlazeFace full-range, moderate Marqo NSFW-384 +
  SigLIP 2 categories, pose MediaPipe Full (33 keypoints), segment RF-DETR-Seg Nano, and the new
  **depth** task (Depth Anything V2 Small). They run in the `perceptos` backend (`DefaultBackend`).
- Labelled extras for restricted models, each warning when loaded: `perceptos[ultralytics]`,
  `[deepface]`, `[insightface]` (new adapter), `[yunet]`, `[noncommercial]`.
- `Engine`: local inference with no API keys, plus module-level `perceptos.detect`, `classify`,
  `ocr`, `faces`, `moderate`, `pose`, `segment` and `depth`. Every result follows the versioned
  response schema (`schema_version: "1"`): the envelope (`task`, `backend`, `model {id, licence,
  class}`, `latency_ms`, `image {width, height}`, `request_id`, `credits`) plus the task's items.
- Inputs: file path, bytes/upload, PIL, numpy, base64 (`image_base64=` or a `data:image/...;base64,`
  string) and URLs (`image_url=`, opt-in: timeout, size limit, private/reserved IPs blocked).
  EXIF orientation is applied. HEIC/HEIF is accepted (decode only) through pillow-heif.
- Per-call moderation `thresholds`. Errors for unsupported formats (`UnsupportedMediaTypeError`)
  and oversized inputs (`InputTooLargeError`), both `ValidationError` subclasses.
- CLI image commands run through `Engine`: new `depth` command, `--model` and `--options`.
- `perceptos serve` (FastAPI) on `Engine`: `/v1/detect`, `/v1/classify`, `/v1/ocr`,
  `/v1/faces` (`/v1/face` alias), `/v1/moderate`, `/v1/pose`, `/v1/segment`, `/v1/depth`,
  `/v1/models` and `/health`. Multipart (`image` file, `options`, `model`) or JSON
  (`image_url` / `image_base64`). Responses carry `request_id` and `credits`, plus `X-Request-Id`.
  Keys are optional: without `--keys-file`/`PERCEPTOS_API_KEY` the server needs none.
- Pluggable metering (`perceptos.access.metering.Meter`): `reserve(cost)` before inference,
  `commit` after success, `release` on any failure, timeout or cancellation. The default
  `NullMeter` is a no-op; `QuotaMeter` maps local keys/tiers/quotas onto it. Inference runs
  with a timeout (504, credits released).
- Credit costs come from `perceptos/config/credits.yaml` (or `--credits-file` /
  `PERCEPTOS_CREDITS_FILE`). Interim values: 1 per call; ocr, moderate and depth 2.
- The server refuses `commercial_safe=False` models (403, and at startup for a default)
  unless `PERCEPTOS_ALLOW_NONCOMMERCIAL=1`.
- **Declarative pipelines (v1.5)** (`perceptos.pipelines`): a YAML/JSON spec chains tasks with
  crops from earlier detections (`crops: {from, filter, padding}`), region filters (classes,
  min score, min area, top-k), conditions (`when`: `flagged`, `present`, `all`/`any`/`not`),
  transforms (`blur`, `redact`, `resize`, `crop`) and output selection with an optional
  annotated image. Inputs are media-typed (image, video, audio, document, text) and step
  types declare what they accept, so new task types plug in with `register_step_type`
  without changing the format; only image pipelines run today. The shape is the published
  JSON Schema `perceptos/pipelines/schema/pipeline.v1.json` (`perceptos pipelines schema`);
  semantic checks report every error with its path. Limits against fan-out: max steps,
  crops per step and model calls (`PERCEPTOS_PIPELINE_MAX_*`; a spec can only lower them).
  Boxes are always in input pixels.
- `perceptos run PIPELINE IMAGE [--out result.json] [--annotated out.png]`,
  `perceptos pipelines schema|validate|plan`, and `Pipeline.from_file(...).run(image)`
  (also `perceptos.Pipeline`). Models load once and are shared by all steps.
- `POST /v1/pipelines/run`: a spec inline (JSON object or YAML/JSON text) or by `name` from
  the pipelines folder (`$PERCEPTOS_PIPELINES_DIR`, default `./pipelines`). Metering reserves
  the worst case (`Pipeline.plan()`, capped by the limits), commits the credits used and
  releases the rest; a failed step releases everything and the error names the `step`.
  `MeterRequest.tasks` lists the steps' tasks; `Meter.commit` with less than the reservation
  releases the difference (documented; `QuotaMeter` refunds it).
- Examples in `examples/pipelines/`: `plate-blur`, `people-pose`, `store-shelf`, `safe-upload`.

### Changed (server)

- Failed calls are no longer charged: `requires_access` refunds quota and rate-limit units when
  the call raises (it used to charge before inference and never refund).
- segment and pose cost 1 (was 2), matching the site.
- classify: `mode="softmax"` (choose-one, the default) or `mode="sigmoid"` (SigLIP's native,
  independent per-label probabilities); the response says which in `mode`.
- pose: every detected person is returned; people the pose model can't pose have
  `pose: null` and a `reason` (`not_found`, `too_small`). `pose.source` says which crop worked.
- moderate is **beta** (`beta: true` in responses). Thresholds live in
  `config/moderation.yaml` (or `PERCEPTOS_MODERATION_FILE`); `thresholds_calibrated` reports
  whether they were calibrated. `scripts/calibrate/moderation.py` reports precision and recall
  per threshold on your labelled images and writes that file.
- `perceptos models pull [--all|<id>]` downloads, verifies and prepares models (label
  embeddings precomputed). Our RF-DETR, RF-DETR-Seg and Marqo exports are pinned (SHA-256 and
  size); `scripts/export/parity.py` checks them against the PyTorch originals.
- SigLIP 2 (classify and the moderation categories) runs on the fp32 vision and text
  towers (pinned SHA-256 and size), replacing the int8 exports, which measured 0.69-0.92 image
  embedding cosine and down to 0.84 text embedding cosine against fp32. Cached label
  embeddings are now keyed by the text tower's SHA-256, so switching towers recomputes them.
- SigLIP memory: the text tower loads lazily. The fixed-label and moderation-prompt embeddings
  are cached by `perceptos models pull`, so default classify and moderate calls never load it;
  only custom labels do. Its 256k-token embedding table (786 MB) is moved out of the ONNX file
  into a memory-mapped `.npy` (derived once from the pinned file, no `onnx` dependency), so the
  OS pages in only the rows used. Outputs are bit-identical to the fp32 file on all 551 prompts.
  Peak RAM with every default loaded in one process and every task run once: 2.8 GB before,
  1.5 GB after (1.8 GB after a custom-label request).
- `perceptos serve` runs ONE process holding every model, with an inference thread pool
  (`PERCEPTOS_THREADS`) and a concurrency limit (`PERCEPTOS_MAX_CONCURRENCY`, `--concurrency`;
  default half the CPUs, 1 to 4); requests over the limit wait for a slot. `serve` sets
  `PERCEPTOS_ORT_THREADS` to CPUs / concurrency. `/health` reports the process and its limit.

### Removed

- Demographics (age/gender) from detect: the `estimate_demographics` option is gone from the
  client, the Ultralytics adapter and the server. `face_estimate` stays in the detect JSON and is
  always `null`. DeepFace lives on only as `perceptos.backend.restricted.deepface` in the
  `[deepface]` extra.
- Ultralytics is no longer the default backend (`default_backend: perceptos`).
- `perceptos serve --workers` (and `WEB_CONCURRENCY`): each worker process loaded its own copy
  of every model. Use one process with `--concurrency`, and more machines to scale out.

## horasis 1.0.1 - 2026-10-19

The last horasis release before the rename (`pip install "horasis<2"`).

First public release.

### Capabilities

- Object detection, classification, segmentation and pose estimation with
  Ultralytics, plus ONNX Runtime for detection and classification.
- OCR with EasyOCR or Tesseract.
- Face detection with YuNet. It returns boxes and landmarks and does no recognition.
- Content moderation with transformers.
- A remote backend, so one horasis instance can call another over HTTP.

### Access control

- Hashed API keys with expiry, revocation and scopes.
- Tiers with quotas and per-minute rate limits.
- Quota and rate-limit storage in memory, SQLite or Redis.
- `client.usage()` for per-key usage reports.

### Everything else

- Sync and async clients, batch methods and video streaming.
- Accepts file paths, bytes, PIL images and numpy arrays. URL inputs are off by
  default and protected against SSRF when enabled.
- Results can be filtered, drawn on images, and exported to JSON or COCO.
- Backend routing with fallbacks, and third-party backends through plugins.
- `horasis` CLI, HTTP server, and a `horasis models` command for downloading
  model files.
- Lifecycle hooks and optional OpenTelemetry support.