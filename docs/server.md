# HTTP server: `perceptos serve`

```bash
pip install "perceptos[server]"
perceptos models pull                     # download, verify and prepare the default models
perceptos serve --host 127.0.0.1 --port 8000
curl -F image=@bus.jpg -F options='{"conf": 0.4}' http://127.0.0.1:8000/v1/detect
curl -H "Content-Type: application/json" -d '{"image_url": "https://example.com/a.jpg"}' \
     http://127.0.0.1:8000/v1/classify    # needs --allow-urls
```

## Endpoints

| Endpoint | |
|---|---|
| `POST /v1/detect`, `/v1/classify`, `/v1/ocr`, `/v1/faces` (alias `/v1/face`), `/v1/moderate`, `/v1/pose`, `/v1/segment`, `/v1/depth` | Inference. Multipart (`image` file, `options` JSON, optional `model`) or JSON (`image_url` / `image_base64`, `options`, `model`) |
| `POST /v1/pipelines/run` | A [pipeline](pipelines.md): `pipeline` (the spec as a JSON object, or YAML/JSON text) or `name` (a spec in `$PERCEPTOS_PIPELINES_DIR`, default `./pipelines`; `--pipelines-dir`), plus the image fields above and optional `annotated` (a base64 PNG in `annotated_image`). Invalid specs: 422 `invalid_pipeline` with `errors: [{path, message}]` |
| `GET /v1/models` | Every registered model: licence, class, `commercial_safe`, default, whether this server serves it |
| `GET /health` | Liveness, version, schema version |
| `GET /usage`, `/v1/usage` | Quota left (only with API keys) |

Responses use the [v1 response schema](usage.md#response-schema).

## Errors

Errors are `{"error": {"type", "message", "request_id", ...}}`: 401 key problems, 403
forbidden (including a non-commercial model), 404 unknown task, 413 too large, 415
unsupported format, 422 invalid input or options, 429 quota/rate limit (`Retry-After`),
500 inference error, 503 `model_unavailable` / `metering_unavailable`, 504 timeout.

## Behaviour

- API keys are optional. Without `--keys-file` or `PERCEPTOS_API_KEY`, the server needs no
  key; bind it to localhost or put it behind your own auth. With keys, the local tiers,
  quotas and rate limits apply (see [`Client`](usage.md#local-api-keys-and-quotas-client)).
- Metering. Each request that passes validation calls `meter.reserve(cost)`, then `commit`
  after success or `release` on any failure, timeout or cancellation, so failed calls cost
  nothing. The default `NullMeter` does nothing. Plug in your own with
  `perceptos.server.create_app(engine, meter=MyMeter())` (a
  `perceptos.access.metering.Meter`; methods may be sync or async).
- Credits per task come from [`credits.yaml`](../src/perceptos/config/credits.yaml)
  (override: `--credits-file` or `PERCEPTOS_CREDITS_FILE`). Interim values: 1 per call; ocr,
  moderate and depth 2. They are reported in each response's `credits` and passed to the
  meter.
- Licences. The server refuses any model with `commercial_safe=False` (403 per request;
  startup fails if one is configured as a default) unless `PERCEPTOS_ALLOW_NONCOMMERCIAL=1`.
- Pipeline metering. `/v1/pipelines/run` reserves the worst case (`Pipeline.plan()`), then
  commits the credits actually used, which releases the rest. If a step fails, everything
  is released and the error names the step (`"step": "text"`), with the status of the
  step's own error.
- One process. `perceptos serve` runs one process that holds every model, loaded once and
  shared by all requests. Inference runs in a dedicated thread pool (`PERCEPTOS_THREADS`,
  default: the concurrency); at most `PERCEPTOS_MAX_CONCURRENCY` requests (`--concurrency`;
  default half the CPUs, 1 to 4) run models at once and the rest wait for a slot (the wait
  counts towards the timeout). ONNX Runtime releases the GIL, so the threads run in
  parallel, and `serve` sets `PERCEPTOS_ORT_THREADS` to CPUs / concurrency. There is no
  `--workers`: several worker processes would each load their own copy of every model.
  Scale out with more machines (share quotas through `--redis-url`).
- Timeouts: 15 s per task call, 60 s per pipeline (`create_app(inference_timeout=...,
  pipeline_timeout=...)`). `--warm-up` loads the default models before serving.
