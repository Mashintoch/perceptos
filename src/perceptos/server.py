"""HTTP server: ``perceptos serve`` (extra: ``perceptos[server]``).

Endpoints:

* ``GET  /health``: liveness, version and response-schema version (no auth).
* ``GET  /v1/models``: the registry with licence class, ``commercial_safe`` and whether
  this server will serve each model.
* ``POST /v1/{task}`` for ``detect classify ocr faces moderate pose segment depth``
  (``/v1/face`` is an alias of ``/v1/faces``). Input, one of:

  - ``multipart/form-data`` with an ``image`` file (or ``image_url`` / ``image_base64``
    fields), plus optional ``options`` (a JSON object) and ``model`` (a registry id);
  - ``application/json`` ``{"image_url" | "image_base64": ..., "options": {...}, "model": ...}``.

* ``GET  /usage`` and ``/v1/usage``: quota left, when the server checks API keys.

Every inference request: validate the key (if keys are configured) → parse and decode
the input (bad input is a 4xx and costs nothing) → refuse a model that is not
commercial-safe unless ``PERCEPTOS_ALLOW_NONCOMMERCIAL=1`` → ``meter.reserve(cost)`` →
inference (in a thread, with a timeout) → ``meter.commit`` on success or
``meter.release`` on any failure, timeout or cancellation. The default meter is a
no-op, so self-hosters pay nothing; PerceptOS Cloud plugs its own in through
``create_app(meter=...)``. Credit costs come from ``credits.yaml``.

* ``POST /v1/pipelines/run``: a declarative pipeline (`perceptos.pipelines`), inline
  (``pipeline``: the spec as a JSON object or YAML/JSON text) or by ``name`` from the
  pipelines folder (``$PERCEPTOS_PIPELINES_DIR``, default ``./pipelines``), on one image
  (same input fields as above; ``annotated: true`` adds a base64 PNG). Metering reserves the
  worst case (`Pipeline.plan`: every step runs and every crop step gets its maximum crops,
  capped by the limits), commits the credits actually used (the rest is released) and,
  if any step fails, releases everything and answers with the failed ``step``.

Responses are the engine's v1 result JSON plus ``request_id`` and ``credits``.
Errors are ``{"error": {"type", "message", "request_id", ...}}``.

Process model: ONE process holds every model, loaded once and shared by all requests.
Inference runs in a dedicated thread pool (``PERCEPTOS_THREADS``) and at most
``PERCEPTOS_MAX_CONCURRENCY`` requests run models at the same time; the others wait for a
slot (the wait counts towards the timeout). ONNX Runtime releases the GIL, so threads run in
parallel. Do not run several worker processes: each would load its own copy of every model
(about 1.5 GB with the defaults). Scale out with more machines instead.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import json
import logging
import math
import os
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from perceptos import __version__, models
from perceptos.access.metering import Meter, MeterRequest, NullMeter, QuotaMeter, Reservation
from perceptos.access.principal import Principal
from perceptos.api.client import Client
from perceptos.api.engine import Engine, parse_task
from perceptos.backend.default_backend import check_options
from perceptos.foundation.config import load_credit_costs
from perceptos.foundation.env import flag, getenv
from perceptos.foundation.errors import (
    AccessDeniedError,
    AdapterError,
    BackendUnavailableError,
    ConfigurationError,
    ExpiredApiKeyError,
    InferenceTimeoutError,
    InputTooLargeError,
    InvalidApiKeyError,
    MeteringUnavailableError,
    ModelDownloadError,
    NoncommercialModelError,
    PerceptosError,
    QuotaExceededError,
    RateLimitedError,
    RevokedApiKeyError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from perceptos.foundation.schemas import SCHEMA_VERSION, Task

try:
    from fastapi import FastAPI, Header, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError("perceptos.server needs FastAPI: pip install 'perceptos[server]'") from exc

logger = logging.getLogger(__name__)

#: Back-compat name for the oversized-upload error.
UploadTooLargeError = InputTooLargeError

DEFAULT_INFERENCE_TIMEOUT = 15.0
DEFAULT_PIPELINE_TIMEOUT = 60.0


def serving_defaults() -> dict[str, int]:
    """Concurrency settings for the one server process, from the environment.

    * ``PERCEPTOS_MAX_CONCURRENCY``: requests running models at once (default: half the
      logical CPUs, 1 to 4).
    * ``PERCEPTOS_THREADS``: inference thread-pool size (default: the concurrency).
    * ``PERCEPTOS_ORT_THREADS``: ONNX Runtime intra-op threads per call (default, set by
      ``perceptos serve``: CPUs / concurrency, so concurrent calls do not oversubscribe).
    """
    cpus = os.cpu_count() or 2
    concurrency = int(getenv("MAX_CONCURRENCY", "0") or 0) or max(1, min(4, cpus // 2))
    threads = int(getenv("THREADS", "0") or 0) or concurrency
    ort_threads = int(getenv("ORT_THREADS", "0") or 0) or max(1, cpus // concurrency)
    return {"max_concurrency": concurrency, "threads": max(threads, concurrency), "ort_threads": ort_threads}
ROUTE_TASKS = ("detect", "classify", "ocr", "faces", "face", "moderate", "pose", "segment", "depth")


class CreditCosts:
    """Credits per task, from a credits file (default: the packaged ``credits.yaml``)."""

    def __init__(self, costs: dict[str, int] | None = None) -> None:
        self._costs = dict(costs) if costs is not None else load_credit_costs(getenv("CREDITS_FILE"))

    @classmethod
    def from_file(cls, path: str) -> CreditCosts:
        return cls(load_credit_costs(path))

    def cost_for(self, task: str) -> int:
        return self._costs.get(task, self._costs.get("default", 1))

    def as_dict(self) -> dict[str, int]:
        return dict(self._costs)


def parse_options(task: str, raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Parse and validate ``options`` for `task` (a JSON string or an object)."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            options = json.loads(raw)
        except ValueError as exc:
            raise ValidationError(f"options is not valid JSON: {exc}") from exc
    else:
        options = raw
    if not isinstance(options, dict):
        raise ValidationError("options must be a JSON object")
    options = dict(options)
    thresholds = options.pop("thresholds", None) if task == "moderate" else None
    checked = check_options(task, options)
    if thresholds is not None:
        if not isinstance(thresholds, dict) or not all(
            isinstance(k, str) and isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1
            for k, v in thresholds.items()
        ):
            raise ValidationError("thresholds must map category names to numbers between 0 and 1")
        checked["thresholds"] = thresholds
    return checked


# ------------------------------------------------------------------- errors
def _error(status: int, kind: str, message: str, request_id: str | None = None, **extra: Any) -> JSONResponse:
    headers = {}
    retry_after = extra.get("retry_after")
    if retry_after is not None:
        headers["Retry-After"] = str(max(1, math.ceil(retry_after)))
    if request_id:
        headers["X-Request-Id"] = request_id
        extra["request_id"] = request_id
    return JSONResponse({"error": {"type": kind, "message": message, **extra}}, status_code=status, headers=headers)


def error_response(exc: BaseException, request_id: str | None = None) -> JSONResponse:
    """Map an exception to the wire error format."""
    from perceptos.pipelines import PipelineStepError, PipelineValidationError

    rid = request_id
    if isinstance(exc, PipelineStepError):
        inner = error_response(exc.cause, rid)
        body = json.loads(bytes(inner.body))
        if isinstance(exc.cause, PerceptosError):
            body["error"]["message"] = exc.message
        else:
            body["error"]["message"] = f"pipeline step {exc.step!r} failed: internal error"
        body["error"]["step"] = exc.step
        return JSONResponse(body, status_code=inner.status_code, headers=dict(inner.headers))
    if isinstance(exc, PipelineValidationError):
        return _error(422, "invalid_pipeline", exc.message, rid, errors=exc.errors)
    message = exc.message if isinstance(exc, PerceptosError) else "Internal server error"
    if isinstance(exc, ExpiredApiKeyError):
        return _error(401, "expired_api_key", message, rid)
    if isinstance(exc, RevokedApiKeyError):
        return _error(401, "revoked_api_key", message, rid)
    if isinstance(exc, InvalidApiKeyError):
        return _error(401, "invalid_api_key", message, rid)
    if isinstance(exc, QuotaExceededError):
        return _error(
            429, "quota_exceeded", message, rid, limit=exc.limit, used=exc.used,
            window_seconds=exc.window_seconds, scope=exc.scope, retry_after=exc.retry_after,
        )
    if isinstance(exc, RateLimitedError):
        return _error(429, "rate_limited", message, rid, limit=exc.limit, scope=exc.scope, retry_after=exc.retry_after)
    if isinstance(exc, AccessDeniedError):
        return _error(403, "forbidden", message, rid)
    if isinstance(exc, InputTooLargeError):
        return _error(413, "too_large", message, rid)
    if isinstance(exc, UnsupportedMediaTypeError):
        return _error(415, "unsupported_media_type", message, rid)
    if isinstance(exc, ValidationError):
        return _error(422, "invalid_request", message, rid)
    if isinstance(exc, InferenceTimeoutError):
        return _error(504, "timeout", message, rid)
    if isinstance(exc, MeteringUnavailableError):
        return _error(503, "metering_unavailable", message, rid)
    if isinstance(exc, ModelDownloadError):
        return _error(503, "model_unavailable", message, rid)
    if isinstance(exc, BackendUnavailableError):
        return _error(501, "backend_unavailable", message, rid)
    if isinstance(exc, AdapterError):
        return _error(500, "adapter_error", message, rid)
    return _error(500, "internal_error", message, rid)


async def _call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Await `fn` if it is a coroutine function, else run it in the thread pool."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    result = await run_in_threadpool(fn, *args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


# ---------------------------------------------------------------------- app
def create_app(
    target: Engine | Client | None = None,
    *,
    meter: Meter | None = None,
    costs: CreditCosts | None = None,
    allow_noncommercial: bool | None = None,
    inference_timeout: float = DEFAULT_INFERENCE_TIMEOUT,
    pipeline_timeout: float = DEFAULT_PIPELINE_TIMEOUT,
    max_concurrency: int | None = None,
    threads: int | None = None,
    pipelines_dir: str | Path | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Args:
        target: An `Engine` (no API keys) or a `Client` (local API keys, tiers, quotas and
            rate limits, which then act as the meter). Default: ``Engine()``.
        meter: Credit metering. Default: `NullMeter` for an engine, `QuotaMeter` for a client.
        costs: Credits per task. Default: ``$PERCEPTOS_CREDITS_FILE`` or the packaged file.
        allow_noncommercial: Serve models with ``commercial_safe=False``. Default:
            ``PERCEPTOS_ALLOW_NONCOMMERCIAL=1``.
        inference_timeout: Seconds before a call fails with 504 (credits released).
        pipeline_timeout: The same for ``/v1/pipelines/run``.
        max_concurrency / threads: See `serving_defaults` (default: from the environment).
        pipelines_dir: Folder of named pipelines (default: ``$PERCEPTOS_PIPELINES_DIR`` or
            ``./pipelines``).

    Raises:
        ConfigurationError: if a task's configured default model is not commercial-safe
            and non-commercial models are not allowed.
    """
    client = target if isinstance(target, Client) else None
    if client is not None:
        engine = Engine(config=client.config, registry=client.registry, hooks=client.hooks)
        access = client._access  # pylint: disable=protected-access
    else:
        engine = target if isinstance(target, Engine) else Engine()
        access = None
    meter = meter or (QuotaMeter(access) if access is not None else NullMeter())
    costs = costs or CreditCosts()
    allow_nc = flag("ALLOW_NONCOMMERCIAL") if allow_noncommercial is None else allow_noncommercial

    if not allow_nc:
        for task in Task:
            try:
                spec = engine.model_spec(task)
            except PerceptosError:
                continue
            if spec is not None and not spec.commercial_safe:
                raise ConfigurationError(
                    f"the default model for {task.value!r} is {spec.id!r} ({spec.licence}), which is not "
                    "commercial-safe; set PERCEPTOS_ALLOW_NONCOMMERCIAL=1 to serve it"
                )

    defaults = serving_defaults()
    concurrency = max_concurrency or defaults["max_concurrency"]
    pool = ThreadPoolExecutor(max_workers=max(threads or defaults["threads"], concurrency),
                              thread_name_prefix="perceptos-infer")
    slots = asyncio.Semaphore(concurrency)
    named_dir = Path(pipelines_dir or getenv("PIPELINES_DIR") or "pipelines")

    async def _in_pool(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run blocking model work in the inference pool, under the concurrency limit."""
        async with slots:
            return await asyncio.get_running_loop().run_in_executor(pool, functools.partial(fn, *args, **kwargs))

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="PerceptOS Engine", version=__version__, docs_url=None, redoc_url=None, lifespan=_lifespan)
    app.state.engine = engine
    app.state.max_concurrency = concurrency
    app.state.inference_pool = pool
    app.state.meter = meter
    app.state.costs = costs

    @app.exception_handler(PerceptosError)
    async def _handle_perceptos_error(request: Request, exc: PerceptosError) -> JSONResponse:
        return error_response(exc, getattr(request.state, "request_id", None))

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return error_response(exc, getattr(request.state, "request_id", None))

    @app.middleware("http")
    async def _headers(request: Request, call_next: Callable[..., Any]) -> Any:
        rid = _new_request_id()
        request.state.request_id = rid
        response = await call_next(request)
        response.headers.setdefault("X-Request-Id", rid)
        response.headers["PerceptOS-Version"] = __version__
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "process": {"pid": os.getpid(), "max_concurrency": concurrency},
            "schema_version": SCHEMA_VERSION,
            "tasks": [t.value for t in Task],
            "backends": {
                name: sorted(p.value for p in engine.registry.get(name).supported_tasks)
                for name in engine.registry.names()
            },
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        defaults = set(models.DEFAULTS.values())
        return {
            "models": [
                {**spec.to_dict(), "default": spec.id in defaults, "served": spec.commercial_safe or allow_nc}
                for spec in models.REGISTRY.values()
            ]
        }

    def _principal(x_api_key: str | None) -> Principal | None:
        if access is None:
            return None
        if not x_api_key:
            raise InvalidApiKeyError("missing X-API-Key header")
        return access.validator.validate(x_api_key)

    if access is not None:

        @app.get("/usage")
        @app.get("/v1/usage")
        def usage(x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
            principal = _principal(x_api_key)
            assert principal is not None and access is not None
            return access.usage(principal).model_dump(mode="json")

    async def _read_inputs(request: Request) -> dict[str, Any]:
        limit = engine.config.inputs.max_bytes
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("application/json"):
            raw = await request.body()
            if len(raw) > limit * 4 // 3 + 65536:
                raise InputTooLargeError(f"request body exceeds the {limit}-byte image limit")
            try:
                body = json.loads(raw or b"{}")
            except ValueError as exc:
                raise ValidationError(f"body is not valid JSON: {exc}") from exc
            if not isinstance(body, dict):
                raise ValidationError("body must be a JSON object")
            return {
                "image": None,
                "image_url": body.get("image_url"),
                "image_base64": body.get("image_base64"),
                "options": body.get("options"),
                "model": body.get("model"),
                "backend": body.get("backend"),
                "pipeline": body.get("pipeline"),
                "name": body.get("name"),
                "annotated": body.get("annotated"),
            }
        if not ctype.startswith("multipart/form-data"):
            raise ValidationError("send multipart/form-data with an `image` file, or a JSON body")
        form = await request.form()
        upload = form.get("image")
        data: bytes | None = None
        if upload is not None and not isinstance(upload, str):
            data = await upload.read(limit + 1)
            if len(data) > limit:
                raise InputTooLargeError(f"upload exceeds the {limit}-byte limit")
        elif isinstance(upload, str) and upload:
            raise ValidationError("`image` must be a file; use image_url or image_base64 for text")

        def text(name: str) -> str | None:
            value = form.get(name)
            return value if isinstance(value, str) and value != "" else None

        return {
            "image": data,
            "image_url": text("image_url"),
            "image_base64": text("image_base64"),
            "options": text("options"),
            "model": text("model"),
            "backend": text("backend"),
            "pipeline": text("pipeline"),
            "name": text("name"),
            "annotated": (text("annotated") or "").lower() in ("1", "true", "yes") or None,
        }

    @app.post("/v1/pipelines/run")
    async def run_pipeline(request: Request, x_api_key: str | None = Header(default=None)) -> Any:
        from perceptos.pipelines import (
            Pipeline,
            PipelineLimits,
            PipelineValidationError,
            find_named,
            load_spec,
        )

        rid: str = request.state.request_id
        principal = _principal(x_api_key)
        inputs = await _read_inputs(request)
        raw, name = inputs["pipeline"], inputs["name"]
        if (raw is None) == (name is None):
            raise ValidationError("give exactly one of `pipeline` (the spec) or `name`")
        if name is not None:
            if not isinstance(name, str):
                raise ValidationError("name must be a string")
            spec = load_spec(find_named(name, named_dir))
        elif isinstance(raw, dict):
            spec = load_spec(raw)
        elif isinstance(raw, str):
            if len(raw) > 256 * 1024:
                raise InputTooLargeError("the pipeline spec is larger than 256 KiB")
            spec = load_spec(raw)
        else:
            raise PipelineValidationError([{"path": "pipeline", "message": "must be an object or YAML/JSON text"}])
        pipeline = Pipeline(spec, engine=engine, limits=PipelineLimits.from_env(), costs=costs.as_dict())
        step_tasks = [(s.id, parse_task(s.task), s.model) for s in spec.steps if s.task is not None]
        for _sid, task, _model in step_tasks:
            if access is not None and principal is not None:
                access.policy.authorize(principal, task)
        for sid, task, model in step_tasks:
            step_spec = engine.model_spec(task, model)
            if step_spec is not None and not step_spec.commercial_safe and not allow_nc:
                raise NoncommercialModelError(
                    f"step {sid!r}: model {step_spec.id!r} ({step_spec.licence}) is not commercial-safe "
                    "and this server does not serve it; set PERCEPTOS_ALLOW_NONCOMMERCIAL=1 to allow it"
                )
        for key in ("image_url", "image_base64"):
            if inputs[key] is not None and not isinstance(inputs[key], str):
                raise ValidationError(f"{key} must be a string")
        image = await run_in_threadpool(
            engine.load_image, inputs["image"], image_url=inputs["image_url"], image_base64=inputs["image_base64"]
        )
        plan = pipeline.plan()
        meter_request = MeterRequest(
            task="pipeline", cost=plan.credits, request_id=rid, model=None,
            principal=principal, api_key_id=principal.principal_id if principal else None,
            idempotency_key=request.headers.get("idempotency-key"),
            tasks=tuple(t.value for _sid, t, _m in step_tasks),
        )
        try:
            reservation: Reservation = await _call(meter.reserve, meter_request)
        except (QuotaExceededError, RateLimitedError, AccessDeniedError):
            raise
        except Exception as exc:
            logger.exception("meter.reserve failed")
            raise MeteringUnavailableError("could not reserve credits; nothing was charged") from exc

        annotate = inputs["annotated"]
        if annotate is not None and not isinstance(annotate, bool):
            annotate = None
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(_in_pool(pipeline.run, image, annotate=annotate), timeout=pipeline_timeout)
        except BaseException as exc:
            reason = (
                "timeout" if isinstance(exc, asyncio.TimeoutError)
                else "cancelled" if isinstance(exc, asyncio.CancelledError)
                else f"step_failed:{getattr(exc, 'step', '')}" if hasattr(exc, "step")
                else type(exc).__name__
            )
            try:
                await _call(meter.release, reservation, reason=reason)
            except Exception:  # never mask the original failure
                logger.exception("meter.release failed for %s", rid)
            if isinstance(exc, asyncio.TimeoutError):
                raise InferenceTimeoutError(f"the pipeline took longer than {pipeline_timeout:g} s") from exc
            raise
        latency_ms = (time.perf_counter() - start) * 1000.0
        used = min(result.credits, plan.credits)
        try:
            await _call(meter.commit, reservation, credits=used, latency_ms=latency_ms)
        except Exception:  # the work is done; log for reconciliation
            logger.exception("meter.commit failed for %s", rid)
        result.request_id = rid
        body = result.to_dict(annotated=annotate if annotate is not None else bool(spec.output.annotated))
        body["credits"] = used
        body["credits_reserved"] = plan.credits
        return body

    @app.post("/v1/{task_name}")
    async def infer(task_name: str, request: Request, x_api_key: str | None = Header(default=None)) -> Any:
        rid: str = request.state.request_id
        if task_name not in ROUTE_TASKS:
            return _error(404, "unknown_task", f"unknown task {task_name!r}", rid)
        task = parse_task(task_name)
        principal = _principal(x_api_key)
        if access is not None and principal is not None:
            access.policy.authorize(principal, task)
        inputs = await _read_inputs(request)
        for key in ("image_url", "image_base64", "model", "backend"):
            if inputs[key] is not None and not isinstance(inputs[key], str):
                raise ValidationError(f"{key} must be a string")
        options = parse_options(task.value, inputs["options"])
        image = await run_in_threadpool(
            engine.load_image, inputs["image"], image_url=inputs["image_url"], image_base64=inputs["image_base64"]
        )
        spec = engine.model_spec(task, inputs["model"], inputs["backend"])
        if spec is not None and not spec.commercial_safe and not allow_nc:
            raise NoncommercialModelError(
                f"model {spec.id!r} ({spec.licence}, class {spec.licence_class.value}) is not commercial-safe "
                "and this server does not serve it; set PERCEPTOS_ALLOW_NONCOMMERCIAL=1 to allow it"
            )

        cost = costs.cost_for(task.value)
        meter_request = MeterRequest(
            task=task.value, cost=cost, request_id=rid, model=spec.id if spec else None,
            principal=principal, api_key_id=principal.principal_id if principal else None,
            idempotency_key=request.headers.get("idempotency-key"),
        )
        try:
            reservation: Reservation = await _call(meter.reserve, meter_request)
        except (QuotaExceededError, RateLimitedError, AccessDeniedError):
            raise
        except Exception as exc:
            logger.exception("meter.reserve failed")
            raise MeteringUnavailableError("could not reserve credits; nothing was charged") from exc

        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                _in_pool(engine.run, task, image, model=inputs["model"], backend=inputs["backend"], **options),
                timeout=inference_timeout,
            )
        except BaseException as exc:
            reason = (
                "timeout" if isinstance(exc, asyncio.TimeoutError)
                else "cancelled" if isinstance(exc, asyncio.CancelledError)
                else type(exc).__name__
            )
            try:
                await _call(meter.release, reservation, reason=reason)
            except Exception:  # never mask the original failure
                logger.exception("meter.release failed for %s", rid)
            if isinstance(exc, asyncio.TimeoutError):
                raise InferenceTimeoutError(f"inference took longer than {inference_timeout:g} s") from exc
            raise
        latency_ms = (time.perf_counter() - start) * 1000.0
        try:
            await _call(meter.commit, reservation, credits=cost, latency_ms=latency_ms)
        except Exception:  # the work is done; log for reconciliation
            logger.exception("meter.commit failed for %s", rid)
        return result.model_copy(update={"request_id": rid, "credits": cost}).to_dict()

    return app
