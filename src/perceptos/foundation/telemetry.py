from __future__ import annotations

import threading
from typing import Any, Protocol


class Telemetry(Protocol):
    """Interface for telemetry sinks.

    Methods run synchronously on the request path, so keep them cheap.
    """

    def on_call_start(self, *, task: str, principal_id: str) -> None:
        """Fired when a public API call begins, after access checks pass."""

    def on_call_end(
        self,
        *,
        task: str,
        principal_id: str,
        backend: str,
        latency_ms: float,
        success: bool,
    ) -> None:
        """Fired when a public API call completes, successfully or not."""

    def on_error(self, *, task: str, principal_id: str, error: BaseException) -> None:
        """Fired when a `PerceptosError` is raised on the request path."""


class NullTelemetry:
    """Telemetry sink that does nothing; the default."""

    def on_call_start(self, *, task: str, principal_id: str) -> None:
        return None

    def on_call_end(
        self,
        *,
        task: str,
        principal_id: str,
        backend: str,
        latency_ms: float,
        success: bool,
    ) -> None:
        return None

    def on_error(self, *, task: str, principal_id: str, error: BaseException) -> None:
        return None


class LoggingTelemetry:
    """Telemetry sink that writes to `logging`."""

    def __init__(self, logger_name: str = "perceptos.telemetry") -> None:
        import logging

        self._log = logging.getLogger(logger_name)

    def on_call_start(self, *, task: str, principal_id: str) -> None:
        self._log.debug("call_start task=%s principal=%s", task, principal_id)

    def on_call_end(
        self,
        *,
        task: str,
        principal_id: str,
        backend: str,
        latency_ms: float,
        success: bool,
    ) -> None:
        self._log.info(
            "call_end task=%s principal=%s backend=%s latency_ms=%.2f success=%s",
            task,
            principal_id,
            backend,
            latency_ms,
            success,
        )

    def on_error(self, *, task: str, principal_id: str, error: BaseException) -> None:
        self._log.warning("call_error task=%s principal=%s error=%s", task, principal_id, error)


class OTelTelemetry:
    """Emits OpenTelemetry spans and metrics (extra: ``perceptos[otel]``).

    One span per public API call (``perceptos.<task>``), a ``perceptos.calls``
    counter, a ``perceptos.errors`` counter and a ``perceptos.latency_ms``
    histogram, tagged by task and backend. Configure the OpenTelemetry SDK
    and exporters as usual; this class only uses the API.

    Without OpenTelemetry installed it is a no-op: ``enabled`` is False and
    every hook returns immediately, so it can be wired in unconditionally.

    Args:
        tracer, meter: Pre-built OpenTelemetry objects (for tests); default to ``trace.get_tracer("perceptos")`` / ``metrics.get_meter("perceptos")``.
    """

    def __init__(self, *, tracer: Any = None, meter: Any = None) -> None:
        self.enabled = False
        self._local = threading.local()
        if tracer is None or meter is None:
            try:
                from opentelemetry import metrics, trace
            except ImportError:
                return
            tracer = tracer or trace.get_tracer("perceptos")
            meter = meter or metrics.get_meter("perceptos")
        self._tracer = tracer
        self._calls = meter.create_counter("perceptos.calls", description="API calls")
        self._errors = meter.create_counter("perceptos.errors", description="Failed API calls")
        self._latency = meter.create_histogram(
            "perceptos.latency_ms", unit="ms", description="API call latency"
        )
        self.enabled = True

    def _spans(self) -> list[Any]:
        spans: list[Any] | None = getattr(self._local, "spans", None)
        if spans is None:
            spans = self._local.spans = []
        return spans

    def on_call_start(self, *, task: str, principal_id: str) -> None:
        if not self.enabled:
            return
        span = self._tracer.start_span(
            f"perceptos.{task}",
            attributes={"perceptos.task": task, "perceptos.principal_id": principal_id},
        )
        self._spans().append(span)

    def on_call_end(
        self,
        *,
        task: str,
        principal_id: str,
        backend: str,
        latency_ms: float,
        success: bool,
    ) -> None:
        if not self.enabled:
            return
        attrs = {"perceptos.task": task, "perceptos.backend": backend, "perceptos.success": success}
        spans = self._spans()
        if spans:
            span = spans.pop()
            span.set_attribute("perceptos.backend", backend)
            span.set_attribute("perceptos.latency_ms", latency_ms)
            span.end()
        self._calls.add(1, attrs)
        self._latency.record(latency_ms, attrs)

    def on_error(self, *, task: str, principal_id: str, error: BaseException) -> None:
        if not self.enabled:
            return
        spans = self._spans()
        if spans:
            span = spans.pop()
            span.record_exception(error)
            try:
                from opentelemetry.trace import Status, StatusCode

                span.set_status(Status(StatusCode.ERROR, str(error)))
            except ImportError:
                pass
            span.end()
        attrs = {"perceptos.task": task, "perceptos.error": type(error).__name__}
        self._calls.add(1, {**attrs, "perceptos.success": False})
        self._errors.add(1, attrs)
