"""Pluggable credit metering: reserve before inference, then commit or release.

The server calls, for every inference request that passed input validation::

    reservation = meter.reserve(MeterRequest(...))      # may refuse: QuotaExceededError / RateLimitedError
    try:
        result = run_inference()
    except BaseException:                                 # any failure, timeout or cancellation
        meter.release(reservation, reason=...)
        raise
    meter.commit(reservation, latency_ms=...)

So a failed call never costs anything. The default :class:`NullMeter` does nothing:
self-hosters pay nothing. PerceptOS Cloud plugs in its own implementation (credits in
mashintoch-server). Methods may be plain functions or coroutines; the server runs plain
ones in a thread so a blocking HTTP call does not stall the event loop.

:class:`QuotaMeter` maps the local keys/tiers/quotas of a self-hosted `Client` onto the
same interface: reserve takes rate-limit tokens and quota units, release gives them back.
"""

from __future__ import annotations

import itertools
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from perceptos.access.guard import AccessContext
from perceptos.access.principal import Principal
from perceptos.foundation.schemas import Task


@dataclass(frozen=True)
class MeterRequest:
    """What is about to run, for the meter to price and record.

    Attributes:
        task: The task (``detect`` ...).
        cost: Credits for the call, from the credits file.
        request_id: The server's request id (``req_...``).
        model: Registry id of the model that will run, if known.
        principal: The authenticated caller, when the server checks keys.
        api_key_id: Opaque caller id for the meter (never the raw key).
        idempotency_key: The request's ``Idempotency-Key`` header, if any.
        tasks: For ``task="pipeline"``: the engine task of every model step, in order.
    """

    task: str
    cost: int
    request_id: str
    model: str | None = None
    principal: Principal | None = None
    api_key_id: str | None = None
    idempotency_key: str | None = None
    tasks: tuple[str, ...] = ()

    @property
    def quota_task(self) -> Task:
        """The task quotas are counted under (a pipeline's first model step)."""
        name = self.task if self.task != "pipeline" else (self.tasks[0] if self.tasks else "detect")
        return Task(name)


@dataclass
class Reservation:
    """A meter's hold on credits for one request."""

    id: str
    request: MeterRequest
    data: dict[str, Any] = field(default_factory=dict)


class Meter(ABC):
    """Reserve credits before work; commit after success; release after any failure."""

    @abstractmethod
    def reserve(self, request: MeterRequest) -> Reservation:
        """Hold ``request.cost`` credits.

        Raises:
            QuotaExceededError / RateLimitedError: to refuse the call (HTTP 429).
            Anything else: treated as ``metering_unavailable`` (HTTP 503), nothing charged.
        """

    @abstractmethod
    def commit(self, reservation: Reservation, *, credits: int, latency_ms: float) -> None:
        """Charge `credits` (at most the reserved amount) for a successful call.

        Committing less than was reserved releases the rest (pipelines reserve their worst
        case and commit what they used).
        """

    @abstractmethod
    def release(self, reservation: Reservation, *, reason: str) -> None:
        """Return the reserved credits; the call failed, timed out or was cancelled."""


_ids = itertools.count(1)


class NullMeter(Meter):
    """No-op meter (the default): nothing is reserved, charged or refunded."""

    def reserve(self, request: MeterRequest) -> Reservation:
        return Reservation(id=f"null-{next(_ids)}", request=request)

    def commit(self, reservation: Reservation, *, credits: int, latency_ms: float) -> None:
        return None

    def release(self, reservation: Reservation, *, reason: str) -> None:
        return None


class RecordingMeter(Meter):
    """Keeps every call in memory; for tests and debugging."""

    def __init__(self) -> None:
        self.reserved: list[Reservation] = []
        self.committed: list[tuple[Reservation, int]] = []
        self.released: list[tuple[Reservation, str]] = []
        self._lock = threading.Lock()

    def reserve(self, request: MeterRequest) -> Reservation:
        reservation = Reservation(id=f"rec-{next(_ids)}", request=request)
        with self._lock:
            self.reserved.append(reservation)
        return reservation

    def commit(self, reservation: Reservation, *, credits: int, latency_ms: float) -> None:
        with self._lock:
            self.committed.append((reservation, credits))

    def release(self, reservation: Reservation, *, reason: str) -> None:
        with self._lock:
            self.released.append((reservation, reason))


class QuotaMeter(Meter):
    """Local keys, tiers, quotas and rate limits (`AccessContext`) as a meter.

    Reserve takes rate-limit tokens and quota units for the caller; release returns
    them, so failed calls are free; commit keeps them.
    """

    def __init__(self, access: AccessContext) -> None:
        self._access = access

    def reserve(self, request: MeterRequest) -> Reservation:
        if request.principal is None:
            raise ValueError("QuotaMeter needs an authenticated principal")
        self._access.charge(request.principal, request.quota_task, cost=request.cost)
        return Reservation(id=f"quota-{next(_ids)}", request=request)

    def commit(self, reservation: Reservation, *, credits: int, latency_ms: float) -> None:
        refund = reservation.request.cost - credits
        if refund > 0 and reservation.request.principal is not None:
            self._access.refund(reservation.request.principal, reservation.request.quota_task, cost=refund)

    def release(self, reservation: Reservation, *, reason: str) -> None:
        if reservation.request.principal is not None:
            self._access.refund(
                reservation.request.principal, reservation.request.quota_task, cost=reservation.request.cost
            )
