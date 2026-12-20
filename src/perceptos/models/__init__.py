"""Model registry and download cache.

* :mod:`perceptos.models.spec`: one :class:`ModelSpec` per model (task, licence
  class, licence and source URLs, SHA-256 pins, ``commercial_safe``), plus the
  default model per task.
* :mod:`perceptos.models.store`: the cache directory, verified downloads and
  ``ensure()``, which backends call on first use.

Weights are never committed to the repository; they download into the cache.
"""

from __future__ import annotations

import logging
import warnings

from perceptos.models.spec import (
    COMPANIONS,
    DEFAULTS,
    REGISTRY,
    LicenceClass,
    ModelFile,
    ModelSpec,
)
from perceptos.models.store import (
    CACHE_ENV_VAR,
    cache_dir,
    ensure,
    expected_sha256,
    file_sha256,
    get_spec,
    is_cached,
    local_pins,
    model_dir,
    model_path,
    pull,
    record_local_pin,
    verify,
)

logger = logging.getLogger(__name__)

_warned: set[str] = set()


class RestrictedModelWarning(UserWarning):
    """Emitted once per process when a restricted (red or non-commercial) model loads."""


def warn_if_restricted(model_id: str) -> None:
    """Warn once per process when `model_id` is red or not commercial-safe."""
    spec = get_spec(model_id)
    if not spec.restricted or model_id in _warned:
        return
    _warned.add(model_id)
    message = (
        f"loading {model_id!r} ({spec.licence}, class {spec.licence_class.value}, "
        f"commercial_safe={spec.commercial_safe}) from perceptos[{spec.extra}]: "
        f"{spec.data_note or spec.description}. Check its licence before any commercial or "
        "networked use; PerceptOS Cloud never serves it."
    )
    logger.warning(message)
    warnings.warn(message, RestrictedModelWarning, stacklevel=3)


def defaults() -> dict[str, ModelSpec]:
    """Return the default model per task."""
    return {task: REGISTRY[model_id] for task, model_id in DEFAULTS.items()}


def for_task(task: str) -> list[ModelSpec]:
    """Return every registered model that serves `task`."""
    return [spec for spec in REGISTRY.values() if spec.serves(task)]


__all__ = [
    "CACHE_ENV_VAR",
    "COMPANIONS",
    "DEFAULTS",
    "REGISTRY",
    "LicenceClass",
    "ModelFile",
    "ModelSpec",
    "RestrictedModelWarning",
    "cache_dir",
    "defaults",
    "ensure",
    "expected_sha256",
    "file_sha256",
    "for_task",
    "get_spec",
    "is_cached",
    "local_pins",
    "model_dir",
    "model_path",
    "pull",
    "record_local_pin",
    "verify",
    "warn_if_restricted",
]
