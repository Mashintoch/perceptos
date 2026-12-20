"""Environment variables: ``getenv("CACHE_DIR")`` reads ``PERCEPTOS_CACHE_DIR``."""

from __future__ import annotations

import os

PREFIX = "PERCEPTOS_"


def getenv(name: str, default: str | None = None) -> str | None:
    """Return ``PERCEPTOS_<name>``, else `default`."""
    return os.environ.get(PREFIX + name, default)


def flag(name: str) -> bool:
    """Return True if ``PERCEPTOS_<name>`` is set to 1/true/yes/on."""
    value = getenv(name)
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}
