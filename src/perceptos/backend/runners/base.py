"""The runner interface: one runner per model, loaded lazily and shared across threads."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from perceptos import models


class Runner:
    """Loads one registry model on first use and runs it.

    Subclasses implement `_load(paths)` (``{file name: path}``, verified against the
    registry's SHA-256 pins) and their task method.
    """

    def __init__(self, model_id: str, *, auto_download: bool = True) -> None:
        self.model_id = model_id
        self.spec = models.get_spec(model_id)
        self.auto_download = auto_download
        self._lock = threading.Lock()
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            paths = models.ensure(self.model_id, auto_download=self.auto_download)
            models.warn_if_restricted(self.model_id)
            self._load(paths)
            self._loaded = True

    def _load(self, paths: dict[str, Path]) -> None:
        raise NotImplementedError

    def precompute(self) -> None:
        """Do every first-call cost now (load; SigLIP also caches its label embeddings)."""
        self.load()

    def is_loaded(self) -> bool:
        return self._loaded

    def unload(self) -> None:
        with self._lock:
            self._unload()
            self._loaded = False

    def _unload(self) -> None:
        for attr in list(vars(self)):
            if attr.startswith("_sess") or attr in ("_engine", "_detector", "_landmarker"):
                setattr(self, attr, None)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}({self.model_id!r}, loaded={self._loaded})"


def pil_size(pil: Any) -> tuple[int, int]:
    width, height = pil.size
    return int(width), int(height)
