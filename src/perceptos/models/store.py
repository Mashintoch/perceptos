"""Model download cache: pinned URLs, SHA-256 checks, atomic downloads.

Layout: ``<cache>/<model id>/<file name>``. The cache directory is
``$PERCEPTOS_CACHE_DIR``, else the platform user cache dir (``platformdirs``),
else ``~/.cache/perceptos``.

Files download on first use (`ensure`) or ahead of time (`pull`,
``perceptos models pull``). Every file is checked against its SHA-256: a download
goes to a temporary file that is renamed into place only when the checksum matches,
and a cached file is re-hashed the first time a process uses it.

Our own ONNX exports (RF-DETR, RF-DETR-Seg, Marqo NSFW) have no published URL or
pin until they are uploaded. ``scripts/export`` writes the file into the cache and
records its SHA-256 in ``<cache>/local-pins.json``, which `ensure` then checks the
same way.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import IO

from perceptos.foundation.env import getenv
from perceptos.foundation.errors import (
    BackendUnavailableError,
    ConfigurationError,
    ModelDownloadError,
)
from perceptos.models.spec import REGISTRY, ModelFile, ModelSpec

CACHE_ENV_VAR = "PERCEPTOS_CACHE_DIR"
LOCAL_PINS = "local-pins.json"
_CHUNK = 1024 * 1024
_TIMEOUT = 60.0

#: Opens a URL and returns a readable binary stream (replaced in tests).
Opener = Callable[[str, float], IO[bytes]]

_verified: set[tuple[str, int, int]] = set()
_lock = threading.Lock()


def _urlopen(url: str, timeout: float) -> IO[bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": "perceptos"})
    return urllib.request.urlopen(request, timeout=timeout)  # type: ignore[no-any-return]


def cache_dir() -> Path:
    """Return the model cache directory; it is not created."""
    override = getenv("CACHE_DIR")
    if override:
        return Path(override).expanduser()
    try:
        from platformdirs import user_cache_dir
    except ImportError:
        return Path.home() / ".cache" / "perceptos"
    return Path(user_cache_dir("perceptos"))


def get_spec(model_id: str) -> ModelSpec:
    try:
        return REGISTRY[model_id]
    except KeyError:
        raise ConfigurationError(
            f"unknown model {model_id!r}; available: {', '.join(sorted(REGISTRY))}"
        ) from None


def model_dir(model_id: str) -> Path:
    return cache_dir() / get_spec(model_id).id


def model_path(model_id: str, name: str | None = None) -> Path:
    """Return the cache path of `name` (default: the primary file); it may not exist yet."""
    spec = get_spec(model_id)
    if not spec.files:
        raise ConfigurationError(
            f"model {model_id!r} is downloaded by {spec.managed_by}, not by perceptos"
        )
    return model_dir(model_id) / (name or spec.files[0].name)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------- local pins
def _pins_path() -> Path:
    return cache_dir() / LOCAL_PINS


def local_pins() -> dict[str, dict[str, str]]:
    try:
        data = json.loads(_pins_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record_local_pin(model_id: str, name: str, sha256: str) -> None:
    """Pin a locally built file (used by ``scripts/export``)."""
    get_spec(model_id)
    pins = local_pins()
    pins.setdefault(model_id, {})[name] = sha256.lower()
    _pins_path().parent.mkdir(parents=True, exist_ok=True)
    _pins_path().write_text(json.dumps(pins, indent=2, sort_keys=True), encoding="utf-8")


def expected_sha256(spec: ModelSpec, file: ModelFile) -> str | None:
    """The registry pin, else a local pin from ``scripts/export``, else None."""
    if file.sha256:
        return file.sha256
    return local_pins().get(spec.id, {}).get(file.name)


def _unpinned_error(spec: ModelSpec, file: ModelFile | None = None) -> ModelDownloadError:
    script = spec.export_script or "scripts/export"
    if file is not None and file.sha256:
        detail = (
            f"is pinned (SHA-256 {file.sha256[:12]}...) but not hosted yet. Build it with "
            f"`python {script}` (see scripts/export/README.md); with the pinned export toolchain "
            "the file is byte-identical to the pin and the script installs it into the cache"
        )
    else:
        detail = (
            f"has no built file yet. Build it with `python {script}` (see scripts/export/README.md); "
            "the script installs it into the cache and pins its SHA-256 locally"
        )
    return ModelDownloadError(f"model {spec.id!r} is our own ONNX export and {detail}", context={"model": spec.id})


# ------------------------------------------------------------------ queries
def is_cached(model_id: str) -> bool:
    spec = get_spec(model_id)
    return all((model_dir(model_id) / f.name).is_file() for f in spec.files)


def verify(model_id: str) -> bool:
    """Return True if every file of `model_id` is cached and matches its pin."""
    spec = get_spec(model_id)
    for file in spec.files:
        path = model_dir(model_id) / file.name
        expected = expected_sha256(spec, file)
        if not path.is_file() or expected is None or file_sha256(path) != expected:
            return False
    return True


# ---------------------------------------------------------------- downloads
def _download(spec: ModelSpec, file: ModelFile, dest: Path, opener: Opener | None) -> None:
    expected = expected_sha256(spec, file)
    if file.url is None or expected is None:
        raise _unpinned_error(spec, file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{file.name}.", suffix=".part")
    tmp = Path(tmp_name)
    try:
        digest = hashlib.sha256()
        with os.fdopen(handle, "wb") as out, (opener or _urlopen)(file.url, _TIMEOUT) as source:
            while chunk := source.read(_CHUNK):
                digest.update(chunk)
                out.write(chunk)
        size = os.path.getsize(tmp)
        if file.size is not None and size != file.size:
            raise ModelDownloadError(
                f"size mismatch for model {spec.id!r} file {file.name!r} from {file.url}: "
                f"expected {file.size} bytes, got {size}; file discarded (truncated download?)",
                context={"model": spec.id},
            )
        if digest.hexdigest() != expected:
            raise ModelDownloadError(
                f"checksum mismatch for model {spec.id!r} file {file.name!r} from {file.url}: "
                f"expected {expected}, got {digest.hexdigest()}; file discarded",
                context={"model": spec.id},
            )
        os.replace(tmp, dest)
    except OSError as exc:
        raise ModelDownloadError(
            f"cannot download model {spec.id!r} from {file.url}: {exc}", context={"model": spec.id}
        ) from exc
    finally:
        tmp.unlink(missing_ok=True)


def pull(model_id: str, *, force: bool = False, opener: Opener | None = None) -> Path:
    """Download every file of `model_id` that is missing (all of them if `force`).

    Returns the primary file's path.

    Raises:
        ModelDownloadError: on a network failure, a checksum mismatch (the partial
            file is deleted), or an unpublished export with no local pin.
    """
    spec = get_spec(model_id)
    if not spec.files:
        raise ModelDownloadError(
            f"model {model_id!r} is downloaded by {spec.managed_by} on first use; "
            f"install perceptos[{spec.extra}]",
            context={"model": model_id},
        )
    for file in spec.files:
        dest = model_dir(model_id) / file.name
        if dest.is_file() and not force:
            continue
        _download(spec, file, dest, opener)
    return model_path(model_id)


def ensure(
    model_id: str, *, auto_download: bool = True, opener: Opener | None = None
) -> dict[str, Path]:
    """Return ``{file name: path}`` for `model_id`, downloading and verifying as needed.

    A cached file is hashed once per process (keyed by path, size and mtime) and
    must match its pin.

    Raises:
        BackendUnavailableError: if a file is missing and `auto_download` is False.
        ModelDownloadError: on a failed download or a checksum mismatch.
    """
    spec = get_spec(model_id)
    paths: dict[str, Path] = {}
    for file in spec.files:
        dest = model_dir(model_id) / file.name
        if not dest.is_file():
            if not auto_download:
                raise BackendUnavailableError(
                    f"model {model_id!r} is not downloaded; run `perceptos models pull {model_id}` "
                    "or enable auto_download_models"
                )
            _download(spec, file, dest, opener)
        expected = expected_sha256(spec, file)
        if expected is None:
            raise _unpinned_error(spec, file)
        stat = dest.stat()
        key = (str(dest), stat.st_size, int(stat.st_mtime_ns))
        with _lock:
            known = key in _verified
        if not known:
            actual = file_sha256(dest)
            if actual != expected:
                hint = (
                    f"rebuild it with `python {spec.export_script}` using the pinned toolchain in "
                    "scripts/export/requirements.txt"
                    if file.url is None
                    else f"run `perceptos models pull {model_id} --force`"
                )
                raise ModelDownloadError(
                    f"cached file {dest} does not match its SHA-256 pin (expected {expected}, "
                    f"got {actual}); {hint}",
                    context={"model": model_id},
                )
            with _lock:
                _verified.add(key)
        paths[file.name] = dest
    return paths
