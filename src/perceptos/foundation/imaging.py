"""Load and validate caller-supplied images.

Paths, bytes, URLs, PIL images and numpy arrays become an EXIF-corrected RGB
:class:`Image`. Decoding happens once, at the API boundary; backends read
pixels through :func:`load_rgb` and never touch raw caller input.

Security notes:
    * URLs are fetched only when ``InputPolicy.allow_urls`` is set, and only
      over http(s). Every resolved address must be globally routable. The
      connection goes to the validated IP (no second lookup, so DNS rebinding
      cannot swap the target), with SNI and certificate checks against the
      original hostname. Redirects are followed manually, at most 3, and each
      hop is validated again. Run an egress firewall as well.
    * Encoded size and decoded pixel count are both capped to blunt
      decompression bombs.
"""

from __future__ import annotations

import base64
import binascii
import http.client
import io
import ipaddress
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar
from urllib.parse import urljoin, urlparse

from PIL import Image as PILImage
from PIL import ImageOps, UnidentifiedImageError

from perceptos.foundation.config import InputPolicy
from perceptos.foundation.errors import (
    InputTooLargeError,
    UnsupportedMediaTypeError,
    ValidationError,
)
from perceptos.foundation.schemas import Image

if TYPE_CHECKING:
    import numpy.typing as npt

    ImageInput: TypeAlias = str | Path | bytes | Image | PILImage.Image | npt.NDArray[Any]
else:
    ImageInput = Any

_T = TypeVar("_T")

_DECODE_ERRORS = (
    UnidentifiedImageError,
    OSError,
    SyntaxError,
    ValueError,
    PILImage.DecompressionBombError,
)


def is_url(text: str) -> bool:
    """Return True if `text` is an http(s) URL."""
    return urlparse(text).scheme in ("http", "https")


_HEIF_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs", b"mif1", b"msf1"}
_heif_registered = False


def is_heif(data: bytes) -> bool:
    """Return True if `data` starts like an HEIF/HEIC file (``ftyp`` box with a HEIF brand)."""
    return len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS


def _register_heif() -> None:
    """Register pillow-heif's decoder with Pillow (decode only; pi-heif as a fallback)."""
    global _heif_registered
    if _heif_registered:
        return
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        try:
            from pi_heif import register_heif_opener as register_pi_heif_opener
        except ImportError as exc:
            raise UnsupportedMediaTypeError(
                "HEIC/HEIF images need pillow-heif: pip install pillow-heif"
            ) from exc
        register_pi_heif_opener()
    else:
        register_heif_opener()
    _heif_registered = True


def decode_base64(text: str, policy: InputPolicy | None = None) -> bytes:
    """Decode a base64 image, with or without a ``data:image/...;base64,`` prefix.

    The size limit is checked before decoding.

    Raises:
        ValidationError: if the text is not valid base64 or decodes past ``max_bytes``.
    """
    policy = policy or InputPolicy()
    payload = text.strip()
    if payload.startswith("data:"):
        header, sep, payload = payload.partition(",")
        if not sep or ";base64" not in header:
            raise ValidationError("data URLs must be base64-encoded (data:image/...;base64,...)")
    payload = "".join(payload.split())
    if len(payload) * 3 // 4 > policy.max_bytes + 3:
        raise InputTooLargeError(f"image exceeds the {policy.max_bytes}-byte limit")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValidationError("image_base64 is not valid base64") from exc
    if len(data) > policy.max_bytes:
        raise InputTooLargeError(f"image is {len(data)} bytes, limit is {policy.max_bytes}")
    return data


def decode_image(data: bytes, policy: InputPolicy | None = None) -> PILImage.Image:
    """Decode encoded image `data` to an upright RGB image, enforcing `policy`.

    Raises:
        ValidationError: if the data is empty, too large, not an allowed
            image format, has too many pixels, or is corrupt.
    """
    policy = policy or InputPolicy()
    if not data:
        raise ValidationError("image data is empty")
    if len(data) > policy.max_bytes:
        raise InputTooLargeError(
            f"image is {len(data)} bytes, limit is {policy.max_bytes}",
            context={"size": len(data), "max_bytes": policy.max_bytes},
        )
    if is_heif(data):
        if "HEIF" not in {f.upper() for f in policy.allowed_formats}:
            raise UnsupportedMediaTypeError("image format 'HEIF' not allowed")
        _register_heif()
    try:
        opened = PILImage.open(io.BytesIO(data))
        fmt = (opened.format or "").upper()
        allowed = {f.upper() for f in policy.allowed_formats}
        if fmt not in allowed:
            raise UnsupportedMediaTypeError(
                f"image format {fmt or 'unknown'!r} not allowed; allowed: {sorted(allowed)}"
            )
        if opened.width * opened.height > policy.max_pixels:
            raise InputTooLargeError(
                f"image is {opened.width}x{opened.height} pixels, limit is {policy.max_pixels}"
            )
        opened.load()
        img: PILImage.Image = opened
        if policy.apply_exif_orientation:
            img = ImageOps.exif_transpose(img) or img
        return img.convert("RGB")
    except _DECODE_ERRORS as exc:
        sniffed = sniff_format(data)
        if sniffed is None:
            raise UnsupportedMediaTypeError(
                "cannot decode image: the data is not a recognised image format; allowed: "
                f"{sorted({f.upper() for f in policy.allowed_formats})}"
            ) from exc
        detail = _clean_detail(exc)
        raise ValidationError(
            f"cannot decode image: corrupt or truncated {sniffed} data"
            + (f" ({detail})" if detail else ""),
            context={"format": sniffed},
        ) from exc


#: Leading bytes of the formats Pillow decodes by default (HEIF is checked by `is_heif`).
_SIGNATURES: tuple[tuple[str, tuple[bytes, ...]], ...] = (
    ("JPEG", (b"\xff\xd8\xff",)),
    ("PNG", (b"\x89PNG\r\n\x1a\n",)),
    ("GIF", (b"GIF87a", b"GIF89a")),
    ("BMP", (b"BM",)),
    ("TIFF", (b"II*\x00", b"MM\x00*")),
)
_OBJECT_REPR = re.compile(r"\s*<[^<>]*\bat 0x[0-9a-fA-F]+>")


def sniff_format(data: bytes) -> str | None:
    """Name the image format `data` starts like, from its signature, or None."""
    if is_heif(data):
        return "HEIF"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    for name, prefixes in _SIGNATURES:
        if data.startswith(prefixes):
            return name
    return None


def _clean_detail(exc: BaseException) -> str:
    """A decoder's message without Python object reprs (``<_io.BytesIO object at 0x…>``)."""
    text = _OBJECT_REPR.sub("", str(exc)).strip().rstrip(":").strip()
    return "" if not text or "<" in text else text


def array_to_image(array: Any, policy: InputPolicy | None = None) -> PILImage.Image:
    """Convert a numpy array to an RGB image.

    Accepts ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)`` or ``(H, W, 4)`` arrays
    in RGB(A) channel order (convert OpenCV's BGR first). ``uint8`` is
    used as-is; floats are read as ``0..1`` when their max is <= 1, else as
    ``0..255``; other integer types are clipped to ``0..255``.
    """
    import numpy as np

    policy = policy or InputPolicy()
    arr = np.asarray(array)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        raise ValidationError(f"unsupported array shape {arr.shape}; expected HxW, HxWx3 or HxWx4")
    if arr.size == 0:
        raise ValidationError("image array is empty")
    if arr.shape[0] * arr.shape[1] > policy.max_pixels:
        raise ValidationError(
            f"image is {arr.shape[1]}x{arr.shape[0]} pixels, limit is {policy.max_pixels}"
        )
    if arr.dtype == np.uint8:
        pass
    elif arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.integer):
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        raise ValidationError(f"unsupported array dtype {arr.dtype}")
    return PILImage.fromarray(arr).convert("RGB")


MAX_REDIRECTS = 3
_CHUNK = 64 * 1024
_VIDEO_CHUNK = 1024 * 1024


def _is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True only for globally routable unicast addresses (embedded IPv4 is unwrapped)."""
    if isinstance(ip, ipaddress.IPv6Address):
        embedded = ip.ipv4_mapped or ip.sixtofour
        if embedded is None and ip.teredo is not None:
            embedded = ip.teredo[1]
        if embedded is not None:
            return _is_public(embedded)
    return ip.is_global and not (
        ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local or ip.is_unspecified
    )


def _check_host_policy(host: str, policy: InputPolicy) -> None:
    name = host.lower().rstrip(".")
    deny = {h.lower().rstrip(".") for h in policy.url_deny_hosts}
    allow = {h.lower().rstrip(".") for h in policy.url_allow_hosts}
    if name in deny:
        raise ValidationError(f"URL host {host!r} is on the deny list")
    if allow and name not in allow:
        raise ValidationError(f"URL host {host!r} is not on the allow list")


def _resolve_public(host: str, port: int, policy: InputPolicy) -> list[str]:
    """Resolve `host`; return its addresses only if all of them are public.

    The offending address is deliberately not included in the error, so an
    internal IP is never echoed back to a caller.
    """
    _check_host_policy(host, policy)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValidationError(f"cannot resolve URL host {host!r}") from exc
    addresses: list[str] = []
    for info in infos:
        text = str(info[4][0]).split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(text)
        except ValueError as exc:
            raise ValidationError(f"URL host {host!r} resolved to an invalid address") from exc
        if not _is_public(ip):
            raise ValidationError(
                f"URL host {host!r} resolves to a non-public address; request blocked"
            )
        if text not in addresses:
            addresses.append(text)
    if not addresses:
        raise ValidationError(f"cannot resolve URL host {host!r}")
    return addresses


def _dial(addresses: list[str], port: int, timeout: float) -> socket.socket:
    last: OSError | None = None
    for addr in addresses:
        try:
            return socket.create_connection((addr, port), timeout=timeout)
        except OSError as exc:
            last = exc
    raise last or OSError("no address to connect to")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTP connection that dials pre-validated IPs instead of resolving the hostname."""

    def __init__(self, host: str, port: int, addresses: list[str], timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self.live_socket: socket.socket | None = None
        self._addresses = addresses
        self._timeout = timeout

    def connect(self) -> None:
        self.sock = self.live_socket = _dial(self._addresses, self.port, self._timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS equivalent; TLS SNI and certificate checks still use the original hostname."""

    def __init__(self, host: str, port: int, addresses: list[str], timeout: float) -> None:
        self._tls = ssl.create_default_context()
        super().__init__(host, port, timeout=timeout, context=self._tls)
        self.live_socket: socket.socket | None = None
        self._addresses = addresses
        self._timeout = timeout

    def connect(self) -> None:
        raw = _dial(self._addresses, self.port, self._timeout)
        self.sock = self.live_socket = self._tls.wrap_socket(raw, server_hostname=self.host)


def _open_connection(
    scheme: str, host: str, port: int, addresses: list[str], timeout: float
) -> http.client.HTTPConnection:
    """Return a connection pinned to `addresses`. Tests replace this."""
    if scheme == "https":
        return _PinnedHTTPSConnection(host, port, addresses, timeout)
    return _PinnedHTTPConnection(host, port, addresses, timeout)


class _FetchFailedError(ValidationError):
    """The request could not be completed (network error), as opposed to being blocked."""


class _DeadlineError(ValidationError):
    """The request was cut off at its deadline."""


@contextmanager
def _cut_off_at(deadline: float | None, conn: http.client.HTTPConnection) -> Iterator[None]:
    """Shut `conn`'s socket down at `deadline` (``time.monotonic``) and raise `_DeadlineError`.

    Socket timeouts restart with every byte received, so a server that sends one byte at
    a time could hold a read open for ever. Shutting the socket down ends any read.
    """
    if deadline is None:
        yield
        return
    finished = threading.Event()
    expired = threading.Event()

    def watch() -> None:
        if finished.wait(max(0.0, deadline - time.monotonic())):
            return
        expired.set()
        # Repeated, in case the connection is still being set up.
        while True:
            # http.client drops its own reference to the socket once the response has started.
            sock = getattr(conn, "live_socket", None)
            if sock is not None:
                try:
                    socket.socket.shutdown(sock, socket.SHUT_RDWR)
                except OSError:
                    pass  # not connected any more
            if finished.wait(0.1):
                return

    watcher = threading.Thread(target=watch, name="perceptos-download-deadline", daemon=True)
    watcher.start()
    try:
        yield
    except (OSError, http.client.HTTPException, ValidationError) as exc:
        if expired.is_set():
            raise _DeadlineError("the download took too long") from exc
        raise
    finally:
        finished.set()
        watcher.join()
    if expired.is_set():
        raise _DeadlineError("the download took too long")


def _validated_request(
    url: str,
    *,
    method: str,
    headers: dict[str, str],
    timeout: float,
    policy: InputPolicy,
    handle: Callable[[http.client.HTTPResponse, str], _T],
    deadline: float | None = None,
) -> _T:
    """Send `method` to `url` with the SSRF protections and return ``handle(response, url)``.

    Every resolved address must be globally routable and the connection goes to
    the validated IP. Redirects are followed manually, at most ``MAX_REDIRECTS``,
    and each hop is validated again. `handle` runs while the connection is open.
    `deadline` (``time.monotonic``) limits everything together, `handle` included.

    Raises:
        ValidationError: if the URL is blocked or redirects too often.
        _DeadlineError: if `deadline` passes first.
        _FetchFailedError: if the request fails on the network.
    """
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        parts = urlparse(current)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValidationError(f"only http(s) URLs can be fetched: {current!r}")
        if parts.username or parts.password:
            raise ValidationError("URLs with embedded credentials are not allowed")
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError as exc:
            raise ValidationError(f"invalid URL port: {current!r}") from exc
        addresses = _resolve_public(parts.hostname, port, policy)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        conn = _open_connection(parts.scheme, parts.hostname, port, addresses, timeout)
        try:
            with _cut_off_at(deadline, conn):
                conn.request(
                    method,
                    target,
                    headers={"Accept-Encoding": "identity", "User-Agent": "perceptos", **headers},
                )
                response = conn.getresponse()
                location = response.getheader("Location")
                if response.status in (301, 302, 303, 307, 308) and location:
                    current = urljoin(current, location)
                    continue
                return handle(response, current)
        except (OSError, http.client.HTTPException) as exc:
            raise _FetchFailedError(f"failed to fetch {url}") from exc
        finally:
            conn.close()
    raise ValidationError(f"too many redirects (max {MAX_REDIRECTS}) fetching {url}")


def fetch_url(
    url: str, *, timeout: float, max_bytes: int, policy: InputPolicy | None = None
) -> bytes:
    """Download an image from `url` (http/https only) with SSRF protections.

    Every resolved address must be globally routable and the connection goes
    to the validated IP. Redirects are followed manually, at most
    ``MAX_REDIRECTS``, and each hop is validated again. The body is streamed
    and aborted past `max_bytes`. The response must be ``image/*``.

    Raises:
        ValidationError: if the request is blocked, fails, redirects too
            often, is not an image, or is larger than `max_bytes`.
    """
    deadline = time.monotonic() + timeout * 4

    def handle(response: http.client.HTTPResponse, current: str) -> bytes:
        return _read_body(response, current, max_bytes, deadline, kind="image", type_ok=_is_image_type)

    try:
        return _validated_request(
            url,
            method="GET",
            headers={"Accept": "image/*"},
            timeout=timeout,
            policy=policy or InputPolicy(),
            handle=handle,
        )
    except _FetchFailedError as exc:
        raise ValidationError(f"failed to fetch image from {url}") from exc.__cause__


def fetch_video_url(url: str, *, policy: InputPolicy | None = None) -> bytes:
    """Download a video from `url` with the same SSRF protections as :func:`fetch_url`.

    The response must be ``video/*`` or ``application/octet-stream`` and at most
    ``policy.max_video_bytes``. Each read waits up to ``policy.url_timeout_seconds``;
    the whole download is not time-limited.

    The whole body is held in memory. Use :func:`download_video_url` to stream it to a
    file instead, with a time limit.

    Raises:
        ValidationError: if the request is blocked, fails, redirects too often,
            or the URL does not serve a video.
        InputTooLargeError: if the video is larger than ``policy.max_video_bytes``.
    """
    policy = policy or InputPolicy()

    def handle(response: http.client.HTTPResponse, current: str) -> bytes:
        return _read_body(response, current, policy.max_video_bytes, None, kind="video", type_ok=_is_video_type)

    try:
        return _validated_request(
            url,
            method="GET",
            headers={"Accept": "video/*"},
            timeout=policy.url_timeout_seconds,
            policy=policy,
            handle=handle,
        )
    except _FetchFailedError as exc:
        raise ValidationError(f"failed to fetch video from {url}") from exc.__cause__


def download_video_url(url: str, dest: str | Path, *, policy: InputPolicy | None = None) -> int:
    """Stream a video from `url` into the file `dest` and return the bytes written.

    Same SSRF protections and content types as :func:`fetch_video_url`, but at most
    1 MiB is in memory at a time and the whole download, redirects included, must
    finish within ``policy.video_download_timeout_seconds``.

    `dest` is created or overwritten once the server has answered with a video. If the
    download then fails for any reason, the file is deleted.

    Raises:
        ValidationError: if the request is blocked, fails, redirects too often, takes
            too long or ends early, or the URL does not serve a video.
        InputTooLargeError: if the video is larger than ``policy.max_video_bytes``.
    """
    policy = policy or InputPolicy()
    limit = policy.max_video_bytes
    target = Path(dest)
    opened = False  # until then, a file already at `dest` is not ours to delete

    def handle(response: http.client.HTTPResponse, current: str) -> int:
        nonlocal opened
        declared = _check_response(response, current, limit, kind="video", type_ok=_is_video_type)
        written = 0
        try:
            with target.open("wb") as out:
                opened = True
                while chunk := response.read(_VIDEO_CHUNK):
                    written += len(chunk)
                    if written > limit:
                        raise InputTooLargeError(f"video at {current} exceeds the {limit}-byte limit")
                    out.write(chunk)
            if declared is not None and written < declared:
                raise ValidationError(f"the download of {current} ended after {written} of {declared} bytes")
        except BaseException:
            if opened:
                target.unlink(missing_ok=True)
            raise
        return written

    seconds = policy.video_download_timeout_seconds
    try:
        return _validated_request(
            url,
            method="GET",
            headers={"Accept": "video/*"},
            timeout=min(policy.url_timeout_seconds, seconds),
            policy=policy,
            handle=handle,
            deadline=time.monotonic() + seconds,
        )
    except _DeadlineError as exc:
        if opened:  # the deadline can pass just after the last byte was written
            target.unlink(missing_ok=True)
        raise ValidationError(f"timed out downloading video from {url} (limit {seconds:g} s)") from exc
    except _FetchFailedError as exc:
        raise ValidationError(f"failed to fetch video from {url}") from exc.__cause__


def probe_video_url(url: str, *, timeout: float, policy: InputPolicy | None = None) -> str | None:
    """Return the content type `url` reports, or None if the server does not answer.

    Tries HEAD, then a 1-byte ranged GET because some servers reject HEAD. Both
    requests go through the same SSRF protections as :func:`fetch_url`, so a
    blocked URL raises instead of returning None.
    """

    def handle(response: http.client.HTTPResponse, current: str) -> str | None:
        if response.status >= 400:
            return None
        return response.getheader("Content-Type")

    for method, headers in (("HEAD", {}), ("GET", {"Range": "bytes=0-0"})):
        try:
            content_type = _validated_request(
                url,
                method=method,
                headers=headers,
                timeout=timeout,
                policy=policy or InputPolicy(),
                handle=handle,
            )
        except _FetchFailedError:
            continue
        if content_type is not None:
            return content_type
    return None


def download_video_to_tempfile(url: str, *, policy: InputPolicy | None = None) -> str:
    """Stream a video URL with :func:`download_video_url` to a temporary file; return its path.

    The caller deletes the file. OpenCV and Ultralytics then read a local file, so
    they never open the URL themselves (which would skip the SSRF checks).
    """
    import tempfile

    suffix = Path(urlparse(url).path).suffix
    if not re.fullmatch(r"\.[A-Za-z0-9]{1,5}", suffix):
        suffix = ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
        path = temp.name
    try:
        download_video_url(url, path, policy=policy)
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise
    return path


def _content_type(response: http.client.HTTPResponse) -> str:
    return (response.getheader("Content-Type") or "").split(";")[0].strip().lower()


def _is_image_type(ctype: str) -> bool:
    return ctype.startswith("image/")


def _is_video_type(ctype: str) -> bool:
    return ctype.startswith("video/") or ctype == "application/octet-stream"


def _check_response(
    response: http.client.HTTPResponse,
    url: str,
    max_bytes: int,
    *,
    kind: str,
    type_ok: Callable[[str], bool],
) -> int | None:
    """Check status, content type and declared size; return the declared size, if any."""
    if response.status != 200:
        raise ValidationError(f"fetching {url} failed with HTTP status {response.status}")
    ctype = _content_type(response)
    if not type_ok(ctype):
        raise ValidationError(f"URL did not return {'an' if kind == 'image' else 'a'} {kind} (content type {ctype or 'missing'!r})")
    declared = response.getheader("Content-Length")
    if declared and declared.isdigit() and int(declared) > max_bytes:
        raise InputTooLargeError(f"{kind} at {url} exceeds the {max_bytes}-byte limit")
    return int(declared) if declared and declared.isdigit() else None


def _read_body(
    response: http.client.HTTPResponse,
    url: str,
    max_bytes: int,
    deadline: float | None,
    *,
    kind: str,
    type_ok: Callable[[str], bool],
) -> bytes:
    _check_response(response, url, max_bytes, kind=kind, type_ok=type_ok)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = response.read(_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise InputTooLargeError(f"{kind} at {url} exceeds the {max_bytes}-byte limit")
        if deadline is not None and time.monotonic() > deadline:
            raise ValidationError(f"timed out downloading {kind} from {url}")
        chunks.append(chunk)
    return b"".join(chunks)


def _image_from_pil(img: PILImage.Image, *, source: str, path: str | Path | None = None) -> Image:
    return Image(source=source, path=path, pixels=img, width=img.width, height=img.height)


def to_image(image: Any, policy: InputPolicy | None = None) -> Image:
    """Convert any supported image input into a decoded `Image`.

    Supported: `Image`, ``str``/``Path`` file paths, ``bytes``, PIL images,
    numpy arrays, and http(s) URL strings (only if ``policy.allow_urls``).

    Raises:
        ValidationError: for unsupported types, disabled URLs, missing
            files, or any decode/size/format failure.
    """
    policy = policy or InputPolicy()

    if isinstance(image, Image):
        if image.pixels is not None:
            return image
        if image.data is not None:
            img = decode_image(image.data, policy)
        elif image.path is not None:
            return to_image(str(image.path), policy)
        else:
            raise ValidationError("image has neither `pixels`, `data` nor `path` set")
        return image.model_copy(update={"pixels": img, "width": img.width, "height": img.height})

    if isinstance(image, bytes | bytearray | memoryview):
        return _image_from_pil(decode_image(bytes(image), policy), source="<bytes>")

    if isinstance(image, str | Path):
        text = str(image)
        if isinstance(image, str) and text.startswith("data:image/"):
            return _image_from_pil(decode_image(decode_base64(text, policy), policy), source="<base64>")
        if isinstance(image, str) and is_url(text):
            if not policy.allow_urls:
                raise ValidationError(
                    "URL inputs are disabled; set Config.inputs.allow_urls=True "
                    "or pass the image as bytes"
                )
            data = fetch_url(
                text, timeout=policy.url_timeout_seconds, max_bytes=policy.max_bytes, policy=policy
            )
            return _image_from_pil(decode_image(data, policy), source=text)
        path = Path(image)
        if not path.is_file():
            raise ValidationError(f"image file not found: {text}")
        if path.stat().st_size > policy.max_bytes:
            raise InputTooLargeError(
                f"image file is {path.stat().st_size} bytes, limit is {policy.max_bytes}"
            )
        return _image_from_pil(decode_image(path.read_bytes(), policy), source=text, path=path)

    if isinstance(image, PILImage.Image):
        return _image_from_pil(_normalize_pil(image, policy), source="<pil>")

    if type(image).__module__.split(".")[0] == "numpy":
        return _image_from_pil(array_to_image(image, policy), source="<ndarray>")

    raise ValidationError(f"unsupported image input type: {type(image).__name__}")


def _normalize_pil(img: PILImage.Image, policy: InputPolicy) -> PILImage.Image:
    if img.width * img.height > policy.max_pixels:
        raise ValidationError(
            f"image is {img.width}x{img.height} pixels, limit is {policy.max_pixels}"
        )
    if policy.apply_exif_orientation:
        img = ImageOps.exif_transpose(img) or img
    return img.convert("RGB")


def load_rgb(image: Image, policy: InputPolicy | None = None) -> PILImage.Image:
    """Return the RGB pixels of `image`, decoding them if not yet loaded.

    Backends call this instead of reading ``path`` or ``data``, so they all
    get the same validated pixels.
    """
    if image.pixels is not None:
        pixels: PILImage.Image = image.pixels
        return pixels
    decoded: PILImage.Image = to_image(image, policy).pixels
    return decoded


def encode_image(image: Image, *, fmt: str = "JPEG", quality: int = 95) -> bytes:
    """Encode `image` as JPEG or PNG bytes for transport."""
    buf = io.BytesIO()
    rgb = load_rgb(image)
    if fmt.upper() == "PNG":
        rgb.save(buf, format="PNG")
    else:
        rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
