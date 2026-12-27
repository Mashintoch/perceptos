"""`download_video_url` against a real local HTTP server.

Only DNS and the final dial are replaced: the host names resolve to the addresses given
here, and connections to a public one land on the local server. Every SSRF check runs.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from perceptos.foundation import imaging
from perceptos.foundation.config import InputPolicy
from perceptos.foundation.errors import InputTooLargeError, ValidationError
from tests.unit.test_ssrf import PUBLIC, _dns

MIB = 1024 * 1024
Handler = Callable[[socket.socket, threading.Event], None]


class Server:
    """Answers each connection with `handler`, after reading the request."""

    def __init__(self) -> None:
        self.handler: Handler = _reply(b"")
        self.requests: list[bytes] = []
        self.stopping = threading.Event()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        self._accepting = threading.Thread(target=self._accept, daemon=True)
        self._accepting.start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            with conn:
                try:
                    self.requests.append(conn.recv(65536))
                    self.handler(conn, self.stopping)
                except OSError:
                    pass  # the client hung up, as several tests intend

    def close(self) -> None:
        self.stopping.set()
        self._listener.close()
        self._accepting.join(5)


def _reply(body: bytes, *headers: str, status: str = "200 OK") -> Handler:
    lines = headers or ("Content-Type: video/mp4", f"Content-Length: {len(body)}")
    head = "\r\n".join([f"HTTP/1.1 {status}", *lines, "Connection: close"])

    def handler(conn: socket.socket, _: threading.Event) -> None:
        conn.sendall(head.encode() + b"\r\n\r\n" + body)

    return handler


def _drip(prefix: bytes, piece: bytes) -> Handler:
    """Send `prefix`, then `piece` every 20 ms for as long as the client listens."""

    def handler(conn: socket.socket, stopping: threading.Event) -> None:
        conn.sendall(prefix)
        while not stopping.wait(0.02):
            conn.sendall(piece)

    return handler


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    running = Server()

    def dial(addresses: list[str], port: int, timeout: float) -> socket.socket:
        assert addresses == [PUBLIC]  # nothing else may ever be dialled
        sock = socket.socket()
        sock.settimeout(timeout)
        sock.connect(("127.0.0.1", running.port))
        return sock

    _dns(monkeypatch, {"cdn.test": [PUBLIC], "internal.test": ["10.0.0.1"],
                       "169.254.169.254": ["169.254.169.254"]})
    monkeypatch.setattr(imaging, "_dial", dial)
    yield running
    running.close()


URL = "http://cdn.test/v.mp4"


def test_streams_to_the_file_in_1_mib_chunks(server: Server, tmp_path: Path) -> None:
    body = bytes(range(256)) * (10 * 1024) + b"tail"  # 2.5 MiB
    server.handler = _reply(body)
    dest = tmp_path / "v.mp4"
    assert imaging.download_video_url(URL, dest) == len(body)
    assert dest.read_bytes() == body
    assert server.requests[0].startswith(b"GET /v.mp4 HTTP/1.1\r\nHost: cdn.test\r\n")
    # A str path, no declared length, and the other accepted content type.
    server.handler = _reply(b"abc", "Content-Type: application/octet-stream")
    assert imaging.download_video_url(URL, str(dest)) == 3 and dest.read_bytes() == b"abc"


def test_stops_mid_stream_when_too_large(server: Server, tmp_path: Path) -> None:
    # No Content-Length and an endless body, so only counting the bytes can stop it.
    server.handler = _drip(b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\n\r\n", b"x" * MIB)
    dest = tmp_path / "v.mp4"
    with pytest.raises(InputTooLargeError, match="limit"):
        imaging.download_video_url(URL, dest, policy=InputPolicy(max_video_bytes=2 * MIB + 10))
    assert not dest.exists()


@pytest.mark.parametrize(
    "prefix",
    [
        b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 9999999\r\n\r\n",  # in the body
        b"HTTP/1.1 200 OK\r\nX-Slow: ",  # in the headers
    ],
)
def test_a_slow_drip_is_cut_off_at_the_deadline(server: Server, tmp_path: Path, prefix: bytes) -> None:
    server.handler = _drip(prefix, b"x")
    dest = tmp_path / "v.mp4"
    started = time.monotonic()
    with pytest.raises(ValidationError, match="timed out"):
        imaging.download_video_url(URL, dest, policy=InputPolicy(video_download_timeout_seconds=0.4))
    # Each byte arrives well within the read timeout (10 s), so only the deadline can end this.
    assert 0.3 < time.monotonic() - started < 5
    assert not dest.exists()


def test_redirects_are_followed_but_not_to_private_addresses(server: Server, tmp_path: Path) -> None:
    dest = tmp_path / "v.mp4"
    for target in ("http://internal.test/v.mp4", "http://169.254.169.254/latest", "file:///etc/passwd"):
        server.handler = _reply(b"", f"Location: {target}", status="302 Found")
        with pytest.raises(ValidationError, match=r"non-public|only http"):
            imaging.download_video_url(URL, dest)
    assert not dest.exists()

    final = _reply(b"moved")

    def redirect_once(conn: socket.socket, stopping: threading.Event) -> None:
        server.handler = final
        _reply(b"", "Location: /new.mp4", status="302 Found")(conn, stopping)

    server.handler = redirect_once
    assert imaging.download_video_url(URL, dest) == 5 and dest.read_bytes() == b"moved"


def test_a_refused_response_leaves_an_existing_file_alone(server: Server, tmp_path: Path) -> None:
    dest = tmp_path / "v.mp4"
    dest.write_bytes(b"mine")
    server.handler = _reply(b"<html>", "Content-Type: text/html")
    with pytest.raises(ValidationError, match="did not return a video"):
        imaging.download_video_url(URL, dest)
    server.handler = _reply(b"", status="404 Not Found")
    with pytest.raises(ValidationError, match="404"):
        imaging.download_video_url(URL, dest)
    server.handler = _drip(b"HTTP/1.1 200 OK\r\nX-Slow: ", b"x")
    with pytest.raises(ValidationError, match="timed out"):
        imaging.download_video_url(URL, dest, policy=InputPolicy(video_download_timeout_seconds=0.2))
    assert dest.read_bytes() == b"mine"


def test_a_truncated_download_is_an_error(server: Server, tmp_path: Path) -> None:
    server.handler = _reply(b"half", "Content-Type: video/mp4", "Content-Length: 8")
    with pytest.raises(ValidationError, match="4 of 8 bytes"):
        imaging.download_video_url(URL, tmp_path / "v.mp4")
    assert list(tmp_path.iterdir()) == []


def test_download_to_tempfile_cleans_up_on_failure(
    server: Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    server.handler = _reply(b"video")
    path = Path(imaging.download_video_to_tempfile("http://cdn.test/a/clip.webm?x=1"))
    assert path.suffix == ".webm" and path.read_bytes() == b"video"
    path.unlink()
    server.handler = _reply(b"half", "Content-Type: video/mp4", "Content-Length: 8")
    with pytest.raises(ValidationError):
        imaging.download_video_to_tempfile(URL)
    assert list(tmp_path.iterdir()) == []
