"""Video URLs get the same SSRF checks as image URLs."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from perceptos import viz
from perceptos.api import client as client_module
from perceptos.foundation import imaging
from perceptos.foundation.config import InputPolicy
from perceptos.foundation.errors import InputTooLargeError, ValidationError
from perceptos.foundation.schemas import Video
from tests.unit.test_ssrf import PUBLIC, FakeResponse, _dns, _transport
from tests.unit.test_tier3 import make_client

VIDEO = b"\x00\x00\x00\x18ftypmp42 fake video bytes"


def _video(body: bytes = VIDEO, ctype: str = "video/mp4") -> FakeResponse:
    return FakeResponse(200, {"Content-Type": ctype}, body)


@pytest.mark.parametrize("address", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "::1"])
def test_video_fetch_blocks_private_addresses(monkeypatch: pytest.MonkeyPatch, address: str) -> None:
    _dns(monkeypatch, {"evil.test": [address]})
    log = _transport(monkeypatch, [_video()])
    with pytest.raises(ValidationError, match="non-public") as info:
        imaging.fetch_video_url("http://evil.test/v.mp4")
    assert address not in str(info.value)
    assert log == []


def test_video_fetch_validates_every_redirect_hop(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"cdn.test": [PUBLIC], "internal.test": ["10.0.0.1"]})
    redirect = FakeResponse(302, {"Location": "http://internal.test/v.mp4"})
    log = _transport(monkeypatch, [redirect, _video()])
    with pytest.raises(ValidationError, match="non-public"):
        imaging.fetch_video_url("http://cdn.test/v.mp4")
    assert [entry[2] for entry in log if entry[0] == "open"] == ["cdn.test"]


def test_video_fetch_pins_the_validated_address(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"cdn.test": [PUBLIC]})
    log = _transport(monkeypatch, [_video()])
    assert imaging.fetch_video_url("https://cdn.test/v.mp4") == VIDEO
    assert log[0] == ("open", "https", "cdn.test", 443, (PUBLIC,))


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://cdn.test/v.mp4", "http://u:p@cdn.test/v.mp4"])
def test_video_fetch_rejects_bad_urls(url: str) -> None:
    with pytest.raises(ValidationError):
        imaging.fetch_video_url(url)


def test_video_fetch_checks_type_size_and_host_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"cdn.test": [PUBLIC]})
    _transport(monkeypatch, [_video(ctype="text/html")])
    with pytest.raises(ValidationError, match="did not return a video"):
        imaging.fetch_video_url("http://cdn.test/v.mp4")
    _transport(monkeypatch, [_video(body=b"x" * 100)])
    with pytest.raises(InputTooLargeError):
        imaging.fetch_video_url("http://cdn.test/v.mp4", policy=InputPolicy(max_video_bytes=10))
    _transport(monkeypatch, [_video(ctype="application/octet-stream")])
    assert imaging.fetch_video_url("http://cdn.test/v.mp4") == VIDEO
    with pytest.raises(ValidationError, match="deny list"):
        imaging.fetch_video_url("http://cdn.test/v.mp4", policy=InputPolicy(url_deny_hosts=["cdn.test"]))


def test_video_from_url_probe_is_ssrf_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"meta.test": ["169.254.169.254"], "cdn.test": [PUBLIC]})
    log = _transport(monkeypatch, [])
    with pytest.raises(ValidationError, match="non-public"):
        Video.from_url("http://meta.test/latest/meta-data")
    assert log == []
    with pytest.raises(ValidationError, match="http"):
        Video.from_url("file:///etc/passwd", verify=False)
    log = _transport(monkeypatch, [FakeResponse(200, {"Content-Type": "text/html"})])
    with pytest.raises(ValidationError, match="not a direct link"):
        Video.from_url("http://cdn.test/page")
    assert log[1] == ("request", "HEAD", "/page")
    _transport(monkeypatch, [FakeResponse(405), FakeResponse(206, {"Content-Type": "video/mp4"})])
    assert Video.from_url("http://cdn.test/v.mp4").url == "http://cdn.test/v.mp4"


def test_client_video_urls_are_opt_in_and_downloaded_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError, match="disabled"):
        client_module._to_video("https://cdn.test/v.mp4", InputPolicy())
    _dns(monkeypatch, {"cdn.test": [PUBLIC], "evil.test": ["127.0.0.1"]})
    allow = InputPolicy(allow_urls=True)
    with pytest.raises(ValidationError, match="non-public"):
        client_module._to_video("http://evil.test/v.mp4", allow)
    _transport(monkeypatch, [_video()])
    vid = client_module._to_video("http://cdn.test/v.mp4", allow)
    assert vid.data == VIDEO and vid.url is None and vid.source == "http://cdn.test/v.mp4"
    # A Video built with from_url(verify=False) is still downloaded under the policy.
    with pytest.raises(ValidationError, match="non-public"):
        client_module._to_video(Video.from_url("http://evil.test/v.mp4", verify=False), InputPolicy())


def test_client_stream_downloads_url_then_deletes_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"cdn.test": [PUBLIC], "evil.test": ["10.0.0.1"]})
    _transport(monkeypatch, [_video()])
    opened: list[str] = []

    def fake_iter(source: Any, **_: Any) -> Iterator[tuple[int, float, Any]]:
        opened.append(str(source))
        assert Path(source).read_bytes() == VIDEO
        yield 0, 0.0, np.zeros((6, 8, 3), dtype=np.uint8)

    monkeypatch.setattr("perceptos.api.client.iter_frames", fake_iter)
    client = make_client(inputs=InputPolicy(allow_urls=True))
    frames = list(client.detection.stream("http://cdn.test/v.mp4", api_key="k"))
    assert len(frames) == 1 and opened and not opened[0].startswith("http")
    assert not os.path.exists(opened[0])
    with pytest.raises(ValidationError, match="non-public"):
        next(client.detection.stream("http://evil.test/v.mp4", api_key="k"))


def test_viz_downloads_video_urls_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    _dns(monkeypatch, {"cdn.test": [PUBLIC], "evil.test": ["192.168.0.1"]})
    with pytest.raises(ValidationError, match="non-public"):
        viz._video_capture_source(Video(source="u", url="http://evil.test/v.mp4"))
    _transport(monkeypatch, [_video()])
    source, temp = viz._video_capture_source(Video(source="u", url="http://cdn.test/v.webm"))
    try:
        assert source == temp and source.endswith(".webm") and Path(source).read_bytes() == VIDEO
    finally:
        os.unlink(source)
