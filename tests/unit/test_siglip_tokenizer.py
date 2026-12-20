"""SigLIP's text tokenizer on the real, pinned tokenizer.json, with whichever tokenizers is installed.

tokenizers 1.0 removed the 0.x encoding API from ``Tokenizer``; these ids were produced by
the 0.x code path (tokenizers 0.23.3), which built the released label-embedding caches, so
any tokenizers version must reproduce them exactly.

The 34 MB tokenizer.json (not the 1.1 GB model) is downloaded once, checked against its
pinned SHA-256 and kept in pytest's cache. Without network it is skipped locally and fails
on CI.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from perceptos.backend.runners import siglip
from perceptos.backend.runners.siglip import MAX_TOKENS, SiglipRunner, TextTokenizer
from perceptos.models.store import file_sha256, get_spec

MODEL_ID = "siglip2-base-224"

#: label -> ids up to and including EOS (1); the rest of the 64 is <pad> (0).
EXPECTED = {
    "this is a photo of a cat.": [883, 603, 476, 2686, 576, 476, 4401, 235265, 1],
    "this is a photo of a forklift on a construction site.":
        [883, 603, 476, 2686, 576, 476, 127834, 611, 476, 6584, 3440, 235265, 1],
    "this is a photo of crème brûlée.": [883, 603, 476, 2686, 576, 60750, 83544, 42829, 235265, 1],
    "this is a photo of 東京タワー.": [883, 603, 476, 2686, 576, 48553, 182031, 235265, 1],
    # Truncated to 64, keeping EOS.
    "this is a photo of " + "very " * 80 + "long label.": [883, 603, 476, 2686, 576] + [1508] * 58 + [1],
    "": [1],
}


def _padded(ids: list[int]) -> list[int]:
    return ids + [0] * (MAX_TOKENS - len(ids))


@pytest.fixture(scope="session")
def tokenizer_json(pytestconfig: pytest.Config) -> Path:
    file = next(f for f in get_spec(MODEL_ID).files if f.name == "tokenizer.json")
    assert file.url and file.sha256
    assert pytestconfig.cache is not None
    path = pytestconfig.cache.mkdir(f"siglip-tokenizer-{file.sha256[:12]}") / "tokenizer.json"
    if not path.is_file() or file_sha256(path) != file.sha256:
        part = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(file.url, timeout=120) as resp, part.open("wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
        except OSError as exc:
            if os.environ.get("CI"):
                pytest.fail(f"could not download {file.url}: {exc}")
            pytest.skip(f"no network for {file.url}: {exc}")
        assert file_sha256(part) == file.sha256, "downloaded tokenizer.json does not match its pin"
        part.replace(path)
    return path


def test_text_tokenizer_matches_the_reference_ids(tokenizer_json: Path) -> None:
    labels = list(EXPECTED)
    encodings = TextTokenizer(tokenizer_json).encode_batch(labels)
    assert [list(e.ids) for e in encodings] == [_padded(EXPECTED[label]) for label in labels]


def test_siglip_runner_feeds_the_reference_ids_to_the_text_tower(
    tokenizer_json: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fed: list[np.ndarray] = []

    class FakeSession:
        def __init__(self, path: Any) -> None:
            self.path = path

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="input_ids")]

        def get_outputs(self) -> list[Any]:
            return [SimpleNamespace(name="pooler_output")]

        def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            if "input_ids" in feed:
                fed.append(feed["input_ids"])
                return [np.ones((len(feed["input_ids"]), 4), np.float32)]
            return [np.ones((1, 4), np.float32)]

    monkeypatch.setattr(siglip._ort, "session", FakeSession)  # pylint: disable=protected-access
    runner = SiglipRunner(MODEL_ID, auto_download=False)
    monkeypatch.setattr(runner, "prepare_text_split", lambda: False)
    runner._load({  # pylint: disable=protected-access
        "vision_model.onnx": tmp_path / "vision_model.onnx",
        "text_model.onnx": tmp_path / "text_model.onnx",
        "tokenizer.json": tokenizer_json,
    })
    runner._loaded = True  # pylint: disable=protected-access

    # Custom labels go through the real tokenizer; the runner lower-cases them first.
    runner.classify(None, labels=["a Cat", "a FORKLIFT on a construction site"], image_emb=np.ones(4, np.float32))
    assert len(fed) == 1 and fed[0].dtype == np.int64
    assert fed[0].tolist() == [
        _padded(EXPECTED["this is a photo of a cat."]),
        _padded(EXPECTED["this is a photo of a forklift on a construction site."]),
    ]
