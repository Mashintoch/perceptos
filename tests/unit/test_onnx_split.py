"""`split_embedding`: moving a Gather's table out of an ONNX file gives identical outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from perceptos.backend.runners.onnx_split import (
    SplitError,
    _enc_varint,
    _ld,
    _value_info,
    split_embedding,
)

ort = pytest.importorskip("onnxruntime")


def _varint_field(number: int, value: int) -> bytes:
    return _enc_varint(number << 3) + _enc_varint(value)


def _node(op: str, inputs: list[str], outputs: list[str]) -> bytes:
    return b"".join(_ld(1, i.encode()) for i in inputs) + b"".join(_ld(2, o.encode()) for o in outputs) + _ld(4, op.encode())


def _tensor(name: str, array: np.ndarray) -> bytes:
    dims = b"".join(_varint_field(1, d) for d in array.shape)
    return dims + _varint_field(2, 1) + _ld(8, name.encode()) + _ld(9, array.astype("<f4").tobytes())


def tiny_model(path: Path, table: np.ndarray, *, extra_use_of_ids: bool = False) -> None:
    """ids -> Gather(table) -> Mul(2) -> out (+ optionally a Shape(ids) output)."""
    nodes = [_node("Gather", ["table", "input_ids"], ["emb"]), _node("Mul", ["emb", "two"], ["out"])]
    outputs = [_value_info("out", 1, ["b", "s", table.shape[1]])]
    if extra_use_of_ids:
        nodes.append(_node("Shape", ["input_ids"], ["ids_shape"]))
        outputs.append(_value_info("ids_shape", 7, [2]))
    graph = (
        b"".join(_ld(1, n) for n in nodes)
        + _ld(2, b"tiny")
        + _ld(5, _tensor("table", table))
        + _ld(5, _tensor("two", np.asarray([2.0], np.float32)))
        + _ld(11, _value_info("input_ids", 7, ["b", "s"]))
        + b"".join(_ld(12, o) for o in outputs)
    )
    opset = _ld(1, b"") + _varint_field(2, 13)
    path.write_bytes(_varint_field(1, 8) + _ld(8, opset) + _ld(7, graph))


@pytest.mark.parametrize("extra_use_of_ids", [False, True])
def test_split_model_gives_identical_outputs(tmp_path: Path, extra_use_of_ids: bool) -> None:
    rng = np.random.default_rng(0)
    table = rng.standard_normal((50, 6)).astype(np.float32)
    src, body, npy = tmp_path / "m.onnx", tmp_path / "body.onnx", tmp_path / "table.npy"
    tiny_model(src, table, extra_use_of_ids=extra_use_of_ids)
    ids = np.asarray([[3, 7, 49], [0, 0, 1]], np.int64)
    expected = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(["out"], {"input_ids": ids})[0]

    info = split_embedding(src, body, npy, min_vocab=10)
    assert (info.table, info.gather_output, info.vocab, info.dim) == ("table", "emb", 50, 6)
    assert info.ids_still_used is extra_use_of_ids
    mapped = np.load(npy, mmap_mode="r")
    assert np.array_equal(mapped, table)
    sess = ort.InferenceSession(str(body), providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    assert names == ({"emb", "input_ids"} if extra_use_of_ids else {"emb"})
    feed = {"emb": np.asarray(mapped[ids])}
    if extra_use_of_ids:
        feed["input_ids"] = ids
    assert np.array_equal(sess.run(["out"], feed)[0], expected)  # bit-identical
    assert body.stat().st_size < src.stat().st_size - table.nbytes + 64
    # Deterministic: the same input gives the same bytes.
    body2 = tmp_path / "body2.onnx"
    split_embedding(src, body2, tmp_path / "t2.npy", min_vocab=10)
    assert body2.read_bytes() == body.read_bytes()


def test_models_without_a_large_gather_table_are_refused(tmp_path: Path) -> None:
    src = tmp_path / "m.onnx"
    tiny_model(src, np.zeros((5, 2), np.float32))
    with pytest.raises(SplitError, match="one Gather"):
        split_embedding(src, tmp_path / "b.onnx", tmp_path / "t.npy", min_vocab=10)
    assert not (tmp_path / "b.onnx").exists()
