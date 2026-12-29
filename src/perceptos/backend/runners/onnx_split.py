"""Move a token-embedding table out of an ONNX file, without the ``onnx`` package.

SigLIP 2's text tower is 1.13 GB, and 786 MB of it is one table: 256,000 tokens x 768
floats, of which a request reads a few dozen rows. ONNX Runtime loads every initializer
into RAM, so the table costs 786 MB per process.

`split_embedding` rewrites the model so the table's ``Gather`` output becomes a graph input, and writes the table as a ``.npy`` file. The runner memory-maps the
``.npy`` (``np.load(mmap_mode="r")``) and gathers the rows itself, so the OS pages in only
the rows actually used; ONNX Runtime never sees the table. The gather is an exact copy,
so outputs are bit-identical to the original model.

The rewrite edits the protobuf wire format directly (ModelProto -> GraphProto ->
NodeProto / TensorProto / ValueInfoProto field numbers from onnx.proto), so the base
install needs no ``onnx`` dependency. It is deterministic: the same input file gives
the same output bytes.
"""

from __future__ import annotations

import mmap
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# onnx.proto field numbers
_MODEL_GRAPH = 7
_GRAPH_NODE, _GRAPH_INITIALIZER, _GRAPH_INPUT = 1, 5, 11
_NODE_INPUT, _NODE_OUTPUT, _NODE_OP_TYPE = 1, 2, 4
_TENSOR_DIMS, _TENSOR_DATA_TYPE, _TENSOR_NAME, _TENSOR_RAW, _TENSOR_LOCATION = 1, 2, 8, 9, 14
_FLOAT = 1
_DTYPES = {1: np.float32, 10: np.float16}


class SplitError(ValueError):
    """The model does not have the expected embedding layout."""


# ------------------------------------------------------------ wire format
def _varint(buf: memoryview | bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _enc_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


@dataclass(frozen=True)
class _Field:
    number: int
    wire: int
    start: int  # of the whole field (key included)
    end: int
    value: int | slice  # varint value, or the payload slice for length-delimited fields


def _fields(buf: memoryview | bytes, start: int = 0, end: int | None = None) -> Iterator[_Field]:
    pos, stop = start, len(buf) if end is None else end
    while pos < stop:
        begin = pos
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        value: int | slice
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 1:
            value, pos = 0, pos + 8
        elif wire == 2:
            length, pos = _varint(buf, pos)
            value, pos = slice(pos, pos + length), pos + length
        elif wire == 5:
            value, pos = 0, pos + 4
        else:
            raise SplitError(f"unsupported protobuf wire type {wire}")
        yield _Field(number, wire, begin, pos, value)


def _ld(number: int, payload: bytes) -> bytes:
    """A length-delimited field."""
    return _enc_varint(number << 3 | 2) + _enc_varint(len(payload)) + payload


def _strings(buf: memoryview, span: slice, number: int) -> list[str]:
    return [bytes(buf[f.value]).decode() for f in _fields(buf, span.start, span.stop)
            if f.number == number and isinstance(f.value, slice)]


def _value_info(name: str, elem_type: int, dims: list[str | int]) -> bytes:
    """ValueInfoProto{name, type: TypeProto{tensor_type: {elem_type, shape}}}."""
    dim_msgs = b"".join(
        _ld(1, _enc_varint(1 << 3 | 0) + _enc_varint(d) if isinstance(d, int) else _ld(2, d.encode()))
        for d in dims
    )
    tensor = _enc_varint(1 << 3 | 0) + _enc_varint(elem_type) + _ld(2, dim_msgs)
    return _ld(1, name.encode()) + _ld(2, _ld(1, tensor))


# --------------------------------------------------------------- split
@dataclass(frozen=True)
class SplitInfo:
    table: str
    gather_output: str
    ids_input: str
    vocab: int
    dim: int
    dtype: str
    ids_still_used: bool


def split_embedding(src: Path, body: Path, table: Path, *, min_vocab: int = 32_000) -> SplitInfo:
    """Write `body` (the model with the table's Gather replaced by a graph input named like
    the Gather's output, `SplitInfo.gather_output`) and `table` (the table as ``.npy``).
    Both are written atomically.

    Raises:
        SplitError: if no ``Gather(table, ids)`` over a large 2-D initializer is found.
    """
    with open(src, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        buf = memoryview(mm)
        try:
            return _split(buf, body, table, min_vocab)
        finally:
            buf.release()


def _split(buf: memoryview, body: Path, table_path: Path, min_vocab: int) -> SplitInfo:
    model_fields = list(_fields(buf))
    graph = next((f for f in model_fields if f.number == _MODEL_GRAPH), None)
    if graph is None or not isinstance(graph.value, slice):
        raise SplitError("no graph in the model")
    gspan = graph.value
    gfields = list(_fields(buf, gspan.start, gspan.stop))

    # Large 2-D initializers: name -> (field, dims, dtype, raw slice)
    tables: dict[str, tuple[_Field, list[int], int, slice]] = {}
    for f in gfields:
        if f.number != _GRAPH_INITIALIZER or not isinstance(f.value, slice):
            continue
        dims: list[int] = []
        name, dtype, raw, external = "", 0, None, False
        for t in _fields(buf, f.value.start, f.value.stop):
            if t.number == _TENSOR_DIMS:
                if isinstance(t.value, slice):  # packed
                    pos = t.value.start
                    while pos < t.value.stop:
                        d, pos = _varint(buf, pos)
                        dims.append(d)
                else:
                    dims.append(int(t.value))
            elif t.number == _TENSOR_DATA_TYPE:
                dtype = int(t.value)  # type: ignore[arg-type]
            elif t.number == _TENSOR_NAME and isinstance(t.value, slice):
                name = bytes(buf[t.value]).decode()
            elif t.number == _TENSOR_RAW and isinstance(t.value, slice):
                raw = t.value
            elif t.number == _TENSOR_LOCATION and t.value == 1:
                external = True
        if len(dims) == 2 and dims[0] >= min_vocab and raw is not None and not external and dtype in _DTYPES:
            tables[name] = (f, dims, dtype, raw)

    gathers = []
    consumers: dict[str, int] = {}
    for f in gfields:
        if f.number != _GRAPH_NODE or not isinstance(f.value, slice):
            continue
        inputs = _strings(buf, f.value, _NODE_INPUT)
        for name in inputs:
            consumers[name] = consumers.get(name, 0) + 1
        op = next((bytes(buf[n.value]).decode() for n in _fields(buf, f.value.start, f.value.stop)
                   if n.number == _NODE_OP_TYPE and isinstance(n.value, slice)), "")
        if op == "Gather" and len(inputs) == 2 and inputs[0] in tables:
            gathers.append((f, inputs, _strings(buf, f.value, _NODE_OUTPUT)))
    if len(gathers) != 1:
        raise SplitError(f"expected one Gather over an embedding table, found {len(gathers)}")
    node, (table_name, ids_name), outputs = gathers[0]
    if consumers.get(table_name) != 1:
        raise SplitError(f"the table {table_name!r} is used by other nodes too")
    init, dims, dtype, raw = tables[table_name]
    ids_still_used = consumers.get(ids_name, 0) > 1

    # The table: exact bytes, as .npy (little-endian, C order, like ONNX raw_data).
    little_endian: np.dtype[Any] = np.dtype(_DTYPES[dtype]).newbyteorder("<")
    array: np.ndarray = np.frombuffer(buf[raw], dtype=little_endian).reshape(dims)
    tmp_table = table_path.with_name(table_path.name + ".part")
    with open(tmp_table, "wb") as fh:
        np.lib.format.write_array(fh, array, allow_pickle=False)
    del array

    # The graph without the node and the initializer, with the new input first.
    new_input = _value_info(outputs[0], dtype, ["batch_size", "sequence_length", dims[1]])
    parts: list[bytes | memoryview] = [_ld(_GRAPH_INPUT, new_input)]
    for f in gfields:
        if f is node or f is init:
            continue
        if (f.number == _GRAPH_INPUT and not ids_still_used and isinstance(f.value, slice)
                and _strings(buf, f.value, 1)[:1] == [ids_name]):
            continue  # input_ids is no longer read by the graph
        parts.append(buf[f.start:f.end])
    graph_payload = b"".join(bytes(p) if isinstance(p, memoryview) else p for p in parts)
    tmp_body = body.with_name(body.name + ".part")
    with open(tmp_body, "wb") as fh:
        for f in list(_fields(buf)):
            if f.number == _MODEL_GRAPH:
                fh.write(_ld(_MODEL_GRAPH, graph_payload))
            else:
                fh.write(buf[f.start:f.end])
    tmp_body.replace(body)
    tmp_table.replace(table_path)
    return SplitInfo(table_name, outputs[0], ids_name, dims[0], dims[1], np.dtype(_DTYPES[dtype]).name, ids_still_used)
