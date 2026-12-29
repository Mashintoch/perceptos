"""A small TFLite to ONNX converter for MediaPipe's float models.

Supports exactly the operators BlazeFace and BlazePose use and refuses anything else, so a
wrong file fails loudly. Weights stay float16 in the file (with a Cast to float32), sparse
weights are expanded, and convolutions run in NCHW. Inputs and outputs keep TFLite's names,
shapes and NHWC layout. The output bytes depend only on the input bytes and the pinned
`onnx` version.

    from tflite2onnx import convert
    model = convert(Path("model.tflite").read_bytes(), name="blazeface")
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
IR_VERSION = 8

_OPS = {
    0: "ADD", 2: "CONCATENATION", 3: "CONV_2D", 4: "DEPTHWISE_CONV_2D", 5: "DEPTH_TO_SPACE",
    6: "DEQUANTIZE", 14: "LOGISTIC", 17: "MAX_POOL_2D", 19: "RELU", 21: "RELU6", 22: "RESHAPE",
    23: "RESIZE_BILINEAR", 34: "PAD", 124: "DENSIFY",
}
_TYPES: dict[int, Any] = {0: np.float32, 1: np.float16, 2: np.int32, 3: np.uint8, 4: np.int64, 9: np.int8}
_TO_NCHW, _TO_NHWC = [0, 3, 1, 2], [0, 2, 3, 1]


class Table:
    """Just enough of a FlatBuffers reader: fields by index, as schema.fbs numbers them."""

    def __init__(self, buf: bytes, pos: int) -> None:
        self.buf, self.pos = buf, pos

    @classmethod
    def root(cls, buf: bytes) -> "Table":
        return cls(buf, struct.unpack_from("<I", buf, 0)[0])

    def _field(self, index: int) -> int:
        vtable = self.pos - struct.unpack_from("<i", self.buf, self.pos)[0]
        slot = 4 + 2 * index
        if slot >= struct.unpack_from("<H", self.buf, vtable)[0]:
            return 0
        offset = struct.unpack_from("<H", self.buf, vtable + slot)[0]
        return self.pos + offset if offset else 0

    def _indirect(self, pos: int) -> int:
        return pos + struct.unpack_from("<I", self.buf, pos)[0]

    def scalar(self, index: int, fmt: str, default: Any = 0) -> Any:
        pos = self._field(index)
        return struct.unpack_from("<" + fmt, self.buf, pos)[0] if pos else default

    def table(self, index: int) -> "Table | None":
        pos = self._field(index)
        return Table(self.buf, self._indirect(pos)) if pos else None

    def bytes_(self, index: int) -> bytes:
        pos = self._field(index)
        if not pos:
            return b""
        start = self._indirect(pos)
        return self.buf[start + 4 : start + 4 + struct.unpack_from("<I", self.buf, start)[0]]

    def string(self, index: int) -> str:
        return self.bytes_(index).decode()

    def vector(self, index: int, dtype: Any) -> np.ndarray:
        pos = self._field(index)
        if not pos:
            return np.zeros(0, dtype)
        start = self._indirect(pos)
        return np.frombuffer(self.buf, dtype, struct.unpack_from("<I", self.buf, start)[0], start + 4)

    def tables(self, index: int) -> list["Table"]:
        pos = self._field(index)
        if not pos:
            return []
        start = self._indirect(pos)
        count = struct.unpack_from("<I", self.buf, start)[0]
        return [Table(self.buf, self._indirect(start + 4 + 4 * i)) for i in range(count)]


@dataclass
class Tensor:
    name: str
    shape: list[int]
    dtype: Any
    data: np.ndarray | None


@dataclass
class Op:
    kind: str
    inputs: list[int]
    outputs: list[int]
    options: Table | None


@dataclass
class Graph:
    tensors: list[Tensor]
    ops: list[Op]
    inputs: list[int]
    outputs: list[int]
    normalization: tuple[float, float] | None = field(default=None)


def _sparse_index(table: Table, type_field: int) -> np.ndarray:
    """A SparseIndexVector union: Int32Vector, Uint16Vector or Uint8Vector."""
    dtype = {1: np.int32, 2: np.uint16, 3: np.uint8}[table.scalar(type_field, "B")]
    inner = table.table(type_field + 1)
    assert inner is not None
    return inner.vector(0, dtype).astype(np.int64)


def _densify(values: np.ndarray, shape: list[int], sparsity: Table) -> np.ndarray:
    """Expand TFLite's (TACO-style) sparse encoding into a dense array."""
    order = sparsity.vector(0, np.int32).tolist()
    block_map = sparsity.vector(1, np.int32).tolist()
    levels = sparsity.tables(2)
    rank = len(shape)
    dense_sizes = [int(level.scalar(1, "i")) for level in levels]
    formats = [int(level.scalar(0, "b")) for level in levels]  # 0 dense, 1 CSR
    segments = [_sparse_index(level, 2) if f else None for level, f in zip(levels, formats)]
    indices = [_sparse_index(level, 4) if f else None for level, f in zip(levels, formats)]
    block = [1] * rank
    for i, dim in enumerate(block_map):
        block[dim] = dense_sizes[order.index(rank + i)]
    out = np.zeros(shape, values.dtype)
    cursor = 0

    def walk(level: int, coords: list[int], position: int) -> None:
        nonlocal cursor
        if level == len(order):
            index = [0] * rank
            for lvl, dim in enumerate(order):
                if dim < rank:
                    index[dim] += coords[lvl] * block[dim]
                else:
                    index[block_map[dim - rank]] += coords[lvl]
            out[tuple(index)] = values[position]
            cursor += 1
            return
        if formats[level] == 0:
            size = dense_sizes[level]
            for i in range(size):
                walk(level + 1, coords + [i], position * size + i)
        else:
            seg, idx = segments[level], indices[level]
            assert seg is not None and idx is not None
            for p in range(int(seg[position]), int(seg[position + 1])):
                walk(level + 1, coords + [int(idx[p])], p)

    walk(0, [], 0)
    if cursor != values.size:
        raise ValueError(f"sparse tensor: placed {cursor} of {values.size} values")
    return out


def _normalization(model: Table, buffers: list[Table]) -> tuple[float, float] | None:
    """Mean and std of the image input, from the TFLite metadata."""
    for entry in model.tables(6):
        if entry.string(0) != "TFLITE_METADATA":
            continue
        meta = Table.root(buffers[entry.scalar(1, "I")].bytes_(0))
        for tensor in meta.tables(3)[0].tables(2):
            for unit in tensor.tables(4):
                options = unit.table(1)
                if unit.scalar(0, "B") == 1 and options is not None:
                    return float(options.vector(0, np.float32)[0]), float(options.vector(1, np.float32)[0])
    return None


def parse(buf: bytes) -> Graph:
    if buf[4:8] != b"TFL3":
        raise ValueError("not a TFLite file")
    model = Table.root(buf)
    codes = []
    for code in model.tables(1):
        number = max(code.scalar(0, "b"), code.scalar(3, "i"))
        if number not in _OPS:
            raise ValueError(f"unsupported TFLite operator {number}")
        codes.append(_OPS[number])
    subgraphs = model.tables(2)
    if len(subgraphs) != 1:
        raise ValueError("expected one subgraph")
    graph, buffers = subgraphs[0], model.tables(4)
    tensors = []
    for t in graph.tables(0):
        shape = t.vector(0, np.int32).tolist()
        dtype = _TYPES[t.scalar(1, "b")]
        raw = buffers[t.scalar(2, "I")].bytes_(0)
        data = None
        if raw:
            data = np.frombuffer(raw, dtype)
            sparsity = t.table(6)
            data = data.reshape(shape) if sparsity is None else _densify(data, shape, sparsity)
        tensors.append(Tensor(t.string(3), shape, dtype, data))
    ops = [
        Op(codes[op.scalar(0, "I")], op.vector(1, np.int32).tolist(), op.vector(2, np.int32).tolist(), op.table(4))
        for op in graph.tables(3)
    ]
    return Graph(
        tensors, ops, graph.vector(1, np.int32).tolist(), graph.vector(2, np.int32).tolist(),
        _normalization(model, buffers),
    )


def _pads(same: bool, size: int, kernel: int, stride: int, dilation: int) -> tuple[int, int]:
    if not same:
        return 0, 0
    total = max((-(-size // stride) - 1) * stride + (kernel - 1) * dilation + 1 - size, 0)
    return total // 2, total - total // 2


class _Builder:
    def __init__(self, graph: Graph) -> None:
        self.g = graph
        self.nodes: list[onnx.NodeProto] = []
        self.inits: list[onnx.TensorProto] = []
        self.values: dict[int, str] = {}  # tensor index -> ONNX value (NCHW when rank 4)
        self.const: dict[int, np.ndarray] = {
            i: t.data for i, t in enumerate(graph.tensors) if t.data is not None
        }
        self.count = 0

    def name(self, hint: str) -> str:
        self.count += 1
        return f"{hint}_{self.count}"

    def init(self, array: np.ndarray, hint: str) -> str:
        name = self.name(hint)
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def node(self, op: str, inputs: list[str], hint: str | None = None, **attrs: Any) -> str:
        out = self.name(hint or op.lower())
        self.nodes.append(helper.make_node(op, inputs, [out], name=out, **attrs))
        return out

    def weight(self, array: np.ndarray, hint: str) -> str:
        """A float32 value; stored as float16 when the source was."""
        name = self.init(array, hint)
        return self.node("Cast", [name], to=TensorProto.FLOAT) if array.dtype == np.float16 else name

    def value(self, index: int) -> str:
        if index in self.values:
            return self.values[index]
        array = self.const[index]
        self.values[index] = self.weight(array.transpose(_TO_NCHW) if array.ndim == 4 else array, "const")
        return self.values[index]

    def activation(self, value: str, code: int) -> str:
        if code == 0:
            return value
        if code == 1:
            return self.node("Relu", [value])
        if code == 3:
            return self.node("Clip", [value, self.init(np.float32(0), "lo"), self.init(np.float32(6), "hi")])
        raise ValueError(f"unsupported fused activation {code}")

    def conv(self, op: Op, depthwise: bool) -> str:
        options = op.options
        assert options is not None
        same = options.scalar(0, "b") == 0
        stride_w, stride_h = options.scalar(1, "i"), options.scalar(2, "i")
        base = 4 if depthwise else 3
        if depthwise and options.scalar(3, "i") * self.g.tensors[op.inputs[0]].shape[3] != self.g.tensors[op.outputs[0]].shape[3]:
            raise ValueError("bad depth multiplier")
        activation = options.scalar(base, "b")
        dil_w, dil_h = options.scalar(base + 1, "i", 1), options.scalar(base + 2, "i", 1)
        weights = self.const[op.inputs[1]]
        kernel_h, kernel_w = weights.shape[1:3]
        _, height, width, channels = self.g.tensors[op.inputs[0]].shape
        top, bottom = _pads(same, height, kernel_h, stride_h, dil_h)
        left, right = _pads(same, width, kernel_w, stride_w, dil_w)
        # Conv: OHWI -> OIHW. Depthwise: 1HWC -> C1HW.
        weights = weights.transpose(3, 0, 1, 2) if depthwise else weights.transpose(0, 3, 1, 2)
        inputs = [self.value(op.inputs[0]), self.weight(weights, "weight")]
        if len(op.inputs) > 2 and op.inputs[2] >= 0:
            inputs.append(self.weight(self.const[op.inputs[2]], "bias"))
        out = self.node(
            "Conv", inputs, kernel_shape=[kernel_h, kernel_w], strides=[stride_h, stride_w],
            dilations=[dil_h, dil_w], pads=[top, left, bottom, right], group=channels if depthwise else 1,
        )
        return self.activation(out, activation)

    def convert(self, op: Op) -> str:
        opts = op.options
        first = self.g.tensors[op.inputs[0]]
        out_shape = self.g.tensors[op.outputs[0]].shape
        if op.kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            return self.conv(op, op.kind == "DEPTHWISE_CONV_2D")
        if op.kind == "ADD":
            a, b = (self.g.tensors[i].shape for i in op.inputs)
            if a != b:
                raise ValueError(f"ADD with broadcasting is not supported: {a} + {b}")
            return self.activation(
                self.node("Add", [self.value(i) for i in op.inputs]), opts.scalar(0, "b") if opts else 0
            )
        if op.kind == "RELU":
            return self.activation(self.value(op.inputs[0]), 1)
        if op.kind == "RELU6":
            return self.activation(self.value(op.inputs[0]), 3)
        if op.kind == "LOGISTIC":
            return self.node("Sigmoid", [self.value(op.inputs[0])])
        if op.kind == "MAX_POOL_2D":
            assert opts is not None
            same = opts.scalar(0, "b") == 0
            stride_w, stride_h, kernel_w, kernel_h = (opts.scalar(i, "i") for i in range(1, 5))
            top, bottom = _pads(same, first.shape[1], kernel_h, stride_h, 1)
            left, right = _pads(same, first.shape[2], kernel_w, stride_w, 1)
            out = self.node(
                "MaxPool", [self.value(op.inputs[0])], kernel_shape=[kernel_h, kernel_w],
                strides=[stride_h, stride_w], pads=[top, left, bottom, right],
            )
            return self.activation(out, opts.scalar(5, "b"))
        if op.kind == "PAD":
            pads = self.const[op.inputs[1]].reshape(-1, 2).astype(np.int64)
            if len(first.shape) == 4:
                pads = pads[_TO_NCHW]
            return self.node("Pad", [self.value(op.inputs[0]), self.init(pads.T.reshape(-1), "pads")])
        if op.kind == "CONCATENATION":
            assert opts is not None
            axis = opts.scalar(0, "i") % len(first.shape)
            if len(first.shape) == 4:
                axis = _TO_NCHW.index(axis)
            return self.activation(
                self.node("Concat", [self.value(i) for i in op.inputs], axis=axis), opts.scalar(1, "b")
            )
        if op.kind == "RESHAPE":
            value = self.value(op.inputs[0])
            if len(first.shape) == 4:
                value = self.node("Transpose", [value], perm=_TO_NHWC)
            value = self.node("Reshape", [value, self.init(np.array(out_shape, np.int64), "shape")])
            return self.node("Transpose", [value], perm=_TO_NCHW) if len(out_shape) == 4 else value
        if op.kind == "DEPTH_TO_SPACE":
            assert opts is not None
            return self.node("DepthToSpace", [self.value(op.inputs[0])], blocksize=opts.scalar(0, "i"), mode="DCR")
        if op.kind == "RESIZE_BILINEAR":
            align, half = (opts.scalar(2, "?", False), opts.scalar(3, "?", False)) if opts else (False, False)
            mode = "align_corners" if align else "half_pixel" if half else "asymmetric"
            sizes = np.array([out_shape[i] for i in _TO_NCHW], np.int64)
            return self.node(
                "Resize", [self.value(op.inputs[0]), "", "", self.init(sizes, "sizes")],
                mode="linear", coordinate_transformation_mode=mode,
            )
        raise ValueError(f"unsupported operator {op.kind}")

    def build(self, name: str, metadata: dict[str, str]) -> onnx.ModelProto:
        tensors = self.g.tensors
        inputs, outputs = [], []
        for i in self.g.inputs:
            t = tensors[i]
            inputs.append(helper.make_tensor_value_info(t.name, TensorProto.FLOAT, t.shape))
            self.values[i] = self.node("Transpose", [t.name], perm=_TO_NCHW) if len(t.shape) == 4 else t.name
        for op in self.g.ops:
            target = op.outputs[0]
            if op.kind in ("DEQUANTIZE", "DENSIFY"):  # weights only
                self.const[target] = self.const[op.inputs[0]]
                continue
            self.values[target] = self.convert(op)
        for i in self.g.outputs:
            t = tensors[i]
            outputs.append(helper.make_tensor_value_info(t.name, TensorProto.FLOAT, t.shape))
            transposed = len(t.shape) == 4
            self.nodes.append(
                helper.make_node(
                    "Transpose" if transposed else "Identity", [self.values[i]], [t.name],
                    name=f"output_{len(outputs)}", **({"perm": _TO_NHWC} if transposed else {}),
                )
            )
        graph = helper.make_graph(self.nodes, name, inputs, outputs, self.inits)
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", OPSET)], ir_version=IR_VERSION,
            producer_name="perceptos-tflite2onnx",
        )
        helper.set_model_props(model, dict(sorted(metadata.items())))
        onnx.checker.check_model(model, full_check=True)
        return model


def convert(buf: bytes, name: str, metadata: dict[str, str] | None = None) -> onnx.ModelProto:
    graph = parse(buf)
    meta = dict(metadata or {})
    if graph.normalization is not None:
        mean, std = graph.normalization
        meta["input_range"] = f"[{(0.0 - mean) / std}, {(255.0 - mean) / std}]"
    return _Builder(graph).build(name, meta)
