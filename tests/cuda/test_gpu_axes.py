"""Explicit GPU coordinates and the existing flat and scalar launch paths."""

import numpy as np
import pytest

from ren.backends.cuda.renderer import CUDARenderer
from ren.buffer import Buffer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import render_kernel, to_program
from ren.ir import AxisType, Node, Op
from ren.ir.node import KernelInfo, ParamArg
from tests.utils import _ring, run_kernel


def _out(size, slot=0):
    return Node(Op.PARAM, dtypes.uint32, arg=ParamArg(slot, size, "cuda:0"))


def _sink(effect):
    return Node.sink(effect).replace(arg=KernelInfo("cuda:0"))


def _coordinates(rows, width, *, weak=False):
    size = 2 * rows * width
    if weak:
        i = Node.range(size, 0, AxisType.WEAK)
        z, y, x = i // (rows * width), i // width % rows, i % width
    else:
        z, y, x = Node.range(2, 2, AxisType.GLOBAL), Node.range(rows, 1, AxisType.GLOBAL), Node.range(width, 0, AxisType.LOCAL)
        i = (z * rows + y) * width + x
    write = _out(size).index(i).store((z * 1_000_000 + y * 1_000 + x).cast(dtypes.uint32))
    return _sink(write.end(i) if weak else write.end(x).end(y).end(z))


@pytest.mark.parametrize("rows,width", [(128, 64), (3, 32)])
def test_explicit_launch(rows, width):
    renderer = CUDARenderer("sm_120")
    program = render_kernel(_coordinates(rows, width), renderer)
    sink, source = program.src
    assert (program.arg.threads, program.arg.global_size, program.arg.local_size) == (0, (1, rows, 2), (width, 1, 1))
    axes = {n.arg: n.src[0].const_val for n in sink.toposort() if n.op is Op.SPECIAL and n.dtype is dtypes.index}
    assert axes == {(AxisType.GLOBAL, 2): 2, (AxisType.GLOBAL, 1): rows, (AxisType.LOCAL, 0): width}
    assert all(f"(unsigned long long){coord}" in source.arg for coord in ("blockIdx.z", "blockIdx.y", "threadIdx.x"))
    assert all(token not in source.arg for token in ("for (", "blockDim", "idx", "return;"))
    assert render_kernel(Node(Op.PROGRAM, src=(sink,)), renderer) is program
    assert render_kernel(program, renderer) is program


@pytest.mark.requires_cuda
@pytest.mark.parametrize("rows,width,weak", [(128, 64, False), (3, 32, False), (128, 64, True), (3, 31, True)])
def test_coordinate_values_and_launch(cuda_device, rows, width, weak):
    body = _coordinates(rows, width, weak=weak)
    program = to_program(body, Device.renderer_for(cuda_device.device))
    runtime = cuda_device.runtime(program)
    size = 2 * rows * width
    if weak:
        assert program.arg.threads == size and f"if (idx >= {size}ULL) return;" in program.src[1].arg
        (block,) = runtime.block
        assert runtime.grid == ((size + block - 1) // block,)
    else:
        assert (runtime.grid, runtime.block) == ((1, rows, 2), (width, 1, 1))
    out = Buffer(cuda_device.device, size * 4)
    out.copyin(memoryview(np.full(size, 0xFFFFFFFF, dtype=np.uint32)).cast("B"))
    run_kernel(body, [out])
    cuda_device.synchronize()
    expected = [z * 1_000_000 + y * 1_000 + x for z in range(2) for y in range(rows) for x in range(width)]
    np.testing.assert_array_equal(np.frombuffer(out.as_buffer(), dtype=np.uint32), expected)


def _serial_planes():
    b, t, j = Node.range(2, 0, AxisType.GLOBAL), Node.range(32, 0, AxisType.LOCAL), Node.range(3, 0)
    i = b * 32 + t
    first = _out(192).index(i + j * 64).store(j.cast(dtypes.uint32)).end(j)
    second = _out(64, 1).index(i).store(i.cast(dtypes.uint32))
    return _sink(Node.sink(first, second).end(t).end(b))


def test_explicit_axes_preserve_serial_planes_and_multiple_outputs():
    program = render_kernel(_serial_planes(), CUDARenderer("sm_120"))
    assert (program.arg.global_size, program.arg.local_size, program.arg.outs) == ((2, 1, 1), (32, 1, 1), (0, 1))
    source = program.src[1].arg
    assert source.count("for (") == 1 and source.index("buf0[") < source.index("buf1[")
    assert "blockIdx.x" in source and "threadIdx.x" in source


def test_explicit_plane_with_constant_expression():
    t = Node.range(32, 0, AxisType.LOCAL)
    for offset in (Node.const(1, dtypes.index) << 5, Node.const(32, dtypes.uint32).cast(dtypes.index)):
        body = _sink(_out(64).index(t + offset).store(t.cast(dtypes.uint32)).end(t))
        assert render_kernel(body, CUDARenderer("sm_120")).arg.local_size == (32, 1, 1)


@pytest.mark.requires_cuda
def test_serial_plane_values(cuda_device):
    first, second = (Buffer(cuda_device.device, size * 4) for size in (192, 64))
    run_kernel(_serial_planes(), [first, second])
    cuda_device.synchronize()
    np.testing.assert_array_equal(np.frombuffer(first.as_buffer(), dtype=np.uint32), np.repeat(np.arange(3), 64))
    np.testing.assert_array_equal(np.frombuffer(second.as_buffer(), dtype=np.uint32), np.arange(64))


def test_large_launch_and_scalar_guard():
    renderer = CUDARenderer("sm_120")
    b, t = Node.range(1 << 28, 0, AxisType.GLOBAL), Node.range(32, 0, AxisType.LOCAL)
    i = b * 32 + t
    large = render_kernel(_sink(_out(1 << 33).index(i).store(i.cast(dtypes.uint32)).end(t).end(b)), renderer)
    assert "(unsigned long long)blockIdx.x" in large.src[1].arg
    scalar = render_kernel(_sink(_out(1).index(Node.const(0, dtypes.index)).store(Node.const(7, dtypes.uint32))), renderer)
    assert scalar.arg.threads == 1 and "if (idx >= 1ULL) return;" in scalar.src[1].arg


@pytest.mark.parametrize("device", ["c", "python"])
def test_unsupported_renderer_rejects_workgroups(device):
    body = _coordinates(3, 32)
    lowered = render_kernel(body, CUDARenderer("sm_120")).src[0]
    for graph in (body, Node(Op.PROGRAM, src=(lowered,))):
        with pytest.raises(ValueError, match="workgroup"):
            render_kernel(graph, Device.renderer_for(device))


def test_explicit_axes_cannot_supply_the_modular_limb():
    i = Node.range(32, 0, AxisType.LOCAL)
    value = (_out(32, 1).index(i).load() + 1).mod_reduce(None)
    ring = _ring(32, [31], dtype=dtypes.uint32)
    body = _sink(_out(32).index(i).store(value).end(i)).replace(arg=KernelInfo("cuda:0", ring))
    with pytest.raises(ValueError, match="modular arithmetic"):
        render_kernel(body, CUDARenderer("sm_120"))


def _invalid_axes():
    b, t = Node.range(2, 0, AxisType.GLOBAL), Node.range(32, 0, AxisType.LOCAL)
    i, out = b * 32 + t, _out(64)
    value = i.cast(dtypes.uint32)
    write = out.index(i).store(value)
    yield "duplicate_end", write.end(t).end(t).end(b)
    yield "missing_end", write.end(b)
    yield "colliding_blocks", out.index(t).store(value).end(t).end(b)
    yield "small_output", _out(63).index(i).store(value).end(t).end(b)
    yield "small_input", out.index(i).store(_out(63, 1).index((b << 5) + t).load()).end(t).end(b)
    yield "overflow_shift", out.index((b << 63) + t).store(value).end(t).end(b)
    yield "overlapping_planes", Node.sink(write, out.index(i).store(value + 1)).end(t).end(b)
    yield "overlapping_blocks", out.index(b * 16 + t).store(value).end(t).end(b)
    yield "overflow", out.index(i + (1 << 62) * b * 4).store(value).end(t).end(b)
    y = Node.range(2, 1, AxisType.GLOBAL)
    yield "aliased_grid", _out(128).index((b + y) * 32 + t).store(value).end(t).end(y).end(b)
    wide = Node.range(1025, 0, AxisType.LOCAL)
    yield "too_many_lanes", _out(1025).index(wide).store(wide.cast(dtypes.uint32)).end(wide)
    for name, axis in (
        ("duplicate_dimension", Node.range(2, 0, AxisType.LOCAL)),
        ("weak", Node.range(2, 1, AxisType.WEAK)),
        ("serial_outer", Node.range(2, 1)),
    ):
        yield name, out.index(axis * 32 + t).store(t.cast(dtypes.uint32)).end(t).end(axis)
    for name, size, dim in (("negative_dim", 1, -1), ("bad_dim", 1, 3), ("zero", 0, 0), ("negative", -1, 0), ("dynamic", b, 0)):
        axis = Node.range(size, dim, AxisType.LOCAL)
        yield name, out.index(axis).store(axis.cast(dtypes.uint32)).end(axis)


@pytest.mark.parametrize("effect", [pytest.param(effect, id=name) for name, effect in _invalid_axes()])
def test_invalid_explicit_axes(effect):
    with pytest.raises(ValueError):
        render_kernel(_sink(effect), CUDARenderer("sm_120"))


def _gidx_program(size):
    i = Node.range(size, 0, AxisType.WEAK).replace(op=Op.GIDX, arg=None)
    sink = _sink(_out(1).index(i).store(i.cast(dtypes.uint32)))
    return Node(Op.PROGRAM, src=(sink,))


@pytest.mark.parametrize("size", [0, -1, pytest.param(_out(1, 1).index(Node.const(0, dtypes.index)).load().cast(dtypes.index), id="dynamic")])
def test_bare_program_requires_positive_constant_gidx(size):
    with pytest.raises(ValueError, match="GIDX"):
        render_kernel(_gidx_program(size), CUDARenderer("sm_120"))


def test_bare_program_keeps_single_item_gidx_guard():
    program = render_kernel(_gidx_program(1), CUDARenderer("sm_120"))
    assert program.arg.threads == 1 and not program.arg.global_size and not program.arg.local_size
    source = program.src[1].arg
    assert "unsigned long long idx =" in source and "if (idx >= 1ULL) return;" in source


def test_bare_program_cannot_bypass_workgroup_validation():
    t = Node.range(32, 0, AxisType.LOCAL).replace(op=Op.SPECIAL)
    gidx = t.replace(op=Op.GIDX, arg=None)
    for i in (t + gidx, gidx + t, t.replace(arg=(AxisType.LOCAL, -1)), t + Node.range(2, 0, AxisType.LOCAL).replace(op=Op.SPECIAL)):
        body = _sink(_out(64).index(i).store(i.cast(dtypes.uint32)))
        with pytest.raises(ValueError):
            render_kernel(Node(Op.PROGRAM, src=(body,)), CUDARenderer("sm_120"))
    with pytest.raises(ValueError):
        render_kernel(Node(Op.PROGRAM, src=(_coordinates(3, 32),)), CUDARenderer("sm_120"))
