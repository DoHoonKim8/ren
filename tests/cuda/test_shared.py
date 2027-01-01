"""Block-wide exchanges through static CUDA shared storage."""

import numpy as np
import pytest

from ren.backends.cuda.renderer import CUDARenderer
from ren.buffer import Buffer
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import linearize, lower_calls, render_kernel, to_program
from ren.engine.memory import plan_memory
from ren.ir import AxisType, Node, Op
from ren.ir.call import kernel_params
from ren.ir.node import AddrSpace, KernelInfo, ParamArg
from tests.utils import run_kernel


def _param(slot, size):
    return Node(Op.PARAM, dtypes.uint32, arg=ParamArg(slot, size, "cuda:0"))


def _sink(effect):
    return Node.sink(effect).replace(arg=KernelInfo("cuda:0"))


def _exchange(blocks=2, *, two_planes=False):
    out, src = (_param(slot, blocks * 64) for slot in (0, 1))
    b, t = Node.range(blocks, 0, AxisType.GLOBAL), Node.range(64, 0, AxisType.LOCAL)
    i = b * 64 + t
    tile = Node.shared(0, 128 if two_planes else 64, dtypes.uint32, "cuda:0")
    value = src.index(i).load()
    writes = [tile.index(t).store(value)]
    if two_planes:
        writes.append(tile.index(t + 64).store(value + 1))
    ready = tile.after(Node.barrier(*writes))
    peer = (t + 32) % 64
    result = ready.index(peer).load()
    if two_planes:
        result = result + ready.index(peer + 64).load()
    return _sink(out.index(i).store(result).end(t).end(b))


@pytest.mark.parametrize("planes", [1, 2])
def test_shared_exchange_order_and_bindings(planes):
    body = _exchange(two_planes=planes == 2)
    with Context(DEV="cuda:sm_120"):
        params = kernel_params(body.toposort())
        planned = plan_memory(lower_calls(Node.linear(body.call(*params))))
        program = render_kernel(body, CUDARenderer("sm_120"))
    assert planned.src[0].inputs == params == program.arg.params
    assert tuple(p.arg.slot for p in params) == (0, 1) and program.arg.outs == (0,)
    assert not any(n.op in (Op.ALLOC, Op.BUFFER) for n in planned.toposort())
    assert program.arg.shared_mem == program.arg.threads == 0
    sink, source = program.src
    for nodes in (tuple(body.toposort()), linearize(sink)):
        (tile,) = (n for n in nodes if n.op is Op.BUFFER)
        assert tile.arg.addrspace is AddrSpace.LOCAL and tile.arg.size == 64 * planes
        (barrier,) = (n for n in nodes if n.op is Op.BARRIER)
        (ready,) = (n for n in nodes if n.op is Op.AFTER)
        assert barrier.dtype is dtypes.void and ready.src == (tile, barrier)
        writes = tuple(n for n in nodes if n.op is Op.STORE and n.src[0].src[0] is tile)
        reads = tuple(n for n in nodes if n.op is Op.LOAD and n.src[0].src[0] is ready)
        assert len(writes) == len(reads) == planes and barrier.src == writes
        assert nodes.index(writes[-1]) < nodes.index(barrier) < nodes.index(ready) < nodes.index(reads[0])
    assert source.arg.count("__syncthreads()") == 1 and "return;" not in source.arg
    before, after = source.arg.split("__syncthreads();")
    assert f"__shared__ unsigned int tile0[{64 * planes}];" in before
    assert before.count("tile0[") == planes + 1 and after.count("tile0[") == planes
    assert "__ldg(&buf1[" in before and "__ldg" not in after


@pytest.mark.requires_cuda
@pytest.mark.parametrize("blocks,two_planes", [(2, False), (5, False), (3, True)])
def test_block_exchange(cuda_device, blocks, two_planes):
    body = _exchange(blocks, two_planes=two_planes)
    data = np.arange(blocks * 64, dtype=np.uint32)
    if blocks > 2:
        data = data * 97 + 13
    expected = data.reshape(blocks, 2, 32)[:, ::-1].flatten()
    if two_planes:
        expected = 2 * expected + 1
    out, src = (Buffer(cuda_device.device, data.nbytes) for _ in range(2))
    src.copyin(memoryview(data).cast("B"))
    out.copyin(memoryview(np.full_like(data, 0xFFFFFFFF)).cast("B"))
    runtime = cuda_device.runtime(to_program(body, Device.renderer_for(cuda_device.device)))
    assert (runtime.grid, runtime.block, runtime.shared_mem, len(runtime.argtypes)) == ((blocks, 1, 1), (64, 1, 1), 0, 2)
    run_kernel(body, [out, src])
    cuda_device.synchronize()
    np.testing.assert_array_equal(np.frombuffer(out.as_buffer(), dtype=np.uint32), expected)


def test_shared_and_register_slots_have_separate_names():
    tile, reg = (make(0, 64, dtypes.uint32, "cuda:0") for make in (Node.shared, Node.register))
    y, x = Node.range(2, 1, AxisType.LOCAL), Node.range(32, 0, AxisType.LOCAL)
    lane, zero = y * 32 + x, Node.const(0, dtypes.index)
    init = reg.index(zero).store(lane.cast(dtypes.uint32))
    write = tile.index(lane).store(reg.after(init).index(zero).load())
    value = tile.after(Node.barrier(write)).index((lane + 32) % 64).load()
    body = _sink(_param(0, 64).index(lane).store(value).end(x).end(y))
    program = render_kernel(body, CUDARenderer("sm_120"))
    assert program.arg.local_size == (32, 2, 1)
    assert "unsigned int reg0[64];" in program.src[1].arg
    assert "__shared__ unsigned int tile0[64];" in program.src[1].arg


def _invalid_exchanges():
    t = Node.range(64, 0, AxisType.LOCAL)
    value, peer = t.cast(dtypes.uint32), (t + 32) % 64
    tile = Node.shared(0, 128, dtypes.uint32, "cuda:0")
    other = Node.shared(1, 64, dtypes.uint32, "cuda:0")
    write = tile.index(t).store(value)
    ready = tile.after(Node.barrier(write))
    out = _param(0, 128)

    def read(buf, idx=peer):
        return out.index(t).store(buf.index(idx).load()).end(t)

    yield "direct", read(tile)
    yield "after_store", read(tile.after(write))
    yield "empty_barrier", read(tile.after(Node.barrier()))
    yield "non_store_dep", read(tile.after(Node.barrier(value)))
    yield "duplicate_dep", read(tile.after(Node.barrier(write, write)))
    yield "wrong_dtype", read(tile.after(Node.barrier(write).replace(dtype=dtypes.uint32)))
    bad_slot = Node.shared(-1, 64, dtypes.uint32, "cuda:0")
    yield "negative_slot", read(bad_slot.after(Node.barrier(bad_slot.index(t).store(value))))
    conflict = Node.shared(0, 64, dtypes.uint32, "cuda:0")
    yield "duplicate_slot", read(tile.after(Node.barrier(write, conflict.index(t).store(value))))
    yield "wrong_buffer", read(other.after(Node.barrier(write)))
    yield "overlapping_writes", read(tile.after(Node.barrier(write, tile.index(t).store(value + 1))))
    yield "omitted_store", Node.sink(tile.index(t + 64).store(value), out.index(t).store(ready.index(peer).load())).end(t)
    yield "unpublished_update", Node.sink(ready.index(t + 64).store(value), out.index(t).store(ready.index(peer).load())).end(t)
    yield "write_out_of_range", read(tile.after(Node.barrier(tile.index(t + 128).store(value))))
    yield "read_out_of_range", read(ready, peer + 128)
    yield "uninitialized", read(ready, peer + 64)
    yield "bad_modulus", read(ready, (t + 32) % 128)
    yield "misaligned", read(ready, t + 1)
    yield "colliding_writes", read(tile.after(Node.barrier(tile.index(t % 32).store(value))))
    yield "unrelated_dep", read(tile.after(Node.barrier(write, _param(1, 64).index(t).store(value))))
    second = tile.after(Node.barrier(tile.index(t + 64).store(value)))
    yield "two_barriers", out.index(t).store(ready.index(peer).load() + second.index(peer + 64).load()).end(t)
    yield "in_place_without_exchange", out.index(t).store(out.index(t).load() + 1).end(t)
    for name, j in (("loop", Node.range(2, 0)), ("varying_loop", Node.range(t + 1, 0))):
        inside = tile.index(t).store(value + j.cast(dtypes.uint32))
        result = tile.after(Node.barrier(inside)).index(peer).load()
        yield name, out.index(t + j * 64).store(result).end(j).end(t)


@pytest.mark.parametrize("effect", [pytest.param(effect, id=name) for name, effect in _invalid_exchanges()])
def test_invalid_exchanges(effect):
    with pytest.raises(ValueError):
        render_kernel(_sink(effect), CUDARenderer("sm_120"))


def test_shared_needs_a_local_axis_even_in_a_lowered_program():
    tile = Node.shared(0, 1, dtypes.uint32, "cuda:0")
    zero = Node.const(0, dtypes.index)
    ready = tile.after(Node.barrier(tile.index(zero).store(Node.const(1, dtypes.uint32))))
    for buf in (tile, ready):
        body = _sink(_param(0, 1).index(zero).store(buf.index(zero).load()))
        for graph in (body, Node(Op.PROGRAM, src=(body,))):
            with pytest.raises(ValueError, match="LOCAL"):
                render_kernel(graph, CUDARenderer("sm_120"))


@pytest.mark.parametrize("device", ["python", "c"])
def test_shared_requires_workgroup_support(device):
    body = _exchange()
    lowered = render_kernel(body, CUDARenderer("sm_120")).src[0]
    for graph in (body, Node(Op.PROGRAM, src=(lowered,))):
        with pytest.raises(ValueError, match="workgroup"):
            render_kernel(graph, Device.renderer_for(device))


def _invalid_workgroups():
    t, b = Node.range(4, 0, AxisType.LOCAL), Node.range(2, 0, AxisType.GLOBAL)
    i, peer = b * 4 + t, (t + 1) % 4
    out = _param(0, 8)
    tile = Node.shared(0, 4, dtypes.uint32, "cuda:0")

    def exchange(value):
        return tile.after(Node.barrier(tile.index(t).store(value)))

    def write(value):
        return out.index(i).store(value).end(t).end(b)

    ready = exchange(t.cast(dtypes.uint32))
    read = ready.index(peer).load()
    yield "unrelated_barrier", write(read + out.index(i).load())
    yield "cross_block_read", write(exchange(out.index((1 - b) * 4 + t).load()).index(peer).load())
    yield "different_block_stride", write(exchange(out.index(b * 2 + t).load()).index(peer).load())
    yield "missing_block_stride", write(exchange(out.index(t).load()).index(peer).load())
    yield "partial_footprint", write(exchange(out.index(b * 4 + t % 2).load()).index(peer).load())
    early = out.index(i).store(t.cast(dtypes.uint32))
    late = _param(1, 8).index(i).store(exchange(out.index(i).load()).index(peer).load())
    yield "early_output", Node.sink(early, late).end(t).end(b)
    yield "unsafe_reuse", write(tile.after(Node.barrier(ready.index(t).store(read))).index(t).load())
    yield "unordered_reuse", write(read + tile.after(Node.barrier(ready.index(peer).store(t.cast(dtypes.uint32)))).index(t).load())
    reused = tile.after(Node.barrier(ready.index(peer).store(read)))
    yield "stale_read", write(ready.index(t).load() + reused.index(t).load())


@pytest.mark.parametrize("effect", [pytest.param(effect, id=name) for name, effect in _invalid_workgroups()])
def test_reject_workgroup_races(effect):
    with pytest.raises(ValueError):
        render_kernel(_sink(effect), CUDARenderer("sm_120"))


def test_ordered_in_place_exchange_and_reuse():
    b, t = Node.range(2, 0, AxisType.GLOBAL), Node.range(4, 0, AxisType.LOCAL)
    out = _param(0, 8)
    i, peer = b * 4 + t, (t + 1) % 4
    tile = Node.shared(0, 4, dtypes.uint32, "cuda:0")
    ready = tile.after(Node.barrier(tile.index(t).store(out.index(i).load())))
    next_tile = tile.after(Node.barrier(ready.index(peer).store(ready.index(peer).load() + 1)))
    body = _sink(out.index(i).store(next_tile.index(t).load()).end(t).end(b))
    program = render_kernel(body, CUDARenderer("sm_120"))
    assert program.src[1].arg.count("__syncthreads()") == 2
    assert render_kernel(Node(Op.PROGRAM, src=(program.src[0],)), CUDARenderer("sm_120")) is program
