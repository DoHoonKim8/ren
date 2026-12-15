import shutil

import numpy as np
import pytest

from ren.backends.c.compiler import CCompiler
from ren.buffer import Buffer, BufferSpec
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Node, Op
from ren.ir.call import get_output_slots, linearize
from ren.ir.node import KernelInfo, ParamArg
from ren.ir.spec import validate_kernel
from ren.ring import Domain
from tests.utils import large_prime_ring, render_cuda, run_kernel


@pytest.fixture(
    params=[
        "python",
        pytest.param("c", marks=pytest.mark.skipif(shutil.which(CCompiler().args[0]) is None, reason="requires a C compiler")),
        pytest.param("cuda:0", marks=pytest.mark.requires_cuda),
    ]
)
def device(request):
    return request.param


def _param(slot, size, dtype, device):
    return Node(Op.PARAM, dtype, arg=ParamArg(slot, size, device))


def _sink(device, ring, *effects):
    return Node(Op.SINK, src=effects, arg=KernelInfo(device, ring, Domain.COEFF))


def _run(kernel, device, sizes, dtype, source):
    np_dtype = np.uint32 if dtype is dtypes.uint32 else np.uint64
    buffers = [Buffer(BufferSpec(dtype, size, device)) for size in sizes]
    buffers[1].copyin(memoryview(source.astype(np_dtype)).cast("B"))
    run_kernel(kernel, buffers)
    Device[device].synchronize()
    return np.frombuffer(buffers[0].as_buffer(), dtype=np_dtype)


def _triangular_sums(device):
    """Plane i of the output holds src * (1 + 2 + ... + (i + 1)), summed by an inner loop of i + 1 steps."""
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    extent, planes = ring.storage_size, 4
    out, src = _param(0, planes * extent, dtypes.uint32, device), _param(1, extent, dtypes.uint32, device)
    idx, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    total = Node.register(0, 1, dtypes.uint32, device)
    i = Node.range(planes, 0)
    reset = total.after(i).index(first).store(Node.const(0, dtypes.uint32))
    j = Node.range(i + 1, 1)
    running = total.after(reset, j).index(first)
    value = src.index(idx).load()
    summed = running.store(running.load() + value * (j + 1).cast(dtypes.uint32))
    written = out.index(idx + i * extent).store(total.after(summed.end(j)).index(first).load())
    return _sink(device, ring, written.end(i)), {"i": i, "j": j, "reset": reset, "value": value, "summed": summed, "written": written}


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_loop_accumulates_weighted_planes_in_a_register(device, dtype):
    ring = large_prime_ring(128, dtype)[:2]
    extent, weights = ring.storage_size, (3, 5, 1 << 31)
    out, src = _param(0, extent, dtype, device), _param(1, len(weights) * extent, dtype, device)
    idx, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    acc = Node.register(0, 1, dtype, device)
    cleared = acc.index(first).store(Node.const(0, dtype))
    r = Node.range(len(weights), 0)
    total = acc.after(cleared, r).index(first)
    weight = Node(Op.CONST_ARRAY, dtype, arg=weights).index(r).load()
    summed = total.store(total.load() + src.index(idx + r * extent).load() * weight).end(r)
    kernel = _sink(device, ring, out.index(idx).store(acc.after(summed).index(first).load()))

    source = np.arange(len(weights) * extent, dtype=np.uint64) * 0x9E3779B1 + 7
    result = _run(kernel, device, [extent, len(weights) * extent], dtype, source)
    modulus = 1 << (8 * dtype.itemsize)
    planes = [[int(x) % modulus for x in plane] for plane in source.reshape(len(weights), extent)]
    assert result.tolist() == [sum(plane[k] * w for plane, w in zip(planes, weights)) % modulus for k in range(extent)]


def test_inner_loop_bound_follows_the_outer_variable(device):
    kernel, _ = _triangular_sums(device)
    extent = kernel.arg.ring.storage_size
    source = np.arange(extent, dtype=np.uint64) + 1
    result = _run(kernel, device, [4 * extent, extent], dtypes.uint32, source)
    assert result.tolist() == [int(x) * (i + 1) * (i + 2) // 2 for i in range(4) for x in source]


def test_loop_store_behind_a_top_level_store_is_an_output(device):
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    extent, planes = ring.storage_size, 3
    sizes = (extent, extent, planes * extent)
    out, src, copies = (_param(slot, size, dtypes.uint32, device) for slot, size in enumerate(sizes))
    idx, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    acc = Node.register(0, 1, dtypes.uint32, device)
    cleared = acc.index(first).store(Node.const(0, dtypes.uint32))
    r = Node.range(planes, 0)
    value = src.index(idx).load()
    copied = copies.index(idx + r * extent).store(value)
    total = acc.after(cleared, copied).index(first)
    summed = total.store(total.load() + value).end(r)
    # The SINK lists one STORE; the loop that writes `copies` is reached through the register it reads.
    kernel = _sink(device, ring, out.index(idx).store(acc.after(summed).index(first).load()))
    assert set(get_output_slots(kernel)) == {0, 2}

    buffers = [Buffer(BufferSpec(dtypes.uint32, size, device)) for size in sizes]
    source = np.arange(extent, dtype=np.uint32) + 1
    buffers[1].copyin(memoryview(source).cast("B"))
    run_kernel(kernel, buffers)
    Device[device].synchronize()
    np.testing.assert_array_equal(np.frombuffer(buffers[0].as_buffer(), dtype=np.uint32), planes * source)
    np.testing.assert_array_equal(np.frombuffer(buffers[2].as_buffer(), dtype=np.uint32), np.tile(source, planes))


def test_top_level_register_store_is_private():
    ring = large_prime_ring(4, dtypes.uint32)[:1]
    out = _param(0, ring.n, ring.dtype, "python")
    reg = Node.register(1, 1, ring.dtype, "python")
    idx = Node(Op.GIDX, dtypes.index)
    value = idx.cast(ring.dtype)
    kernel = _sink("python", ring, out.index(idx).store(value), reg.index(Node.const(0, dtypes.index)).store(value))
    validate_kernel(tuple(kernel.toposort()))
    assert get_output_slots(kernel) == (0,)


@pytest.mark.parametrize("via_index", [False, True])
def test_register_read_precedes_a_folded_store(device, via_index):
    ring = large_prime_ring(4, dtypes.uint64)[:1]
    out, src = (_param(i, ring.n, ring.dtype, device) for i in range(2))
    idx, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    reg = Node.register(0, 1, ring.dtype, device)
    init = reg.index(first).store(src.index(idx).load())
    slot = reg.after(init).index(first)
    old = slot.load()
    read = src.index((old - 1).cast(dtypes.index)).load() if via_index else old
    cleared = slot.store((read.cast(dtypes.uint128) * 0).cast(ring.dtype))
    value = reg.after(cleared).index(first).load() + old
    kernel = _sink(device, ring, out.index(idx).store(value))
    source = np.arange(1, ring.n + 1, dtype=np.uint64)
    np.testing.assert_array_equal(_run(kernel, device, [ring.n, ring.n], ring.dtype, source), source)


def test_linearize_nests_loop_bodies_and_hoists_outer_values():
    kernel, nodes = _triangular_sums("python")
    order = linearize(kernel)
    at = {node: position for position, node in enumerate(order)}
    assert [node.op for node in order if node.op in {Op.RANGE, Op.END}] == [Op.RANGE, Op.RANGE, Op.END, Op.END]
    # The input word does not change between iterations, and the reset belongs to the outer loop only.
    assert at[nodes["value"]] < at[nodes["i"]] < at[nodes["reset"]] < at[nodes["j"]] < at[nodes["summed"]] < at[nodes["written"]]
    assert order[-1] is kernel

    idx = Node(Op.GIDX, dtypes.index)
    out, src = _param(0, 128, dtypes.uint32, "python"), _param(1, 128, dtypes.uint32, "python")
    flat = _sink("python", kernel.arg.ring, out.index(idx).store(src.index(idx).load() + 1))
    assert linearize(flat) == tuple(flat.toposort())


def test_cuda_reads_a_loop_invariant_value_before_the_loop():
    kernel, _ = _triangular_sums("python")
    source = render_cuda(kernel)
    assert source.count("__ldg(&buf1[idx])") == 1
    assert source.index("__ldg(&buf1[idx])") < source.index("for (")


def _invalid_kernels():
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    extent = ring.storage_size
    out, src = _param(0, 3 * extent, dtypes.uint32, "python"), _param(1, extent, dtypes.uint32, "python")
    idx, first = Node(Op.GIDX, dtypes.index), Node.const(0, dtypes.index)
    value, zero = src.index(idx).load(), Node.const(0, dtypes.uint32)
    reg = Node.register(0, 2, dtypes.uint32, "python")
    r = Node.range(3, 0)

    def sink(*effects):
        return _sink("python", ring, *effects)

    wide = Node.register(0, 1, dtypes.uint128, "python")
    yield (
        "wide_register",
        sink(out.index(idx).store(wide.after(wide.index(first).store(value.cast(dtypes.uint128))).index(first).load().cast(dtypes.uint32))),
        "Invalid IR node",
    )

    # The first value read and the second STORE have no dependency path between them.
    written = reg.index(first).store(value)
    early = reg.after(written).index(first).load()
    late = reg.after(reg.after(written).index(first).store(zero)).index(first).load()
    yield "unordered_register_access", sink(out.index(idx).store(early + late)), "ordered by dependencies"

    by_item = reg.index(idx).store(value)
    yield "register_index_per_work_item", sink(out.index(idx).store(reg.after(by_item).index(idx).load())), "differs between work items"

    past_end = reg.after(r).index(r).store(value).end(r)
    yield "register_index_out_of_range", sink(out.index(idx).store(reg.after(past_end).index(first).load())), "register index out of range"

    yield "open_loop", sink(out.index(idx + r * extent).store(value)), "no END closes"
    yield "repeated_plane", sink(out.index(idx).store(value + r.cast(dtypes.uint32)).end(r)), "disjoint in-bounds stores"
    yield "plane_past_the_buffer", sink(out.index(idx + (r + 1) * extent).store(value).end(r)), "disjoint in-bounds stores"

    same_id = Node.range(2, 0)
    twice = out.index(idx + r * extent).store(value).end(r), reg.after(same_id).index(same_id).store(value).end(same_id)
    yield "repeated_loop_id", sink(*twice), "one RANGE per loop id"

    per_item = Node.range(value.cast(dtypes.index), 1)
    yield "bound_per_work_item", sink(out.index(idx + per_item * extent).store(value).end(per_item)), "differs between work items"

    negative = Node.range(-1, 0)
    yield "negative_bound", sink(out.index(idx + negative * extent).store(value).end(negative)), "loop bound or index"

    inner = Node.range(1 - r, 1)
    yield "negative_inner_bound", sink(reg.after(inner).index(first).store(value).end(inner).end(r)), "loop bound or index"

    oversized = Node.range(1 << 63, 0)
    yield "oversized_bound", sink(reg.after(oversized).index(first).store(value).end(oversized)), "loop bound or index"

    # At i == 0, unsigned index arithmetic would select the second plane twice.
    i = Node.range(2, 0)
    offset = (i - 1 < 0).where(first, extent)
    yield "negative_intermediate", sink(out.index(idx + offset).store(value).end(i)), "disjoint in-bounds stores"


@pytest.mark.parametrize(("kernel", "message"), [pytest.param(kernel, message, id=name) for name, kernel, message in _invalid_kernels()])
def test_loops_and_registers_are_validated(kernel, message):
    with pytest.raises(ValueError, match=message):
        validate_kernel(tuple(kernel.toposort()))
