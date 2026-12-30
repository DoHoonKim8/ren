import numpy as np
import pytest

from ren.backends.c.compiler import CCompiler
from ren.backends.python import PythonRenderer
from ren.buffer import Buffer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine import compile_linear, link_linear, run_linear
from ren.engine.codegen import linearize, lower_kernel, render_kernel, to_program
from ren.engine.schedule import export, schedule
from ren.ir import AxisType, Node, Op
from ren.ir.call import get_output_slots
from ren.ir.node import KernelInfo, ParamArg
from ren.ir.spec import validate_kernel
from tests.utils import render_cuda, run_kernel


@pytest.fixture(
    params=[
        "python",
        pytest.param("c", marks=pytest.mark.skipif(not CCompiler().is_available(), reason="requires a C compiler")),
        pytest.param("cuda:0", marks=pytest.mark.requires_cuda),
    ]
)
def device(request):
    return request.param


def _param(slot, size, dtype, device):
    return Node(Op.PARAM, dtype, arg=ParamArg(slot, size, device))


def _sink(device, *effects):
    return Node(Op.SINK, src=effects, arg=KernelInfo(device))


def _run(kernel, device, sizes, dtype, source):
    np_dtype = np.uint32 if dtype is dtypes.uint32 else np.uint64
    buffers = [Buffer(device, size * dtype.itemsize) for size in sizes]
    buffers[1].copyin(memoryview(source.astype(np_dtype)).cast("B"))
    run_kernel(kernel, buffers)
    Device[device].synchronize()
    return np.frombuffer(buffers[0].as_buffer(), dtype=np_dtype)


def test_single_work_item_without_a_global_index(device):
    out, src = (_param(i, 1, dtypes.uint64, device) for i in range(2))
    zero = Node.const(0, dtypes.index)
    kernel = _sink(device, out.index(zero).store(src.index(zero).load() + 1))
    assert to_program(kernel, Device.renderer_for(device)).arg.threads == 1
    np.testing.assert_array_equal(_run(kernel, device, [1, 1], dtypes.uint64, np.array([41])), [42])


@pytest.mark.parametrize("size", [1, 4])
def test_store_snapshots_counters_before_update(device, size):
    counter, first = (Node.new_buffer(device, size, dtypes.uint64) for _ in range(2))
    initial = np.arange(size, dtype=np.uint64)
    counter.buffer.copyin(memoryview(initial).cast("B"))
    snapshot = first.after(first.store(counter))
    update = counter.store(snapshot + 3)
    body, bindings = export(Node.sink(snapshot.after(update)))
    linear = link_linear(compile_linear(schedule(body)), bindings)
    for start in (0, 3, 6):
        run_linear(linear)
        np.testing.assert_array_equal(first.as_typed_buffer(), initial + start)
        np.testing.assert_array_equal(counter.as_typed_buffer(), initial + start + 3)


def _triangular_sums(device, extent=128):
    """Compute src * (1 + ... + (i + 1)) for each plane, then scale the result by 1 and 2."""
    planes = 4
    out, src = _param(0, 2 * planes * extent, dtypes.uint32, device), _param(1, extent, dtypes.uint32, device)
    idx, first = Node.range(extent, 0, AxisType.WEAK), Node.const(0, dtypes.index)
    total = Node.register(0, 1, dtypes.uint32, device)
    scale, i = Node.range(2, 1), Node.range(planes, 2)
    reset = total.after(i).index(first).store(Node.const(0, dtypes.uint32))
    j = Node.range(i + 1, 3)
    running = total.after(reset, j).index(first)
    value = src.index(idx).load()
    summed = running.store(running.load() + value * (j + 1).cast(dtypes.uint32))
    result = total.after(summed.end(j)).index(first).load()
    written = out.index(idx + (scale * planes + i) * extent).store(result * (scale + 1).cast(dtypes.uint32))
    kernel = _sink(device, written.end(i).end(scale).end(idx))
    return kernel, {"idx": idx, "i": i, "j": j, "reset": reset, "value": value, "summed": summed, "written": written}


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_loop_accumulates_weighted_planes_in_a_register(device, dtype):
    extent, weights = 256, (3, 5, 1 << 31)
    out, src = _param(0, extent, dtype, device), _param(1, len(weights) * extent, dtype, device)
    idx, first = Node.range(extent, 0, AxisType.WEAK), Node.const(0, dtypes.index)
    acc = Node.register(0, 1, dtype, device)
    cleared = acc.after(idx).index(first).store(Node.const(0, dtype))
    r = Node.range(len(weights), 1)
    total = acc.after(cleared, r).index(first)
    weight = Node(Op.CONST_ARRAY, dtype, arg=weights).index(r).load()
    summed = total.store(total.load() + src.index(idx + r * extent).load() * weight).end(r)
    kernel = _sink(device, out.index(idx).store(acc.after(summed).index(first).load()).end(idx))

    source = np.arange(len(weights) * extent, dtype=np.uint64) * 0x9E3779B1 + 7
    result = _run(kernel, device, [extent, len(weights) * extent], dtype, source)
    modulus = 1 << (8 * dtype.itemsize)
    planes = [[int(x) % modulus for x in plane] for plane in source.reshape(len(weights), extent)]
    assert result.tolist() == [sum(plane[k] * w for plane, w in zip(planes, weights)) % modulus for k in range(extent)]


def test_inner_loop_bound_follows_the_outer_variable(device):
    extent = 37
    kernel, _ = _triangular_sums(device, extent)
    source = np.arange(extent, dtype=np.uint64) + 1
    result = _run(kernel, device, [8 * extent, extent], dtypes.uint32, source)
    assert result.tolist() == [scale * int(x) * (i + 1) * (i + 2) // 2 for scale in (1, 2) for i in range(4) for x in source]


def test_loop_store_behind_a_top_level_store_is_an_output(device):
    extent, planes = 128, 3
    sizes = (extent, extent, planes * extent)
    out, src, copies = (_param(slot, size, dtypes.uint32, device) for slot, size in enumerate(sizes))
    idx, first = Node.range(extent, 0, AxisType.WEAK), Node.const(0, dtypes.index)
    acc = Node.register(0, 1, dtypes.uint32, device)
    cleared = acc.after(idx).index(first).store(Node.const(0, dtypes.uint32))
    r = Node.range(planes, 1)
    value = src.index(idx).load()
    copied = copies.index(idx + r * extent).store(value)
    total = acc.after(cleared, r).index(first)
    summed = Node.sink(copied, total.store(total.load() + value)).end(r)
    # The outer loop has one direct STORE; the loop that writes `copies` is reached through the register it reads.
    kernel = _sink(device, out.index(idx).store(acc.after(summed).index(first).load()).end(idx))
    assert set(get_output_slots(kernel)) == {0, 2}

    buffers = [Buffer(device, size * dtypes.uint32.itemsize) for size in sizes]
    source = np.arange(extent, dtype=np.uint32) + 1
    buffers[1].copyin(memoryview(source).cast("B"))
    run_kernel(kernel, buffers)
    Device[device].synchronize()
    np.testing.assert_array_equal(np.frombuffer(buffers[0].as_buffer(), dtype=np.uint32), planes * source)
    np.testing.assert_array_equal(np.frombuffer(buffers[2].as_buffer(), dtype=np.uint32), np.tile(source, planes))


def test_top_level_register_store_is_private():
    extent, dtype = 4, dtypes.uint32
    out = _param(0, extent, dtype, "python")
    reg = Node.register(1, 1, dtype, "python")
    idx = Node.range(extent, 0, AxisType.WEAK)
    value = idx.cast(dtype)
    kernel = _sink("python", Node.sink(out.index(idx).store(value), reg.index(Node.const(0, dtypes.index)).store(value)).end(idx))
    validate_kernel(tuple(kernel.toposort()))
    assert get_output_slots(kernel) == (0,)


@pytest.mark.parametrize("via_index", [False, True])
def test_register_read_precedes_a_folded_store(device, via_index):
    extent, dtype = 4, dtypes.uint64
    out, src = (_param(i, extent, dtype, device) for i in range(2))
    idx, first = Node.range(extent, 0, AxisType.WEAK), Node.const(0, dtypes.index)
    reg = Node.register(0, 1, dtype, device)
    init = reg.index(first).store(src.index(idx).load())
    slot = reg.after(init).index(first)
    old = slot.load()
    read = src.index((old - 1).cast(dtypes.index)).load() if via_index else old
    cleared = slot.store((read.cast(dtypes.uint128) * 0).cast(dtype))
    value = reg.after(cleared).index(first).load() + old
    kernel = _sink(device, out.index(idx).store(value).end(idx))
    source = np.arange(1, extent + 1, dtype=np.uint64)
    np.testing.assert_array_equal(_run(kernel, device, [extent, extent], dtype, source), source)


def test_linearize_nests_loop_bodies_and_hoists_outer_values():
    kernel, nodes = _triangular_sums("python")
    order = linearize(kernel)
    at = {node: position for position, node in enumerate(order)}
    assert [node.op for node in order if node.op in {Op.RANGE, Op.END}] == [Op.RANGE] * 4 + [Op.END] * 4
    # Read the input once and reset the sum before each plane.
    assert at[nodes["idx"]] < at[nodes["value"]] < at[nodes["i"]] < at[nodes["reset"]] < at[nodes["j"]] < at[nodes["summed"]] < at[nodes["written"]]
    assert order[-1] is kernel

    idx = Node.range(128, 0, AxisType.WEAK)
    out, src = _param(0, 128, dtypes.uint32, "python"), _param(1, 128, dtypes.uint32, "python")
    flat = lower_kernel(_sink("python", out.index(idx).store(src.index(idx).load() + 1).end(idx)), PythonRenderer())
    assert linearize(flat) == tuple(flat.toposort())


def test_cuda_reads_a_loop_invariant_value_before_the_loop():
    kernel, _ = _triangular_sums("python")
    source = render_cuda(kernel)
    assert source.count("__ldg(&buf1[idx])") == 1
    assert source.index("__ldg(&buf1[idx])") < source.index("for (")


def test_write_only_contiguous_row_per_work_item():
    dst = _param(0, 16, dtypes.uint64, "c")
    p, j = Node.range(2, 0, AxisType.WEAK), Node.range(8, 1)
    kernel = _sink("c", dst.index(p * 8 + j).store(j.cast(dtypes.uint64)).end(j).end(p))
    assert render_kernel(kernel, Device.renderer_for("c")).arg.outs == (0,)


@pytest.mark.parametrize("layout", ["partial", "interleaved", "direct"])
def test_mutable_output_order_is_independent_of_layout(layout):
    out = _param(0, 9 if layout == "direct" else 8, dtypes.uint32, "c")
    p, one = Node.range(2, 0, AxisType.WEAK), Node.const(1, dtypes.uint32)
    if layout == "direct":
        init, index = out.index(p).store(one), p
    elif layout == "partial":
        j = Node.range(3, 1)
        init, index = out.index(p * 4 + j).store(one).end(j), p * 4 + 2
    else:
        j = Node.range(4, 1)
        init, index = out.index(p + 2 * j).store(one).end(j), p + 6
    item = out.after(init).index(index)
    kernel = _sink("c", item.store(item.load() + 1).end(p))
    assert render_kernel(kernel, Device.renderer_for("c")).arg.outs == (0,)


def test_mutable_output_load_is_snapshotted_before_update():
    out = _param(0, 8, dtypes.uint32, "c")
    i, j = Node.range(2, 0, AxisType.WEAK), Node.range(4, 1)
    init = out.index(i * 4 + j).store(j.cast(dtypes.uint32)).end(j)
    item = out.after(init).index(i * 4 + 1)
    kernel = _sink("c", item.store(item.load() + 1).end(i))
    source = render_kernel(kernel, Device.renderer_for("c")).src[1].arg
    assert " = buf0[" in source


def _invalid_mutable_outputs():
    dtype = dtypes.uint32
    out = _param(0, 8, dtype, "c")
    i, j = Node.range(2, 0, AxisType.WEAK), Node.range(4, 1)
    base, value = i * 4, Node.const(1, dtype)
    init = out.index(base + j).store(value).end(j)
    row = out.after(init)
    item = row.index(base + 1)

    def sink(*effects):
        return _sink("c", Node.sink(*effects).end(i))

    for device in ("python", "cuda:0"):
        kernel = _sink(device, item.store(item.load()).end(i))
        yield f"mutable_{device}", kernel, "in a C kernel"

    outside = out.index(Node.const(0, dtypes.index)).store(value)
    yield "outside_work_item", sink(out.after(outside).index(i).store(value)), "direct STORE"
    yield "no_work_range", _sink("c", out.after(outside).index(Node.const(0, dtypes.index)).store(value)), "outer work range"
    yield "bare_store", sink(out.index(base + 1).store(item.load())), "direct STORE"
    yield "bare_load", sink(item.store(out.index(base + 1).load())), "direct STORE"
    yield "unmarked", sink(out.index(i).store(out.index(i).load())), "cannot read its output"
    yield "unordered", sink(item.store(value), row.index(base + 2).store(item.load())), "ordered by dependencies"
    yield "wrapper", sink(item.store(row + value)), "must be indexed"

    reg = Node.register(0, 1, dtype, "c")
    unrelated = reg.index(Node.const(0, dtypes.index)).store(value)
    yield "unrelated", sink(init, out.after(unrelated).index(base + 1).store(value)), "same output"


def _invalid_kernels():
    yield from _invalid_mutable_outputs()

    extent = 128
    out, src = _param(0, 3 * extent, dtypes.uint32, "python"), _param(1, extent, dtypes.uint32, "python")
    idx, first = Node.range(extent, 0, AxisType.WEAK), Node.const(0, dtypes.index)
    value, zero = src.index(idx).load(), Node.const(0, dtypes.uint32)
    reg = Node.register(0, 2, dtypes.uint32, "python")
    r = Node.range(3, 1)

    def sink(*effects):
        body = effects[0] if len(effects) == 1 else Node.sink(*effects)
        return _sink("python", body.end(idx))

    yield "mixed_extents", sink(out.index(Node.range(3 * extent, 0, AxisType.WEAK)).store(value)), "one outer work range"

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

    overlap = out.index(idx * 2 + r).store(value).end(r)
    yield "overlapping_rows", sink(overlap), "disjoint in-bounds stores"
    wide_row = Node.range(4, 1)
    past_output = out.index(idx * 4 + wide_row).store(value).end(wide_row)
    yield "rows_past_the_buffer", sink(past_output), "disjoint in-bounds stores"

    length = 16
    j = Node.range(length, 1)
    row = Node.register(0, length, dtypes.uint32, "python")
    middle = row.index(j * (length - 1 - j)).store(value).end(j)
    yield "nonmonotone_index", sink(out.index(idx).store(row.after(middle).index(first).load())), "register index out of range"

    stage = Node.range(4, 1)
    m, t = Node.const(1, dtypes.index) << stage, Node.const(length // 2, dtypes.index) >> stage
    group, lane = Node.range(m, 2), Node.range(t, 3)
    too_far = row.index(2 * t * group + lane + t + 1).store(value).end(lane).end(group).end(stage)
    yield "dependent_bounds", sink(out.index(idx).store(row.after(too_far).index(first).load())), "register index out of range"

    past_end = reg.after(r).index(r).store(value).end(r)
    yield "register_index_out_of_range", sink(out.index(idx).store(reg.after(past_end).index(first).load())), "register index out of range"

    yield "open_loop", sink(out.index(idx + r * extent).store(value)), "no END closes"
    yield "repeated_plane", sink(out.index(idx).store(value + r.cast(dtypes.uint32)).end(r)), "disjoint in-bounds stores"
    yield "plane_past_the_buffer", sink(out.index(idx + (r + 1) * extent).store(value).end(r)), "disjoint in-bounds stores"

    same_id = Node.range(2, 1)
    twice = out.index(idx + r * extent).store(value).end(r), reg.after(same_id).index(same_id).store(value).end(same_id)
    yield "repeated_loop_id", sink(*twice), "one RANGE per loop id"

    per_item = Node.range(value.cast(dtypes.index), 2)
    yield "bound_per_work_item", sink(out.index(idx + per_item * extent).store(value).end(per_item)), "differs between work items"

    negative = Node.range(-1, 1)
    yield "negative_bound", sink(out.index(idx + negative * extent).store(value).end(negative)), "loop bound or index"

    inner = Node.range(1 - r, 2)
    yield "negative_inner_bound", sink(reg.after(inner).index(first).store(value).end(inner).end(r)), "loop bound or index"

    oversized = Node.range(1 << 63, 1)
    yield "oversized_bound", sink(reg.after(oversized).index(first).store(value).end(oversized)), "loop bound or index"

    # At i == 0, unsigned index arithmetic would select the second plane twice.
    i = Node.range(2, 1)
    offset = (i - 1 < 0).where(first, extent)
    yield "negative_intermediate", sink(out.index(idx + offset).store(value).end(i)), "disjoint in-bounds stores"


@pytest.mark.parametrize(("kernel", "message"), [pytest.param(kernel, message, id=name) for name, kernel, message in _invalid_kernels()])
def test_loops_and_registers_are_validated(kernel, message):
    with pytest.raises(ValueError, match=message):
        validate_kernel(tuple(kernel.toposort()))
