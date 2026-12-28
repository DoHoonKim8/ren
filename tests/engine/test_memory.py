import pytest

import ren

from ren.dtype import dtypes
from ren.device import Device
from ren.engine.deps import add_dependencies
from ren.engine.memory import plan_memory
from ren.engine.pattern import pat, rules
from ren.ir.node import KernelInfo, Node, ParamArg
from ren.ring import Domain
from ren.engine.schedule import schedule
from ren.engine.realize import call_buffers, link_linear, run_linear
from ren.ir import AxisType, Op
from ren.poly import Poly, realize
from tests.utils import large_prime_ring


def plan(linear: Node) -> Node:
    """Substitute the planned buffers for their ALLOCs."""
    return link_linear(plan_memory(linear))


def plan_allocs(calls):
    """Build a schedule from per-call allocations and return each call's buffers after planning."""
    body = Node(Op.SINK)
    planned = plan(Node(Op.LINEAR, src=tuple(Node(Op.CALL, src=(body, *allocs)) for allocs in calls)))
    return [call_buffers(call) for call in planned.src]


def test_memory_planner_reuses_ranges_and_sizes_arena_at_peak():
    a, b, c, d = (Node.alloc("python", 16, dtypes.uint8) for _ in range(4))
    (first, live), (live_again, reused), (last,) = plan_allocs([(a, b), (b, c), (d,)])

    assert live is live_again
    assert first.base is live.base is reused.base is last.base
    assert first.nbytes == live.nbytes == reused.nbytes == last.nbytes == 16
    assert first.base.nbytes == 2 * first.nbytes
    assert first.offset == reused.offset
    assert first.offset + first.nbytes <= live.offset or live.offset + live.nbytes <= first.offset


def test_memory_planning_preserves_after_ast():
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    idx = Node.range(ring.storage_size, 0, AxisType.WEAK)
    slots = [Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "python")) for i in range(2)]
    value = slots[1].index(idx).load()
    ast = Node(Op.SINK, src=(slots[0].index(idx).store(value.after(value)).end(idx),), arg=KernelInfo("python", ring, Domain.NTT))
    allocs = [Node.alloc("python", ring.storage_size, ring.dtype) for _ in slots]
    linear = Node(Op.LINEAR, src=(Node(Op.CALL, src=(ast, *allocs)),))
    (planned,) = plan(linear).src

    assert planned.src[0] is ast
    assert all(buf.base is not buf for buf in call_buffers(planned))


def test_memory_planner_optimizes_scheduled_intermediates():
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python")
    output = (x + x) * (x + 1)
    body, bindings = output.export()
    linear = schedule(body)
    assert output.node.base.op is Op.BUFFER
    output_buffer = output.node.base.buffer
    assert any(source.storage_base.op is Op.ALLOC for call in linear.src for source in call.inputs)

    buffers = [buf for call in link_linear(plan_memory(linear), bindings).src for buf in call_buffers(call)]

    assert any(buf is output_buffer for buf in buffers)
    assert output_buffer.base is output_buffer
    assert any(buf.base is not buf for buf in buffers)


def test_jit_plans_scratch_introduced_by_call_lowering(monkeypatch):
    ring = large_prime_ring(4)
    renderer = Device.renderer_for("python")

    def expand(kernel, out, src):
        scratch = Node.alloc(out.device, out.size, out.dtype)
        transform = kernel.call(scratch, src)
        return Node(Op.LINEAR, src=(transform, src.copy_to_device(out.device).call(out, scratch)))

    pattern = pat.kernel.sink(pat.out(Op.PARAM).store(pat(Op.NTT, (pat.src(Op.PARAM),))))
    monkeypatch.setattr(renderer, "call_lowering", rules([(pattern, expand)]))
    step = ren.jit(lambda x: x.ntt(), prune=True)
    for values in ([1, 2, 3, 4], [4, 3, 2, 1]):
        result = step(Poly(values, ring, device="python"))
        assert result.tolist() == values
    transform, copy = next(iter(step._plans.values())).linear.src
    assert copy.body.op is Op.COPY and transform.inputs[0] is copy.inputs[1]
    assert copy.inputs[1].storage_base.op is Op.BUFFER


def test_memory_planner_optimizes_buffer_view_storage():
    ring = large_prime_ring(64)
    small_ring = ring[1:3]
    x = Poly([1] * ring.n, ring, device="python")
    viewed = (x + x).contiguous().to_quotient_ring(small_ring)
    result = viewed + viewed
    body, bindings = result.export()
    linear = link_linear(Poly.compile(body), bindings)

    scratch = [buf for call in linear.src for buf in call_buffers(call) if buf.base is not buf]
    view = next(buf for buf in scratch if buf.nbytes == small_ring.nbytes)
    parents = [buf for buf in scratch if buf.base is view.base and buf.nbytes == ring.nbytes]
    assert any(view.offset == parent.offset + ring.n * ring.dtype.itemsize for parent in parents)

    run_linear(linear)
    assert result.tolist() == [4] * ring.n


def test_memory_planner_does_not_capture_live_lazy_intermediates():
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python")
    shared = x + x
    left, right = shared * 2, shared * 3

    realize(left, right)

    assert list(left) == [4, 8, 12, 16]
    assert list(right) == [6, 12, 18, 24]
    assert list(shared) == [2, 4, 6, 8]
    assert list(shared + shared) == [4, 8, 12, 16]


@pytest.mark.parametrize("kind", ["direct", "view"])
def test_memory_planner_excludes_unbound_parameters(kind):
    output = Node.alloc("python", 16, dtypes.uint8)
    parameter = Node(Op.PARAM, output.dtype, arg=ParamArg(0, 16 if kind == "direct" else 32, "python"))
    source = parameter
    if kind == "view":
        source = parameter.view(16, 8)
    call = Node(Op.CALL, src=(Node(Op.SINK), output, source))

    (planned,) = plan(Node(Op.LINEAR, src=(call,))).src

    assert planned.inputs[1] is source
    assert planned.inputs[0].storage_base.op is Op.BUFFER and planned.inputs[0].buffer.base is not planned.inputs[0].buffer


def test_memory_planner_leaves_bound_storage():
    """A bound buffer keeps its identity even when a temporary in the same call uses an arena."""
    held = Node.new_buffer("python", 16, dtypes.uint8)
    temporary = Node.alloc("python", 16, dtypes.uint8)
    bound_only = Node(Op.LINEAR, src=(Node(Op.CALL, src=(Node(Op.SINK), held)),))
    assert plan_memory(bound_only) is bound_only

    (planned,) = plan(Node(Op.LINEAR, src=(Node(Op.CALL, src=(Node(Op.SINK), held, temporary)),))).src
    assert planned.inputs[0] is held
    assert planned.inputs[1].buffer.base is not planned.inputs[1].buffer


def test_memory_planner_reuses_storage_after_host_readback():
    host = Node.new_buffer("python", 4096, dtypes.uint8)
    first, second = (Node.alloc("cuda:0", 4096, dtypes.uint8) for _ in range(2))
    copy = first.copy_to_device("python").call(host, first)
    linear = Node.linear(Node.sink().call(first), copy, Node.sink().call(second))

    write, readback, reuse = plan_memory(linear).src
    assert write.inputs[0].buffer_view == readback.inputs[1].buffer_view == reuse.inputs[0].buffer_view


def test_upload_waits_for_reader_only_when_reusing_storage():
    """The second upload can overlap the first kernel. The third reuses its input and must wait."""
    source = Node.new_buffer("python", 1024, dtypes.uint32)
    first, second, third, output = (Node.alloc("cuda:0", source.size, source.dtype) for _ in range(4))
    upload = Node.param(1, source).copy_to_device("cuda:0")
    idx = Node.range(first.size, 0, AxisType.WEAK)
    store = Node.param(0, output).index(idx).store(Node.param(1, first).index(idx).load())
    kernel = Node.sink(store.end(idx)).replace(arg=KernelInfo("cuda:0"))
    calls = (
        upload.call(first, source),
        kernel.call(output, first),
        upload.call(second, source),
        kernel.call(output, second),
        upload.call(third, source),
        kernel.call(output, third),
    )
    linear = Node.linear(*calls)
    planned = plan_memory(linear, calls[::2])
    first_copy, use, second_copy, _, third_copy, _ = planned.src
    a, b, c = (call.inputs[0] for call in (first_copy, second_copy, third_copy))
    assert use.inputs[1] is a
    assert a.storage_base is b.storage_base is c.storage_base
    assert a.storage_base is not use.inputs[0].storage_base
    assert abs(a.buffer_view[1] - b.buffer_view[1]) >= source.buffer.nbytes
    assert c.buffer_view == a.buffer_view

    unplanned = add_dependencies(linear)
    linked = link_linear(add_dependencies(planned))
    for ordered in (unplanned, linked):
        copy1, read1, copy2, read2, copy3, read3 = ordered.src
        assert copy1 is copy1.base and copy2 is copy2.base
        assert read1 is read1.base.after(copy1)
        assert read2 is read2.base.after(read1, copy2)
        assert copy3 is (calls[4] if ordered is unplanned else copy1.after(copy1, read1))
        assert read3 is read3.base.after(read2, copy3)


def test_mixed_dtype_temporaries_share_symbolic_bytes_across_links():
    small = Node.alloc("python", 1, dtypes.uint8)
    wide = Node.alloc("python", 2, dtypes.uint32)
    other = Node.alloc("python", 8, dtypes.uint8)
    body = Node.sink()
    layout = plan_memory(Node(Op.LINEAR, src=(body.call(small, wide), body.call(small, other))))
    first, second = layout.src
    a, b = first.inputs
    c = second.inputs[1]
    assert a.storage_base is b.storage_base is c.storage_base
    assert b.storage_base.op is Op.ALLOC

    linked = [link_linear(layout).src for _ in range(2)]
    for first, second in linked:
        assert first.inputs[1].size == 2 and second.inputs[1].size == 8
        assert first.inputs[1].buffer.offset == second.inputs[1].buffer.offset == 1
        first.inputs[1].buffer.copyin(memoryview(bytes(range(8))))
        assert bytes(second.inputs[1].buffer.as_buffer()) == bytes(range(8))
    assert linked[0][0].inputs[1].buffer.base is not linked[1][0].inputs[1].buffer.base
