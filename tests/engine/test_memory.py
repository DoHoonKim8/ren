import pytest

import ren

from ren.dtype import dtypes
from ren.device import Device
from ren.engine.memory import plan_memory
from ren.engine.pattern import pat, rules
from ren.ir.node import KernelInfo, Node, ParamArg
from ren.ring import Domain
from ren.engine.schedule import schedule
from ren.engine.realize import call_buffers, compile_linear, link_linear
from ren.ir import Op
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
    idx = Node(Op.GIDX, dtypes.index)
    slots = [Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "python")) for i in range(2)]
    value = slots[1].index(idx).load()
    ast = Node(Op.SINK, src=(slots[0].index(idx).store(value.after(value)),), arg=KernelInfo("python", ring, Domain.NTT))
    allocs = [Node.alloc("python", ring.storage_size, ring.dtype) for _ in slots]
    linear = Node(Op.LINEAR, src=(Node(Op.CALL, src=(ast, *allocs)),))
    (planned,) = plan(linear).src

    assert planned.src[0] is ast
    assert all(buf.base is not buf for buf in call_buffers(planned))


def test_memory_planner_optimizes_scheduled_intermediates():
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python")
    output = (x + x) * (x + 1)
    linear, becomes = schedule(Node.sink(output.node))
    assert becomes[output.node].base.op is Op.BUFFER
    output_buffer = becomes[output.node].base.buffer
    assert any(source.storage_base.op is Op.ALLOC for call in linear.src for source in call.inputs)

    buffers = [buf for call in plan(linear).src for buf in call_buffers(call)]

    assert any(buf is output_buffer for buf in buffers)
    assert output_buffer.base is output_buffer
    assert any(buf.base is not buf for buf in buffers)


def test_jit_plans_scratch_introduced_by_backend_calls(monkeypatch):
    ring = large_prime_ring(4)
    backend = Device["python"]

    def expand(kernel, out, src):
        scratch = Node.alloc(out.device, out.size, out.dtype)
        transform = kernel.call(scratch, src)
        return Node(Op.LINEAR, src=(transform, src.copy_to_device(out.device).call(out, scratch)))

    pattern = pat.kernel.sink(pat.out(Op.PARAM).store(pat(Op.NTT, (pat.src(Op.PARAM),))))
    monkeypatch.setattr(backend, "call_lowering", rules([(pattern, expand)]))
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
    linear, _ = schedule(Node.sink((viewed + viewed).node))
    binding = next(source for call in linear.src for source in call.inputs if source.op is Op.BUFFER_VIEW)
    assert binding.storage_base.op is Op.ALLOC

    calls = link_linear(compile_linear(linear)).src

    nested = next(source for call in calls for source in call.inputs if source.op is Op.BUFFER_VIEW and source.src[0].op is Op.BUFFER_VIEW)
    parent, view = nested.src[0].buffer, nested.buffer
    assert view.base is parent.base
    assert view.nbytes == small_ring.nbytes
    assert view.offset == parent.offset + ring.n * ring.dtype.itemsize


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


def test_memory_planner_gives_copy_storage_its_own_arena():
    source = Node.new_buffer("python", 16, dtypes.uint8)
    copied, temporary = (Node.alloc("python", 16, dtypes.uint8) for _ in range(2))
    copy = Node(Op.CALL, src=(source.copy_to_device("python"), copied, source))
    use = Node(Op.CALL, src=(Node(Op.SINK), temporary, copied))

    (planned_use, planned_copy) = plan(Node(Op.LINEAR, src=(use, copy))).src

    target = planned_copy.inputs[0]
    assert target is planned_use.inputs[1]
    copy_arena, compute_arena = target.buffer.base, planned_use.inputs[0].buffer.base
    assert copy_arena is not target.buffer and compute_arena is not planned_use.inputs[0].buffer
    assert copy_arena is not compute_arena


def test_memory_planner_delays_reuse_of_copy_storage():
    """Calls 0 and 1 use the first range, so it stays reserved through call 3."""
    source = Node.new_buffer("python", 16, dtypes.uint8)
    first, second, third = (Node.alloc("python", 16, dtypes.uint8) for _ in range(3))
    output = Node.alloc("python", 16, dtypes.uint8)
    copy = source.copy_to_device("python")
    calls = (
        copy.call(first, source),
        Node(Op.SINK).call(output, first),
        copy.call(second, source),
        Node(Op.SINK).call(output, second),
        copy.call(third, source),
    )
    first_copy, _, second_copy, _, third_copy = plan(Node(Op.LINEAR, src=calls)).src
    a, b, c = (call.inputs[0].buffer for call in (first_copy, second_copy, third_copy))
    assert a.base is b.base is c.base
    assert a.offset + a.nbytes <= b.offset or b.offset + b.nbytes <= a.offset
    assert c.offset == a.offset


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
