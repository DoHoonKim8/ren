from functools import reduce
from operator import add

import pytest

from ren.poly import Poly, realize
from ren.context import Context
from ren.dtype import dtypes
from ren.engine.schedule import export, schedule
from ren.ir import AxisType, Op
from ren.ir.node import KernelInfo, Node, ParamArg
from ren.ir.call import get_output_slots
from ren.ring import Domain
from tests.utils import render_cuda, large_prime_ring, schedule_for


@pytest.mark.parametrize("domain", [Domain.COEFF, Domain.NTT])
def test_fuse_shared_reads(domain):
    ring = large_prime_ring(128)[:3]
    x, a, b = [Node.new_buffer("cuda:0", ring.storage_size, ring.dtype).as_ring(ring, domain) for _ in range(3)]
    outputs = (x * a, x * b) if domain is Domain.NTT else (x + a, x - b)
    (call,) = schedule_for(*outputs).src
    assert len(get_output_slots(call.body)) == 2
    assert render_cuda(call.body).count("__ldg(&buf") == 3


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_pointwise_fusion_accepts_scalar_coefficients(dtype):
    ring = large_prime_ring(128, dtype)[:3]
    x, y = [Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT) for _ in range(2)]
    outputs = x * 3 + y * 5, x * 7 + y * 11

    with Context(POINTWISE_TILE=8):
        linear = schedule_for(*outputs)

    assert len(linear.src) == 1
    sink = linear.src[0].src[0]
    assert len(get_output_slots(sink)) == 2
    render_cuda(sink)

    a, b = list(range(ring.n)), list(reversed(range(ring.n)))
    px, py = [Poly(values, ring).ntt().realize() for values in (a, b)]
    actual = px * 3 + py * 5, px * 7 + py * 11
    with Context(POINTWISE_TILE=8):
        realize(*actual)
    assert [p.tolist() for p in actual] == [[(c * x + d * y) % ring.q for x, y in zip(a, b)] for c, d in ((3, 5), (7, 11))]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_pointwise_fusion_reuses_loads_with_mixed_scalar_outputs(dtype):
    ring = large_prime_ring(128, dtype)[:3]
    x, y, a, b, c, d = [Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT) for _ in range(6)]
    outputs = x * a + y * b, x * c + y * d, x * 3 + y * 5

    with Context(POINTWISE_TILE=8):
        linear = schedule_for(*outputs)

    assert len(linear.src) == 1
    sink = linear.src[0].src[0]
    assert len(get_output_slots(sink)) == 3
    # Each of the six inputs is loaded once, including x and y shared by all outputs.
    kernel = render_cuda(sink)
    assert kernel.count("__ldg(&buf") == 6


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("shape", ["scaled", "one_scaled", "nested", "shared"])
def test_pointwise_fusion_preserves_composite_outputs(dtype, shape):
    ring = large_prime_ring(128, dtype)[:3]

    def outputs(x, y, a, b, c, d):
        left, right = x * a + y * b, x * c + y * d
        return {
            "scaled": (left * 3, right * 5),
            "one_scaled": (left, right * 5),
            "nested": (left + right, left + x * d + y * c),
            "shared": ((left + right) * (left + x * d), (left + right) * 3),
        }[shape]

    inputs = [Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT) for _ in range(6)]
    with Context(POINTWISE_TILE=8):
        linear = schedule_for(*outputs(*inputs))
    assert len(linear.src) == 1
    ast = linear.src[0].body
    assert len(get_output_slots(ast)) == 2
    kernel = render_cuda(ast)
    assert kernel.count("__ldg(&buf") == 6

    inputs = [Poly.uniform(ring).ntt().realize() for _ in range(6)]
    with Context(POINTWISE_TILE=0):
        expected = outputs(*inputs)
        realize(*expected)
    with Context(POINTWISE_TILE=8):
        actual = outputs(*inputs)
        realize(*actual)
    assert [p.tobytes() for p in actual] == [p.tobytes() for p in expected]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize(
    "rows",
    [
        (((0, 1), (4, 5)), ((1, 2), (4, 6)), ((2, 3), (4, 7))),
        (((7, 6), (5, 3), (3, 0)), ((4, 3), (1, 5), (3, 5)), ((1, 5), (5, 7), (5, 2)), ((0, 6), (4, 6), (7, 0))),
    ],
)
def test_pointwise_body_reuses_indirectly_shared_loads(dtype, rows):
    ring = large_prime_ring(128, dtype)[:3]
    idx = Node.range(ring.storage_size, 0, AxisType.WEAK)
    params = [Node(Op.PARAM, dtype, arg=ParamArg(i, ring.storage_size, "cuda:0")) for i in range(len(rows) + 8)]
    loads = [param.index(idx).load() for param in params[len(rows) :]]
    values = []
    for row in rows:
        products = [(loads[a] * loads[b]).mod_reduce(None) for a, b in row]
        values.append(reduce(lambda a, b: (a + b).mod_reduce(None), products))
    stores = Node.sink(*(param.index(idx).store(value) for param, value in zip(params, values)))
    body = Node.sink(stores.end(idx)).replace(arg=KernelInfo("cuda:0", ring))
    kernel = render_cuda(body)
    # Shared inputs are loaded once across rows with different products.
    assert kernel.count("__ldg(&buf") == 8


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_pointwise_fusion_accepts_long_single_output(dtype):
    ring = large_prime_ring(128, dtype)[:3]

    def fresh():
        return Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT)

    x = fresh()
    output = reduce(add, [x * fresh() for _ in range(600)])
    with Context(POINTWISE_TILE=0):
        plain = schedule_for(output)
    with Context(POINTWISE_TILE=8):
        tiled = schedule_for(output)
    plain_kernels = [n for n in plain.toposort() if n.op is Op.CALL]
    tiled_kernels = [n for n in tiled.toposort() if n.op is Op.CALL]
    assert len(plain_kernels) == len(tiled_kernels) == 1
    assert tiled_kernels[0].src[0] is plain_kernels[0].src[0]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("nested", [False, True])
def test_pointwise_fusion_projects_all_digit_segments(dtype, nested):
    ring = large_prime_ring(128, dtype)[:6]

    def fresh():
        return Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT)

    x = fresh()
    terms = [(x * fresh(), fresh() * fresh()) for _ in range(2)]
    outputs = []
    for start in (0, 2, 4):
        inner = ring[max(0, start - 1) :] if nested else ring
        outputs.extend((a.to_ring(inner) + b.to_ring(inner)).to_ring(ring[start : start + 2]) for a, b in terms)
    with Context(POINTWISE_TILE=8):
        linear = schedule_for(*outputs)
    kernels = linear.src
    assert len(kernels) == 3
    assert {k.src[0].arg.ring for k in kernels} == {ring[start : start + 2] for start in (0, 2, 4)}
    for kernel in kernels:
        sink = kernel.src[0]
        assert len(get_output_slots(sink)) == 2
        render_cuda(sink)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("views", [False, True])
@pytest.mark.parametrize("boundary", [None, "bufferize", "contiguous"])
def test_pointwise_fusion_keeps_outputs_and_dependencies(dtype, views, boundary, scheduled_roots):
    ring = large_prime_ring(128, dtype)[:3]

    def fresh():
        return Node.new_buffer("cuda:0", ring.storage_size, dtype).as_ring(ring, Domain.NTT)

    source_ring = large_prime_ring(128, dtype)[:4]
    xs = [
        Node.new_buffer("cuda:0", source_ring.storage_size, dtype).as_ring(source_ring, Domain.NTT).to_ring(ring) if views else fresh()
        for _ in range(4)
    ]
    outputs = [reduce(add, [x * fresh() for x in xs[:terms]]) for terms in (4, 3, 2, 4)]
    # A later dot depends on the first output, and must never join its tile.
    left, right = (getattr(n, boundary)() if boundary else n for n in (outputs[0], outputs[-1]))
    downstream = left * fresh() + right * fresh()
    root = Node.sink(*outputs, downstream)
    with Context(POINTWISE_TILE=4):
        body, _ = export(root)
        tiled = schedule(body)
    fused_root = scheduled_roots[-1]
    # Fusion operates on abstract storage; concrete buffers are bound afterward.
    assert all(n.op is not Op.BUFFER for n in fused_root.toposort(enter_calls=True))
    with Context(POINTWISE_TILE=0):
        plain = schedule(body)
    multi = [call for call in tiled.src if len(get_output_slots(call.src[0])) > 1]
    assert len(multi) == 1 and len(get_output_slots(multi[0].src[0])) == 4
    assert len(tiled.src) == len(plain.src) - 3
    assert {multi[0].src[i + 1].base for i in get_output_slots(multi[0].src[0])} == {n.base for n in body.src[:-1]}
    assert tiled.src.index(multi[0]) < len(tiled.src) - 1
    assert all(n.ring is None for n in multi[0].src[0].toposort())


def test_pointwise_fusion_keeps_all_dependencies_of_shared_input():
    ring = large_prime_ring(128)[:3]

    def fresh():
        return Node.new_buffer("cuda:0", ring.storage_size, ring.dtype).as_ring(ring, Domain.NTT)

    x, y, a, b = [fresh() for _ in range(4)]
    # The same input is read after two different writes. Both must precede the fused kernel.
    left = x.after(a.store(y + x)) * y
    right = x.after(b.store(y - x)) + y
    body, bindings = export(Node.sink(left, right))
    for tile_size in (0, 1):
        with Context(POINTWISE_TILE=tile_size):
            assert len(schedule(body).src) == 4
    producer, consumer = schedule(body).src
    assert {producer.inputs[i] for i in get_output_slots(producer.body)} == {p.base.as_extern(bindings.index(p.base)) for p in (a, b)}
    assert len(get_output_slots(consumer.body)) == 2
