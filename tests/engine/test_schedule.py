import operator

import pytest

from ren import function, jit, realize
from ren.backends.python import PythonRenderer
from ren.buffer import Buffer
from ren.dtype import dtypes
from ren.engine.codegen import lower_kernel
from ren.engine.realize import call_buffers, compile_linear, link_linear, run_call, run_linear
from ren.poly import Poly
from ren.ir import Op, spec
from ren.ir.node import KernelInfo, Node, ParamArg, RandomArg, ToRingArg, ToRnsArg
from ren.polydist import Ternary
from ren.ring import Domain, RingSpec
from ren.ir.call import get_output_slots
from ren.engine.schedule import export, schedule
from ren.engine.pattern import rewrite
from ren.engine.rules import analyze_ring_lowering, indexify, lower_ring
from tests.utils import call_op, large_prime_ring, schedule_for


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda a: a % a, "uint128"),
        (lambda a: a >> a, "constant shift"),
        (lambda a: a.after(a), "uint128"),
    ],
)
def test_lower_wide_rejects_unsupported_ops(build, message):
    a = Node(Op.PARAM, dtypes.uint64, arg=ParamArg(1, 4, "python")).index(Node(Op.GIDX, dtypes.index)).load().cast(dtypes.uint128)
    out = Node(Op.PARAM, dtypes.uint64, arg=ParamArg(0, 4, "python")).index(Node(Op.GIDX, dtypes.index))
    info = KernelInfo("python", large_prime_ring(4)[:1], Domain.NTT)
    with pytest.raises(NotImplementedError, match=message):
        lower_kernel(Node.sink(out.store(build(a).cast(dtypes.uint64))).replace(arg=info), PythonRenderer.supported_dtypes)


def test_mul_inserts_rns_ntt_pipeline_python():
    ring = large_prime_ring(4)
    p1 = Poly([1, 2, 3, 4], ring, device="python")
    p2 = Poly([4, 3, 2, 1], ring, device="python")

    r = p1 * p2
    linear = schedule_for(r.intt().node)

    ops: set[Op] = set()
    for call in linear.src:
        for n in call.src[0].toposort():
            ops.add(n.op)

    # Poly creation ensures coefficients are in canonical RNS already; planner
    # should insert NTT/INTT around ring elementwise chains, but should not
    # introduce FROM_RNS in this coeff-only view.
    assert Op.NTT in ops
    assert Op.INTT in ops
    assert Op.FROM_RNS not in ops


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("domain", [Domain.COEFF, Domain.NTT])
@pytest.mark.parametrize("factor", [2, -3])
def test_scalar_mul_preserves_domain(dtype, domain, factor):
    ring = RingSpec(n=4, moduli=(17, 41, 73), dtype=dtype)
    x = Poly([1, 2, 3, 4], ring)
    x = (x.ntt() if domain is Domain.NTT else x).realize()
    result = x * factor

    linear = schedule_for(result.node)

    assert all(call_op(call) not in {Op.NTT, Op.INTT} for call in linear.src)
    assert result.realize().domain is domain
    assert result.tolist() == [v * factor % ring.q for v in (1, 2, 3, 4)]


@pytest.mark.parametrize("conversion", [Poly.intt, Poly.ntt], ids=["intt", "ntt"])
@pytest.mark.parametrize("op", [operator.add, operator.sub], ids=["add", "sub"])
def test_scalar_arithmetic_cancels_transform_roundtrip(conversion, op):
    ring = RingSpec(n=4, moduli=(97,), dtype=dtypes.uint64)
    x = Poly([1, 2, 3, 4], ring).realize()
    y = Poly([4, 3, 2, 1], ring).realize()
    if conversion is Poly.ntt:
        x, y = x.ntt().realize(), y.ntt().realize()
    inverse = Poly.ntt if conversion is Poly.intt else Poly.intt
    result = conversion(op(inverse(x), inverse(y) * 3) * 7)

    linear = schedule_for(result.node)

    assert result.tolist() == [op(a, b * 3) * 7 % ring.q for a, b in zip([1, 2, 3, 4], [4, 3, 2, 1])]
    assert all(call_op(call) not in {Op.NTT, Op.INTT} for call in linear.src)


@pytest.mark.parametrize("conversion", [Poly.intt, Poly.ntt], ids=["intt", "ntt"])
@pytest.mark.parametrize("op", [operator.add, operator.sub], ids=["add", "sub"])
def test_transform_of_sum_without_cancellation_converts_once(conversion, op):
    ring = RingSpec(n=4, moduli=(97,), dtype=dtypes.uint64)
    x, y = [Poly(values, ring).realize() for values in ([1, 2, 3, 4], [4, 3, 2, 1])]
    if conversion is Poly.intt:
        x, y = x.ntt().realize(), y.ntt().realize()
    result = conversion(op(x, y))

    linear = schedule_for(result.node)

    assert sum(call_op(call) in {Op.NTT, Op.INTT} for call in linear.src) == 1
    assert result.tolist() == [op(a, b) % ring.q for a, b in zip([1, 2, 3, 4], [4, 3, 2, 1])]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("decorate", [lambda fn: fn, function], ids=["eager", "function"])
@pytest.mark.parametrize("conversion", [Poly.intt, Poly.ntt], ids=["intt", "ntt"])
def test_sum_after_domain_simplification(dtype, decorate, conversion):
    ring = RingSpec(n=4, moduli=(17, 41, 73), dtype=dtype)
    x = Poly([1, 2, 3, 4], ring)

    @decorate
    def double(x):
        return x + conversion(x)

    assert double(x).tolist() == [2, 4, 6, 8]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("product_first", [False, True], ids=["add-first", "mul-first"])
def test_scalar_mul_keeps_shared_constant_polynomial(dtype, product_first):
    ring = RingSpec(n=4, moduli=(17, 41, 73), dtype=dtype)
    x = Poly([1, 2, 3, 4], ring)
    constant = Poly.const(2, ring)
    product, summed = x * constant, x + constant

    outputs = (product, summed) if product_first else (summed, product)
    realize(*outputs, constant)

    assert product.tolist() == [2, 4, 6, 8]
    assert summed.tolist() == [3, 2, 3, 4]
    assert constant.tolist() == [2, 0, 0, 0]


@pytest.mark.parametrize("decorate", [lambda fn: fn, function], ids=["eager", "function"])
def test_contiguous_output_does_not_add_kernels(decorate):
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python").realize()
    y = Poly([4, 3, 2, 1], ring, device="python").realize()

    @decorate
    def add(x, y):
        return (x + y).contiguous()

    value = x + y
    plain = schedule_for(value.node)
    result = add(x, y)
    contiguous = schedule_for(result.node)

    assert [call_op(call) for call in contiguous.src] == [call_op(call) for call in plain.src]
    assert result.tolist() == [5, 5, 5, 5]


@pytest.mark.parametrize("decorate", [lambda fn: fn, function], ids=["eager", "function"])
def test_contiguous_store_after_redundant_ntt(decorate):
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 1, 0, 0], ring).ntt().realize()

    @decorate
    def square(y):
        return (y * y).contiguous().ntt()

    assert square(x).clone().realize().tolist() == [1, 2, 1, 0]


def test_domain_injection_converts_fan_in_output():
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python")
    y = Poly([4, 3, 2, 1], ring, device="python")
    z = Poly([1, 1, 1, 1], ring, device="python")

    linear = schedule_for(((x + y) * z).node)

    assert sum(call_op(call) is Op.NTT for call in linear.src) == 2


@pytest.mark.parametrize("op", [operator.add, operator.sub], ids=["add", "sub"])
def test_intt_of_mixed_domain_sum_converts_once(op):
    ring = large_prime_ring(4)
    x = Poly([1, 2, 3, 4], ring, device="python")
    y = Poly([4, 3, 2, 1], ring, device="python").ntt().realize()
    out = op(x, y).intt()

    linear = schedule_for(out.node)

    assert sum(call_op(call) is Op.NTT for call in linear.src) == 0
    assert out.tolist() == [op(a, b) % ring.q for a, b in zip([1, 2, 3, 4], [4, 3, 2, 1])]


def test_schedule_writes_conversion_output_directly():
    ring = large_prime_ring(4)
    source = Node.new_buffer("python", ring.storage_size, ring.dtype).as_ring(ring, Domain.COEFF)

    linear = schedule_for(Poly(source).ntt().node)

    assert [call_op(call) for call in linear.src] == [Op.NTT]


def test_schedule_accepts_large_integer_constants():
    ring = large_prime_ring(4)
    big = 1 << 15839  # Exceeds Python's default integer-to-string digit limit.
    x = Poly([1, 2, 3, 4], ring)
    assert (x * big).tolist() == [v * big % ring.q for v in (1, 2, 3, 4)]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("source", ["constant", "dependency", "annotated_dependency"])
def test_constant_output_preserves_materialized_consumer(dtype, source):
    ring = RingSpec(n=4, moduli=(17, 41), dtype=dtype)
    target = Poly([1, 2, 3, 4], ring).realize()
    constant = Poly.const(7, ring)
    write = target.node.store(Poly.const(9, ring).node)
    output = Poly(constant.node.after(write))
    value = constant.node if source == "constant" else constant.clone(target.device).realize().node.after(write)
    if source == "annotated_dependency":
        value = value.as_ring(ring, Domain.COEFF)
    coefficients = Poly(value.from_rns()).clone(device="python")

    realize(output, coefficients)

    assert target.tolist() == ([1, 2, 3, 4] if source == "constant" else [9, 0, 0, 0])
    assert output.tolist() == [7, 0, 0, 0]
    assert list(coefficients.node.base.as_typed_buffer()) == [7, 0, 0, 0]


def test_cancelled_roundtrip_reuses_input_but_clone_keeps_its_own_storage():
    x = Poly([1, 2, 3, 4], large_prime_ring(4)).realize()
    result = x.ntt().intt()
    clone = result.clone()
    realize(result, clone)

    assert result.node.buffer is x.node.buffer
    assert clone.node.buffer is not x.node.buffer
    assert clone.tolist() == x.tolist()


def test_folded_output_keeps_its_device_and_stays_constant_for_consumers():
    x = Poly([1, 2, 3, 4], large_prime_ring(4)).realize()
    scalar, other = x - x + 2, x * 0 + 2
    scaled = x * scalar
    realize(scalar, other, scaled)

    assert scalar.device == x.device and scalar.tolist() == [2, 0, 0, 0]
    assert scalar.node.buffer is other.node.buffer
    assert scaled.domain is Domain.COEFF
    assert scaled.tolist() == [2, 4, 6, 8]


def test_deferred_materialization_reuses_requested_output():
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 2, 3, 4], ring).realize()
    rotated = Poly.const(7, ring).ntt().rotate(1)
    output = rotated.clone(x.device)
    consumer = rotated.intt() + x

    body, _ = export(Node.sink(output.node, consumer.node))
    linear = schedule(body)
    (intt,) = (call for call in linear.src if call_op(call) is Op.INTT)
    assert intt.inputs[1] is body.src[0].base
    realize(output, consumer)
    assert output.tolist() == [0, 7, 0, 0]
    assert consumer.tolist() == [1, 9, 3, 4]


def test_nested_clone_does_not_copy_a_shared_expression():
    x = Poly([1, 2, 3, 4], large_prime_ring(4)).realize()
    y = x + 1
    result = y.clone() + y * 2
    linear = schedule_for(result.node)
    assert all(call.body.op is not Op.COPY for call in linear.src)
    assert result.tolist() == [6, 6, 9, 12]


@pytest.mark.parametrize("increment", [0, 1], ids=["copy", "compute"])
def test_write_through_realized_quotient_view(increment):
    ring = RingSpec(n=4, moduli=(17, 97, 113))
    dst = Poly([5, 6, 7, 8], ring).realize()
    first_limb = dst.tobytes()[: ring.n * ring.dtype.itemsize]
    view = dst.to_quotient_ring(ring[1:]).realize()
    src = Poly([4, 3, 2, 1], ring[1:]).realize()
    value = src + increment if increment else src

    result = Poly(view.node.after(view.node.store(value.node))).realize()
    assert result.tolist() == [4 + increment, 3, 2, 1]
    assert dst.tobytes() == first_limb + result.tobytes()


@pytest.mark.parametrize("quotient", [False, True], ids=["full", "quotient"])
def test_forwarding_preserves_reads_from_a_destination_view(quotient: bool):
    ring = RingSpec(n=4, moduli=(17, 97, 113))
    x = Poly([1, 2, 3, 4], ring).realize()
    dst = Poly([5, 6, 7, 8], ring).ntt().realize()
    old = dst.to_quotient_ring(ring[1:]).realize()
    value = x.ntt()
    summed = value.to_quotient_ring(ring[1:]) + old
    changed = Poly(dst.node.after(dst.node.store(value.node)))
    if quotient:
        changed = changed.to_quotient_ring(ring[1:])
    realize(summed, changed)
    assert summed.tolist() == [6, 8, 10, 12]
    assert changed.tolist() == [1, 2, 3, 4]


def test_overwriting_a_clone_preserves_the_shared_value():
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 2, 3, 4], ring).realize()
    rotated = Poly.const(7, ring).ntt().rotate(1)
    clone = rotated.clone(x.device)
    write = clone.node.store(x.ntt().realize().node)
    changed = Poly(clone.node.after(write))
    consumer = rotated.intt() + Poly(x.node.after(write))

    realize(clone, changed, consumer)
    assert changed.tolist() == [1, 2, 3, 4]
    assert consumer.tolist() == [1, 9, 3, 4]


@pytest.mark.parametrize("quotient", [False, True], ids=["source", "source-view"])
def test_jointly_realized_clone_has_independent_storage(quotient):
    ring = RingSpec(n=4, moduli=(17, 97))
    value = Poly([1, 2, 3, 4], ring).realize().ntt()
    source = value.to_quotient_ring(ring[1:]) if quotient else value
    clone = value.clone()
    realize(source, clone)

    replacement = Poly([4, 3, 2, 1], ring).ntt().realize()
    Poly(clone.node.after(clone.node.store(replacement.node))).realize()
    assert clone.tolist() == [4, 3, 2, 1]
    assert source.tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("decorate", [lambda fn: fn, function], ids=["eager", "function"])
def test_shared_ntt_with_rotated_output(decorate):
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 2, 3, 4], ring).realize()

    @decorate
    def transform(x):
        y = x.ntt()
        return y, y.rotate(1)

    y, rotated = transform(x)
    body, _ = export(Node.sink(y.node, rotated.node))
    linear = schedule(body)
    (ntt,) = (call for call in linear.src if call_op(call) is Op.NTT)
    assert ntt.inputs[0] is body.src[0].base
    realize(y, rotated)
    assert y.tolist() == [1, 2, 3, 4]
    assert rotated.tolist() == [ring.q - 4, 1, 2, 3]


def test_two_stores_share_a_contiguous_transform():
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 2, 3, 4], ring).realize()
    value = x.ntt().contiguous().node
    a, b = value.empty_like(), value.empty_like()
    linear = schedule_for(a.after(a.store(value)), b.after(b.store(value)))
    assert sum(call_op(call) is Op.NTT for call in linear.src) == 1


@pytest.mark.requires_cuda
@pytest.mark.parametrize("cuda_first", [False, True])
def test_shared_deviceless_value_is_materialized_on_each_device(cuda_device, cuda_first):
    ring = RingSpec(n=4, moduli=(17, 97))
    rotated = Poly.const(7, ring).ntt().rotate(1)
    cpu = Poly([1, 2, 3, 4], ring, device="python").realize()
    gpu = Poly([4, 3, 2, 1], ring, device=cuda_device.device).realize()
    cpu_sum, gpu_sum = rotated.intt() + cpu, rotated.intt() + gpu
    cpu_output, gpu_output = rotated.clone(cpu.device), rotated.clone(gpu.device)
    outputs = [cpu_output, cpu_sum, gpu_output, gpu_sum]
    if cuda_first:
        outputs.reverse()

    realize(*outputs)
    assert (cpu_output.device, gpu_output.device) == (cpu.device, gpu.device)
    assert cpu_output.tolist() == gpu_output.tolist() == [0, 7, 0, 0]
    assert cpu_sum.tolist() == [1, 9, 3, 4]
    assert gpu_sum.tolist() == [4, 10, 2, 1]


@pytest.mark.parametrize("kind", ["computed", "constant", "view"])
def test_after_value_and_effect_are_preserved_across_outputs(kind):
    ring = RingSpec(n=4, moduli=(17, 41, 97))
    x = Poly([1, 2, 3, 4], ring).realize()
    side = Poly([8, 7, 6, 5], ring).realize()
    if kind == "computed":
        source, expected = x + 2, [3, 2, 3, 4]
    elif kind == "constant":
        source, expected = Poly.const(7, ring).clone(side.device), [7, 0, 0, 0]
    else:
        source, expected = x.to_quotient_ring(ring[1:]), [1, 2, 3, 4]
    effect = side.node.store((x + 8).node)
    value = Poly(source.node.after(effect))
    outputs = [value + offset for offset in (3, 4)]

    realize(*outputs)

    for output, offset in zip(outputs, (3, 4), strict=True):
        assert output.tolist() == [expected[0] + offset, *expected[1:]]
    assert side.tolist() == [9, 2, 3, 4]


def test_two_reads_of_one_buffer_keep_both_writes():
    ring = large_prime_ring(4)
    x, a, b = [Poly([i, 0, 0, 0], ring).realize() for i in (1, 2, 3)]
    lhs = Poly(x.node.after(a.node.store(Poly.const(5, ring).node)))
    rhs = Poly(x.node.after(b.node.store(Poly.const(6, ring).node)))
    assert (lhs + rhs + a + b).realize().tolist() == [13, 0, 0, 0]


def test_function_constant_argument_keeps_other_domain_inline():
    ring = RingSpec(n=4, moduli=(17, 97))
    x = Poly([1, 2, 3, 4], ring, device="python").realize()
    ntt = x.ntt().realize()
    output = function(lambda value: value)(ntt * 0 + 7)
    other = x + 7

    separate = [schedule_for(value.node) for value in (output, other)]
    joint = schedule_for(output.node, other.node)
    assert len(joint.src) <= sum(len(linear.src) for linear in separate)
    realize(output, other)
    assert output.tolist() == [7, 0, 0, 0]
    assert other.tolist() == [8, 2, 3, 4]


@pytest.mark.parametrize("decorate", [lambda fn: fn, function], ids=["eager", "function"])
def test_schedule_reuses_body_with_new_bindings(scheduled_roots, decorate):
    ring = large_prime_ring(4)
    x, y, z = (Poly([v, 0, 0, 0], ring, device="python").realize() for v in (2, 3, 5))

    @decorate
    def multiply(x, y):
        return x * y * 2

    scheduled_roots.clear()
    first = multiply(x, y).realize()
    assert scheduled_roots
    scheduled_roots.clear()
    second = multiply(x, z).realize()
    assert not scheduled_roots
    assert first.tolist() == [12, 0, 0, 0]
    assert second.tolist() == [20, 0, 0, 0]


def test_canonicalize_neg_plus_to_sub():
    """Test that NEG(a) + b gets canonicalized to b - a."""
    ring = large_prime_ring(4)
    a = Poly([1, 0, 0, 0], ring, device="python")
    b = Poly([2, 0, 0, 0], ring, device="python")

    expr = (-a) + b  # builds NEG(a) feeding an ADD, should become b - a
    linear = schedule_for(expr.intt().node)

    has_sub = False
    has_neg = False
    for call in linear.src:
        for n in call.src[0].toposort():
            if n.op is Op.SUB:
                has_sub = True
            if n.op is Op.NEG:
                has_neg = True
    assert has_sub, "expected SUB after canonicalization"
    assert not has_neg, "NEG should have been rewritten to SUB"


def test_schedule_splits_at_copy_ir():
    ring = large_prime_ring(4)
    p = Poly([1, 2, 3, 4], ring, device="python")
    p2 = p.to("cuda:0")

    linear = schedule_for(p2.intt().node)

    # There should be a COPY kernel targeting cuda:0 for this simple graph,
    # even though RNS conversions may run on the python device.
    copy_ops = [call for call in linear.src if call.src[0].op is Op.COPY]
    assert len(copy_ops) == 1
    assert copy_ops[0].src[0].device == "cuda:0"


def test_schedule_copy_and_add_on_cuda_ir():
    ring = large_prime_ring(4)
    # One poly starts on python and moves to cuda, the other is created directly on cuda.
    p = Poly([1, 2, 3, 4], ring, device="python")
    p_cuda = p.to("cuda:0")
    q_cuda = Poly([4, 3, 2, 1], ring, device="cuda:0")

    r = p_cuda + q_cuda
    linear = schedule_for(r.intt().node)

    # Expect COPY kernels for cross-device transfers, followed by compute kernels.
    copy_ops = [call for call in linear.src if call.src[0].op is Op.COPY]
    assert len(copy_ops) >= 1
    assert all(call.src[0].device == "cuda:0" for call in copy_ops)

    # Compute calls have body=SINK(STORE(PARAM, computation), ...)
    # The ADD may be wrapped in MOD_REDUCE, so check recursively
    def contains_add(node):
        if node.op is Op.ADD:
            return True
        return any(contains_add(s) for s in node.src)

    def is_add_kernel(call):
        root = call.src[0]
        if root.op is not Op.SINK or not root.src:
            return False
        store = root.src[0]
        if store.op is not Op.STORE or len(store.src) < 2:
            return False
        return contains_add(store.src[1])

    add_kernels = [call for call in linear.src if is_add_kernel(call)]
    assert len(add_kernels) >= 1
    assert all(isinstance(call.src[0].arg, KernelInfo) and call.src[0].arg.device == "cuda:0" for call in add_kernels)


@pytest.mark.parametrize("input_domain", [Domain.COEFF, Domain.NTT])
def test_copy_preserves_domain_through_export(input_domain):
    """The exported copy and its destination keep the input domain."""
    ring = large_prime_ring(4)
    p = Poly([1, 2, 3, 4], ring, device="python")

    if input_domain == Domain.NTT:
        p = p.ntt()

    # Copy to another device
    p2 = p.to("cuda:0")
    assert p2.domain == input_domain

    body, _ = p2.export()
    assert body.src[0].domain == p2.domain == input_domain


class TestToRingView:
    @pytest.mark.parametrize("view_first", [False, True])
    def test_output_view_shares_destination(self, view_first):
        ring = large_prime_ring(4)
        x = Poly([1, 2, 3, 4], ring).realize()
        source = x + x
        view = source.to_quotient_ring(ring[1:3])
        incremented = source + 1
        body, bindings = view.export(source, incremented) if view_first else source.export(view, incremented)
        assert not view.is_realized
        assert not any(n.is_realized() for n in body.src)
        compiled = Poly.compile(body)
        assert all(call.body.op is not Op.COPY for call in compiled.src)

        Poly.run(compiled, bindings)
        assert incremented.tolist() == [3, 4, 6, 8]
        assert view.tolist() == source.tolist() == [2, 4, 6, 8]
        assert view.node.buffer.base is source.node.buffer
        assert view.node.buffer.offset == ring.n * ring.dtype.itemsize

    def test_view_of_ntt_reuses_transform_storage(self):
        ring = RingSpec(n=4, moduli=(17, 97, 113))
        x = Poly([1, 2, 3, 4], ring).realize()
        view = x.ntt().to_quotient_ring(ring[1:]).realize()

        assert view.node.buffer.base.nbytes == ring.nbytes
        assert view.node.buffer.offset == ring.n * ring.dtype.itemsize
        assert view.tolist() == [1, 2, 3, 4]

    def test_output_view_keeps_write_dependency(self):
        ring = RingSpec(n=4, moduli=(17, 97, 113))
        x = Poly([1, 2, 3, 4], ring).realize()
        dst = Poly([0] * ring.n, ring).realize()
        view = x.to_quotient_ring(ring[1:])

        result = Poly(view.node.after(dst.node.store(x.node))).realize()

        assert result.is_realized
        assert result.node.buffer.base is x.node.buffer
        assert dst.tolist() == [1, 2, 3, 4]

    def test_to_ring_buffer_view(self):
        # Create rings where smaller is a prefix of larger
        large_ring = large_prime_ring(4)
        small_ring = large_ring[:2]

        # Create poly in larger ring, convert to smaller
        p = Poly([1, 2, 3, 4], large_ring, device="python")
        p.realize()

        p_small = p.to_quotient_ring(small_ring)
        body, _ = p_small.export()
        linear = schedule(body)

        # Viewing realized storage needs no executable call or new allocation.
        assert not linear.src
        view = p_small.node.base
        assert view.op is Op.BUFFER_VIEW
        assert view.arg == (small_ring.storage_size, 0)
        assert view.is_realized()
        assert view.buffer.base is p.node.base.buffer.base
        assert p_small.tolist() == p.tolist()

        q = Poly([4, 3, 2, 1], large_ring, device="python").realize()
        q_small = q.to_quotient_ring(small_ring)
        body, _ = q_small.export()
        replay = schedule(body)
        assert not replay.src
        assert q_small.node.base.buffer.base is q.node.base.buffer.base

    @pytest.mark.parametrize("realized", [False, True], ids=["lazy", "realized"])
    @pytest.mark.parametrize("limbs", [slice(None, 1), slice(1, 3)], ids=["prefix", "offset"])
    def test_clone_of_view_uses_fresh_storage(self, realized, limbs):
        ring = RingSpec(n=8, moduli=(17, 97, 113))
        source = Poly(list(range(ring.n)), ring, device="python").ntt()
        if realized:
            source.realize()
        small_ring = ring[limbs]
        view = source.to_quotient_ring(small_ring)
        clone = view.clone().realize()

        assert clone.tolist() == view.tolist()
        assert clone.node.base.buffer.base.nbytes == small_ring.nbytes
        source.realize()
        assert clone.node.base.buffer.base is not source.node.base.buffer.base

    @pytest.mark.parametrize("consume", [lambda value: value, function(lambda value: value)], ids=["eager", "function"])
    def test_fused_view_followed_by_scaling(self, consume):
        ring = large_prime_ring(4, dtypes.uint32)
        x = Poly([1, 2, 3, 4], ring, device="python").ntt().realize()
        y = Poly([4, 3, 2, 1], ring, device="python").ntt().realize()
        result = consume((x + y).to_quotient_ring(ring[1:3]) * 3).realize()

        assert result.ring == ring[1:3]
        assert result.domain is Domain.NTT
        assert result.tolist() == [15, 15, 15, 15]

    def test_to_ring_fused_view(self):
        # Create rings where smaller is a prefix of larger
        large_ring = large_prime_ring(4)
        small_ring = large_ring[:2]

        # Create polys
        p_large = Poly([1, 2, 3, 4], large_ring, device="python")
        p_large.realize()

        p_small = Poly([4, 3, 2, 1], small_ring, device="python")
        p_small.realize()

        # TO_RING view followed by ADD - view should be fused into ADD kernel
        p_view = p_large.to_quotient_ring(small_ring)
        result = p_view + p_small

        linear = schedule_for(result.intt().node)

        # Count kernel types
        to_ring_kernels = [call for call in linear.src if call_op(call) is Op.TO_RING]
        buffer_view_kernels = [call for call in linear.src if call.src[0].op is Op.BUFFER_VIEW]
        compute_kernels = [call for call in linear.src if call.src[0].op is Op.SINK]

        assert len(to_ring_kernels) == 0, "found independent to_ring kernel"

        # The TO_RING view should be fused into the ADD kernel, not a separate BUFFER_VIEW
        assert len(buffer_view_kernels) == 0, (
            f"Expected TO_RING view to be fused into elementwise kernel, but found {len(buffer_view_kernels)} BUFFER_VIEW kernel(s)"
        )

        # Verify we have compute kernels (for the ADD and any NTT/INTT)
        assert len(compute_kernels) >= 1, "Expected at least one compute kernel"

    def test_fused_realized_view_is_passed_as_input_subbuffer(self):
        """
        Regression: a realized quotient view feeding another compute kernel
        should become a sized input subbuffer, not a larger base buffer plus an
        in-kernel TO_RING.
        """
        large_ring = large_prime_ring(4)
        small_ring = large_ring[:2]

        p_large = Poly([1, 2, 3, 4], large_ring, device="python")
        p_large.realize()
        p_small = Poly([4, 3, 2, 1], small_ring, device="python")
        p_small.realize()

        result = p_large.to_quotient_ring(small_ring) + p_small
        body, bindings = result.export()
        linear = link_linear(schedule(body), bindings)

        compute_kernels = [call for call in linear.src if call.src[0].op is Op.SINK]
        assert compute_kernels, "Expected at least one compute kernel"
        final_kernel = compute_kernels[-1]

        assert all(buf.nbytes == small_ring.nbytes for buf in call_buffers(final_kernel)), "expected fused kernel to consume sized view buffers"
        assert all(n.op is not Op.TO_RING for n in final_kernel.src[0].toposort()), (
            "expected view to become an input subbuffer, not an in-kernel TO_RING"
        )
        assert all(n.op is not Op.BUFFER_VIEW for n in final_kernel.src[0].toposort()), "BUFFER_VIEW should not remain inside compute kernel bodies"

    def test_to_ring_of_elementwise_chain_does_not_emit_buffer_view(self):
        """
        Regression case: (p + q).to_quotient_ring(view_ring) should stay in an elementwise
        compute kernel. A BUFFER_VIEW over ADD is invalid and crashes schedule.
        """
        large_ring = large_prime_ring(4)
        small_ring = large_ring[:2]

        p = Poly([1, 2, 3, 4], large_ring, device="python")
        q = Poly([4, 3, 2, 1], large_ring, device="python")
        result = (p + q).to_quotient_ring(small_ring)

        linear = schedule_for(result.node)

        buffer_view_kernels = [call for call in linear.src if call.src[0].op is Op.BUFFER_VIEW]
        assert len(buffer_view_kernels) == 0, (
            f"Expected TO_RING view on elementwise chain to be indexified/fused, found {len(buffer_view_kernels)} BUFFER_VIEW kernel(s)"
        )

    def test_full_schedule_poly_pipeline_has_no_nested_buffer_view_in_conversion_chain(self):
        """
        In the full Poly scheduling pipeline (as used by Poly.realize), conversion
        chains should not leave BUFFER_VIEW nodes inside compute SINK kernels.
        """
        large_ring = large_prime_ring(8)
        small_ring = large_ring[1:3]

        p = Poly([1] * 8, large_ring, device="python")
        value = p.to_quotient_ring(small_ring).ntt()

        linear = schedule_for(value.node)
        assert linear.src, "expected schedule to produce at least one call"

        sink_roots = [call.src[0] for call in linear.src if call.src[0].op is Op.SINK]
        assert sink_roots, "expected at least one SINK kernel root"
        for sink_root in sink_roots:
            assert all(n.op is not Op.BUFFER_VIEW for n in sink_root.toposort()), (
                "BUFFER_VIEW must not appear inside SINK kernel bodies; BUFFER_VIEW should be root-level materialization only"
            )

    def test_reordered_quotient_lowers_to_destination_sized_kernel(self):
        src = RingSpec(n=4, moduli=(17, 41, 73), dtype=dtypes.uint32)
        dst = src[::-2]
        x = Poly([3, 41, 73, 2000], src).realize()
        result = x.to_quotient_ring(dst)

        linear = schedule_for(result.node)
        (call,) = linear.src
        body = call.src[0]
        assert all(n.op is not Op.TO_RING for n in body.toposort())
        assert body.arg.ring == dst
        assert result.tolist() == [3, 41, 73, 2000 % dst.q]

    def test_to_ring_then_ntt_runs_ntt_on_destination_ring(self):
        """The NTT only needs the primes kept by the quotient view."""
        large_ring = large_prime_ring(8)
        small_ring = large_ring[2:6]

        p = Poly([1] * large_ring.n, large_ring, device="python")
        p.realize()

        linear = schedule_for(p.to_quotient_ring(small_ring).ntt().node)

        ntt_kernels = [call for call in linear.src if call_op(call) is Op.NTT]
        assert len(ntt_kernels) == 1, f"expected exactly one NTT kernel, found {len(ntt_kernels)}"

        ntt_info = ntt_kernels[0].src[0].arg
        assert isinstance(ntt_info, KernelInfo)
        assert ntt_info.ring == small_ring, "expected NTT to run on the destination ring, not the source ring"

    def test_fused_to_ring_view_after_realized_ntt_uses_offset_indexing(self):
        """
        Regression: when a quotient TO_RING view stays fused over a compute chain
        whose NTT inputs were already materialized, the final kernel must still
        index those inputs with the view offset instead of reading from plain GIDX.
        """
        large_ring = large_prime_ring(8)
        small_ring = large_ring[2:6]

        p1 = Poly([i + 1 for i in range(large_ring.n)], large_ring, device="python")
        p2 = Poly([2 * i + 3 for i in range(large_ring.n)], large_ring, device="python")
        p3 = Poly([5 * i + 7 for i in range(large_ring.n)], large_ring, device="python")
        p4 = Poly([11 * i + 13 for i in range(large_ring.n)], large_ring, device="python")

        result = (p1.ntt() - (p2.ntt() * p3.ntt()) + p4.ntt()).to_quotient_ring(small_ring)
        offset = result.node.view_offset
        assert offset is not None and offset > 0

        linear = schedule_for(result.node)
        sink_roots = [call.src[0] for call in linear.src if call.src[0].op is Op.SINK]
        assert sink_roots, "expected at least one compute kernel"

        final_kernel = sink_roots[-1]
        has_offset_index = any(
            n.op is Op.INDEX
            and len(n.src) == 2
            and n.src[1].op is Op.ADD
            and any(s.op is Op.GIDX for s in n.src[1].src)
            and any(s.const_val == offset for s in n.src[1].src)
            for n in final_kernel.toposort()
        )
        assert has_offset_index, "expected fused quotient view to load realized inputs at GIDX + view_offset"

    def test_fused_to_ring_view_over_compute_reduces_before_store(self):
        """
        Regression: when a quotient TO_RING view stays fused over compute, the
        final STORE still needs a canonical reduced value.
        """
        large_ring = large_prime_ring(4)
        small_ring = large_ring[:2]

        p1 = Poly([i + 1 for i in range(large_ring.n)], large_ring, device="python")
        p2 = Poly([2 * i + 3 for i in range(large_ring.n)], large_ring, device="python")
        p3 = Poly([5 * i + 7 for i in range(large_ring.n)], large_ring, device="python")
        p4 = Poly([11 * i + 13 for i in range(large_ring.n)], large_ring, device="python")

        result = (p1.ntt() - (p2.ntt() * p3.ntt()) + p4.ntt()).to_quotient_ring(small_ring)
        linear = schedule_for(result.node)

        final_kernel = [call.src[0] for call in linear.src if call.src[0].op is Op.SINK][-1]
        store = next(n for n in final_kernel.toposort() if n.op is Op.STORE)

        assert store.src[1].op is Op.MOD_REDUCE, "expected fused quotient view output to be reduced before STORE"
        assert all(n.ring is None for n in final_kernel.toposort())


@pytest.mark.parametrize("domain", [Domain.COEFF, Domain.NTT])
@pytest.mark.parametrize("decorate", [lambda fn: fn, function, jit], ids=["eager", "function", "jit"])
@pytest.mark.parametrize("materialized", [False, True], ids=["fused", "materialized"])
def test_shared_compute_source_can_feed_multiple_view_offsets(domain, decorate, materialized):
    """
    Regression: one computed source may feed multiple quotient views with
    different offsets in the same realization.
    """
    ring = RingSpec(n=8, moduli=(17, 97, 113, 193))
    xs, ys = [110 + i for i in range(ring.n)], [2 * i + 3 for i in range(ring.n)]
    x, y = Poly(xs, ring), Poly(ys, ring)
    if domain is Domain.NTT:
        x, y = x.ntt(), y.ntt()
    realize(x, y)

    @decorate
    def split(a, b):
        source = a + b
        if materialized:
            source = source.contiguous()
        return source.to_quotient_ring(ring[:2]), source.to_quotient_ring(ring[2:])

    left, right = split(x, y)
    realize(left, right)
    for result, expected_ring in ((left, ring[:2]), (right, ring[2:])):
        assert result.ring == expected_ring
        assert result.domain is domain
        assert result.tolist() == [a + b for a, b in zip(xs, ys, strict=True)]


@pytest.mark.parametrize("domain", [Domain.COEFF, Domain.NTT])
@pytest.mark.parametrize("decorate", [lambda fn: fn, function, jit], ids=["eager", "function", "jit"])
def test_nested_compute_views_use_relative_offsets(domain, decorate):
    ring = RingSpec(n=8, moduli=(17, 97, 113, 193))
    xs, ys, zs = [110 + i for i in range(ring.n)], [2 * i + 3 for i in range(ring.n)], [3 * i + 7 for i in range(ring.n)]
    x, y, z = Poly(xs, ring), Poly(ys, ring), Poly(zs, ring[1:])
    if domain is Domain.NTT:
        x, y, z = x.ntt(), y.ntt(), z.ntt()
    realize(x, y, z)

    @decorate
    def project(a, b, c):
        return ((a + b).to_quotient_ring(ring[1:]) + c).to_quotient_ring(ring[2:])

    result = project(x, y, z).realize()
    assert result.ring == ring[2:]
    assert result.domain is domain
    assert result.tolist() == [a + b + c for a, b, c in zip(xs, ys, zs, strict=True)]


def test_analyze_ring_lowering_tracks_growth_through_to_ring_views():
    """
    Regression: additive growth must propagate through TO_RING view nodes.

    Without this, overflow analysis underestimates ADD chains that repeatedly
    pass through view-level TO_RING, which can leave long unreduced ADD chains
    in MOD_REDUCE kernels.
    """
    ring = large_prime_ring(4)
    rings = [ring[:k] for k in range(len(ring.moduli), 9, -1)]  # 22 -> 10

    src = Node.const(7).as_ring(ring, Domain.COEFF)
    acc = src.to_ring(rings[1])
    for r in rings[2:]:
        # Force a view-level TO_RING boundary between additive steps.
        acc = acc.to_ring(r)
        term = src.to_ring(r)
        acc = Node(Op.ADD, dtype=src.dtype, src=(acc, term))

    analysis = analyze_ring_lowering(Node.sink(acc))

    final_add = acc.base
    assert final_add.op is Op.ADD
    child_through_view = final_add.src[0].base
    assert child_through_view.op is Op.TO_RING

    assert (final_add, child_through_view) in analysis.overflow_add_reduce_edges, (
        "Expected overflow analysis to mark ADD input flowing through TO_RING view."
    )


@pytest.mark.parametrize("dom", [Domain.NTT, Domain.COEFF])
def test_indexify_view_over_lowered_constant(dom):
    """Ring lowering keeps the constant's domain marker for quotient-view indexing."""
    ring = large_prime_ring(8)
    constant = Node.const(7).as_ring(ring, dom)
    lowered = rewrite(constant, lower_ring(analyze_ring_lowering(constant)), bottom_up=True)
    view = lowered.to_ring(ring[2:4])
    indexed = rewrite(view, indexify)
    assert indexed.ring == ring[2:4]
    assert indexed.domain is dom
    assert all(n.op is not Op.TO_RING for n in indexed.toposort())


@pytest.mark.parametrize("specialized", [False, True])
@pytest.mark.parametrize("case", ["empty", "non_store", "store_arity", "computed_target", "indexed_target", "index_arity"])
def test_kernel_rejects_invalid_store_structure(specialized, case):
    ring = large_prime_ring(8)[:1]
    output, source = [Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "python")) for i in range(2)]
    idx = Node(Op.GIDX, dtypes.index)
    value = Node(Op.NTT, ring.dtype, src=(source,)) if specialized else source.index(idx).load()
    stores = {
        "empty": (),
        "non_store": (value,),
        "store_arity": (Node(Op.STORE, ring.dtype, src=(output,)),),
        "computed_target": (value.store(value),),
        "indexed_target": (value.index(idx).store(value),),
        "index_arity": (Node(Op.INDEX, ring.dtype, src=(output,)).store(value),),
    }
    ast = Node(Op.SINK, src=stores[case], arg=KernelInfo("python", ring, Domain.NTT))
    with pytest.raises(ValueError, match="Invalid IR node"):
        lower_kernel(ast, PythonRenderer.supported_dtypes)


@pytest.mark.parametrize(
    "build",
    [
        lambda x, ring: Node(Op.NTT, ring.dtype, src=(x, x)),
        lambda x, ring: Node(Op.INTT, dtypes.uint32, src=(x,)),
        lambda x, ring: Node(Op.NTT, ring.dtype, src=(x + x,)),
        lambda x, ring: Node(Op.RESCALE, ring.dtype, src=(x,), arg=ToRingArg(ring)),
        lambda x, ring: Node(Op.TO_RING, ring.dtype, src=(x,), arg=ring),
        lambda x, ring: Node(Op.TO_RNS, ring.dtype, src=(x,), arg=ToRnsArg(ring, 1)),
        lambda x, ring: Node(Op.TO_RNS, ring.dtype, src=(x.replace(dtype=dtypes.uint32),), arg=ToRnsArg(ring, 0)),
        lambda x, ring: Node(Op.TO_RNS, ring.dtype, src=(x.replace(dtype=dtypes.uint32),), arg=ToRnsArg(ring, 2)),
        lambda x, ring: Node(Op.FROM_RNS, ring.dtype, src=(x,)),
        lambda x, ring: Node(Op.RANDOM, ring.dtype, src=(x,), arg=RandomArg(Ternary(ring.n), 0)),
    ],
    ids=[
        "ntt-arity",
        "intt-dtype",
        "ntt-expression",
        "rescale-arg",
        "to-ring-arg",
        "to-rns-input",
        "to-rns-width",
        "to-rns-size",
        "from-rns-output",
        "rng-key",
    ],
)
def test_kernel_rejects_invalid_specialized_operation(build):
    ring = large_prime_ring(128, dtypes.uint64)[:1]
    source = Node(Op.PARAM, ring.dtype, arg=ParamArg(1, ring.storage_size, "python"))
    value = build(source, ring)
    output = Node(Op.PARAM, value.dtype, arg=ParamArg(0, ring.storage_size, "python"))
    ast = Node.sink(output.store(value)).replace(arg=KernelInfo("python", ring, Domain.NTT))
    with pytest.raises(ValueError, match="Invalid IR node"):
        lower_kernel(ast, PythonRenderer.supported_dtypes)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize(
    "src, input_size, output_size, message",
    [
        (RingSpec(4, (17,), dtypes.uint32), 4, 2, "ring degree mismatch"),
        (RingSpec(2, (17,), dtypes.uint64), 2, 2, "ring dtype mismatch"),
        (RingSpec(2, (17, 113), dtypes.uint32), 2, 2, "TO_RING input size"),
        (RingSpec(2, (17,), dtypes.uint32), 2, 1, "TO_RING output size"),
    ],
)
def test_kernel_rejects_incompatible_to_ring_parameters(src, input_size, output_size, message, indexed):
    dst = RingSpec(2, (97,), dtypes.uint32)
    source = Node(Op.PARAM, dst.dtype, arg=ParamArg(1, input_size, "python"))
    output = Node(Op.PARAM, dst.dtype, arg=ParamArg(0, output_size, "python"))
    target = output.index(Node(Op.GIDX, dtypes.index)) if indexed else output
    value = Node(Op.TO_RING, dst.dtype, src=(source,), arg=ToRingArg(dst))
    ast = Node.sink(target.store(value)).replace(arg=KernelInfo("python", src, Domain.COEFF))
    with pytest.raises(ValueError, match=message):
        spec.validate_kernel(tuple(ast.toposort()))


def test_generated_spec_rejects_sink_as_index():
    ring = large_prime_ring(8)[:1]
    output, source = [Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "python")) for i in range(2)]
    idx = Node(Op.GIDX, dtypes.index)
    invalid_index = Node(Op.SINK, dtypes.index, src=(idx,))
    ast = Node.sink(output.index(invalid_index).store(source.index(idx).load())).replace(arg=KernelInfo("python", ring, Domain.NTT))
    with pytest.raises(ValueError, match="Invalid IR node"):
        spec.validate(ast.toposort(), spec.modular)


def test_generated_kernel_requires_indexed_store():
    ring = large_prime_ring(8)[:1]
    output, source = [Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, "python")) for i in range(2)]
    value = source.index(Node(Op.GIDX, dtypes.index)).load()
    ast = Node.sink(output.store(value)).replace(arg=KernelInfo("python", ring, Domain.NTT))
    with pytest.raises(ValueError, match="Invalid IR node: Op.STORE"):
        lower_kernel(ast, PythonRenderer.supported_dtypes)


def test_kernel_rejects_conflicting_parameter_definitions():
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    idx = Node(Op.GIDX, dtypes.index)
    output = Node(Op.PARAM, ring.dtype, arg=ParamArg(0, ring.storage_size, "python"))
    inputs = [Node(Op.PARAM, ring.dtype, arg=ParamArg(1, size, "python")).index(idx).load() for size in (ring.storage_size, ring.storage_size * 2)]
    ast = Node(Op.SINK, src=(output.index(idx).store(inputs[0] + inputs[1]),), arg=KernelInfo("python", ring, Domain.NTT))
    with pytest.raises(ValueError, match="one PARAM definition per slot"):
        lower_kernel(ast, PythonRenderer.supported_dtypes)


@pytest.mark.parametrize(
    "devices", [("python",), ("python", "python", "python"), ("cuda:0", "python")], ids=["missing-src", "extra-src", "wrong-dst"]
)
def test_compilation_rejects_invalid_copy_operands(devices):
    src = Node.new_buffer("python", 1, dtypes.uint8)
    body = Node.param(1, src).copy_to_device("python")
    call = body.call(*(Node.new_buffer(device, 1, dtypes.uint8) for device in devices))
    with pytest.raises(ValueError):
        compile_linear(Node(Op.LINEAR, src=(call,)))


@pytest.mark.parametrize("device", ["python", pytest.param("cuda:0", marks=pytest.mark.requires_cuda)])
@pytest.mark.parametrize("op", [Op.SINK, Op.COPY])
def test_execution_uses_bound_outputs_without_return_values(device, op):
    ring = large_prime_ring(128, dtypes.uint32)[:1]
    source = Buffer(device, ring.nbytes)
    output = Buffer(device, ring.nbytes)
    out, src = Node.from_buffer(output, ring.dtype), Node.from_buffer(source, ring.dtype)
    if op is Op.SINK:
        # Slot 1 has no execution binding. Only slots 0 and 2 belong to this kernel.
        inputs = (src, Node.param(99, src), out)
        target, operand = Node.param(2, out), Node.param(0, src)
        idx = Node(Op.GIDX, dtypes.index)
        store = target.index(idx).store(operand.index(idx).load())
        ast = Node(Op.SINK, src=(store,), arg=KernelInfo(device, ring, Domain.NTT))
    else:
        inputs = (out, src)
        ast = Node.param(1, src).copy_to_device(device)
    call = ast.call(*inputs)
    linear = compile_linear(Node(Op.LINEAR, src=(call,)))

    def run_each():
        for lowered in linear.src:
            assert run_call(lowered) is None
            assert get_output_slots(lowered.body) == ((2,) if op is Op.SINK else (0,))

    for iteration, execute in enumerate((run_each, lambda: run_linear(linear)), 1):
        payload = bytes((i + iteration) % 256 for i in range(source.nbytes))
        source.copyin(memoryview(payload))
        assert execute() is None
        assert bytes(output.as_buffer()) == payload[output.offset : output.offset + output.nbytes]

    assert run_linear(Node(Op.LINEAR)) is None


def test_kernel_is_lowered_and_compiled_once(monkeypatch):
    from unittest.mock import patch

    from ren.backends import python
    from ren.device import Device
    from ren.engine import codegen

    ring = RingSpec(n=4, moduli=(17,))
    source = Poly([1, 2, 3, 4], ring, device="python").realize()
    linear = schedule_for((source + 1).node)

    monkeypatch.setitem(Device._backends, "python", python.PythonBackend())
    codegen._compile_kernel.cache_clear()
    with (
        patch.object(codegen.rules, "lower_modular", wraps=codegen.rules.lower_modular) as lower,
        patch.object(python, "PythonProgram", wraps=python.PythonProgram) as build,
    ):
        for _ in range(2):
            compile_linear(linear)
            lower.assert_called_once()
            build.assert_called_once()
