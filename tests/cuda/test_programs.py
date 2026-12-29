"""Check CUDA program lowering without a GPU."""

from fractions import Fraction
from unittest.mock import Mock

import pytest

from ren import prof
from ren.context import Context
from ren.backends.cuda.renderer import CUDARenderer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import render_kernel
from ren.engine.compile import compile_linear
from ren.ir import AxisType, Node, Op
from ren.ir.node import KernelInfo, ParamArg, ToRingArg, ToRnsArg
from ren.ir.call import kernel_params
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.ring import Domain, Residue, RingSpec
from tests.cuda.program_signature import assert_matches_signature
from ren.poly import Poly
from tests.utils import _ring, render_cuda, schedule_for

N = 16
RING = _ring(N, [31, 31, 31, 31])


@pytest.fixture
def cuda_renderer(monkeypatch):
    renderer = CUDARenderer("sm_120")
    renderer.compiler = Mock()
    renderer.compiler.compile.return_value = (b"image", b"symbol")
    monkeypatch.setattr(Device, "renderer_for", Mock(return_value=renderer))


def _param(slot: int, dtype, size: int) -> Node:
    return Node(Op.PARAM, dtype, arg=ParamArg(slot, size, "cuda:0"))


def _specialized(op: Op, ring: RingSpec, *, arg=None, out_dtype=None, out_size=None, in_dtype=None, in_size=None) -> Node:
    """Build the scheduler's SINK(STORE(out, op(in))) for a specialized operation."""
    source = _param(1, in_dtype or ring.dtype, in_size or ring.storage_size)
    out_dtype = out_dtype or ring.dtype
    value = Node(op, out_dtype, (source,), arg)
    return Node(Op.SINK, src=(_param(0, out_dtype, out_size or ring.storage_size).store(value),), arg=KernelInfo("cuda:0", ring))


def _random(dist) -> Node:
    ring = RING[:2]
    key = _param(1, dtypes.uint32, 8)
    out = _param(0, ring.dtype, ring.storage_size)
    value = Node(Op.RANDOM, ring.dtype, (key, Node.param(2, Node.const(7, dtypes.uint64))), dist)
    return Node(Op.SINK, src=(out.store(value),), arg=KernelInfo("cuda:0", ring))


def _generated() -> Node:
    ring = RING[:2]
    idx = Node.range(ring.storage_size, 0, AxisType.WEAK)
    out, a, b = (_param(i, ring.dtype, ring.storage_size) for i in range(3))
    value = (a.index(idx).load() + b.index(idx).load()).mod_reduce(None)
    return Node(Op.SINK, src=(out.index(idx).store(value).end(idx),), arg=KernelInfo("cuda:0", ring))


def test_generated_program():
    body = _generated()
    with Context(DEV="cuda:sm_120"):
        program = render_kernel(body, Device.renderer_for(Device.DEFAULT))
    sink, source = program.src
    assert (program.op, sink.op, source.op) == (Op.PROGRAM, Op.SINK, Op.SOURCE)
    assert tuple(p.arg.slot for p in program.arg.params) == (0, 1, 2) and program.arg.outs == (0,)
    assert program.arg.threads == body.arg.ring.storage_size
    assert f"void {sink.arg.name}(" in source.arg


def test_addition_shares_cuda_source_across_domains():
    x, y = (Node.new_buffer("cuda:0", RING.storage_size, RING.dtype) for _ in range(2))

    def render(domain: Domain):
        (call,) = schedule_for(x.as_ring(RING, domain) + y.as_ring(RING, domain)).src
        return render_cuda(call.body)

    assert render(Domain.COEFF) == render(Domain.NTT)


def test_ntt_rotation_and_multiplication_share_cuda_source():
    ring = _ring(4, [31])
    x, y = (Poly(values, ring).ntt().realize() for values in ([1, 2, 3, 4], [4, 3, 2, 1]))
    (rotate,) = schedule_for(x.rotate(1).node).src
    (mul,) = schedule_for((x * y).node).src
    assert render_cuda(rotate.body) == render_cuda(mul.body)


_mixed = RingSpec(N, (RING.moduli[0], RING.moduli[3]), dtype=RING.dtype)

# Kernel body, expected entry point, thread count (None for explicit dimensions), output slot.
CASES = {
    "rescale_quotient": (_specialized(Op.RESCALE, RING[:3], arg=RING[:2], out_size=RING[:2].storage_size), "ren_rescale_quotient", N, 1),
    "rescale_mixed": (_specialized(Op.RESCALE, RING[:3], arg=_mixed, out_size=_mixed.storage_size), "ren_rescale_mixed", N, 1),
    "random_ternary": (_random(Ternary(N)), "ren_random_ternary", N, 0),
    "random_sparse_ternary": (_random(SparseTernary(N, h=4)), "ren_random_sparse_ternary", None, 0),
    "random_uniform_bounded": (_random(UniformBounded(N, bound=100)), "ren_random_uniform_bounded", N, 0),
    "random_uniform_mod_q": (_random(UniformModQ(N)), "ren_random_uniform_mod_q", N * 2, 0),
    "random_gaussian": (_random(DiscreteGaussian(N, stdev=Fraction(16, 5))), "ren_random_sample", N, 0),
    "random_large_gaussian": (_random(DiscreteGaussian(N, stdev=Fraction(1 << 20))), "ren_random_large_discrete_gaussian", None, 0),
}


def _lower(body: Node) -> tuple[Node, ...]:
    """Return the CUDA calls for this scheduled kernel."""
    call = body.call(*kernel_params(body.toposort()))
    return compile_linear(Node(Op.LINEAR, src=(call,))).src


@pytest.mark.parametrize("target,mode", [(RING[:3], Residue.BALANCED), (RING[2:], Residue.NONNEGATIVE)], ids=["prefix", "base_change"])
def test_to_ring_generates_one_thread_per_coefficient(target, mode, cuda_renderer):
    ring = RING[:2]
    body = _specialized(Op.TO_RING, ring, arg=ToRingArg(target, mode), out_size=target.storage_size)
    (call,) = _lower(body)
    sink, source, _ = call.body.src
    assert call.inputs == kernel_params(body.toposort())
    assert call.body.arg.outs == (0,) and call.body.arg.threads == N
    assert len(sink.src) == len(target.moduli)
    assert all(n.op not in (Op.TO_RING, Op.TO_RNS, Op.FROM_RNS) for n in sink.toposort())
    assert f"if (idx >= {N}ULL) return;" in source.arg
    assert_matches_signature(call)


def test_to_rns_generates_one_thread_per_residue(cuda_renderer):
    ring = RING[:2]
    body = _specialized(Op.TO_RNS, ring, arg=ToRnsArg(ring, 3), in_dtype=dtypes.uint32, in_size=N * 3)
    (call,) = _lower(body)
    assert call.body.arg.outs == (0,)
    assert call.body.arg.threads == ring.storage_size
    assert all(n.op is not Op.TO_RNS for n in call.body.src[0].toposort())
    assert f"if (idx >= {ring.storage_size}ULL) return;" in call.body.src[1].arg


@pytest.mark.parametrize("case", CASES)
def test_lowered_program_matches_kernel_signature(case, cuda_renderer):
    body, name, threads, out = CASES[case]
    (call,) = _lower(body)
    info = call.body.arg
    assert call.body.src[0].arg.name.split("<", 1)[0] == name
    assert info.outs == (out,)
    if threads is None:
        assert info.threads == 0 and info.global_size and info.local_size
    else:
        assert info.threads == threads and not info.global_size and not info.local_size
    assert_matches_signature(call)


def test_lowered_rescale_binds_caller_operands(cuda_renderer):
    body = CASES["rescale_quotient"][0]
    out, source = kernel_params(body.toposort())
    args = [(Node.param(i, out), Node.param(i + 1, source)) for i in (4, 6)]
    linear = compile_linear(Node(Op.LINEAR, src=tuple(body.call(*pair) for pair in args)))
    assert [call.inputs[:2] for call in linear.src] == [(src, dst) for dst, src in args]


@pytest.mark.parametrize("body", [_generated(), _specialized(Op.NTT, RING[:2])], ids=["generated", "ntt"])
def test_profile_uses_kernel_entry_point(body, monkeypatch, cuda_renderer):
    events = []
    monkeypatch.setattr(prof, "cpu_events", events)
    with Context(PROFILE=1):
        (call,) = _lower(body)
    assert [event.name for event in events if event.name.startswith("compile:")] == [f"compile:{call.body.src[0].arg.name}"]
