"""Check CUDA program lowering without a GPU."""

from fractions import Fraction
from unittest.mock import Mock

import pytest

from ren import prof
from ren.context import Context
from ren.backends.cuda import lowering
from ren.backends.cuda.renderer import CUDARenderer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import to_program
from ren.engine.realize import compile_linear
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ParamArg, ToRingArg, ToRnsArg
from ren.ir.call import kernel_params
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.ring import Domain, Residue, RingSpec
from ren.tables import Tables
from tests.cuda.program_signature import assert_matches_signature
from ren.poly import Poly
from tests.utils import _ring, render_cuda, schedule_for

N = 16
RING = _ring(N, [31, 31, 31, 31])


@pytest.fixture
def python_tables(monkeypatch):
    """Use Python buffers for the tables that lowering looks up on cuda:0."""
    monkeypatch.setitem(Tables._instances, "cuda:0", Tables("python"))
    backend = Mock(call_lowering=lowering.call_lowering("sm_120"), renderer=CUDARenderer())
    monkeypatch.setitem(Device._backends, "cuda:0", backend)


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
    idx = Node(Op.GIDX, dtypes.index)
    out, a, b = (_param(i, ring.dtype, ring.storage_size) for i in range(3))
    value = (a.index(idx).load() + b.index(idx).load()).mod_reduce(None)
    return Node(Op.SINK, src=(out.index(idx).store(value),), arg=KernelInfo("cuda:0", ring, Domain.NTT))


def test_generated_program():
    body = _generated()
    program = to_program(body, CUDARenderer())
    sink, source = program.src
    assert (program.op, sink.op, source.op) == (Op.PROGRAM, Op.SINK, Op.SOURCE)
    assert tuple(p.arg.slot for p in program.arg.params) == (0, 1, 2) and program.arg.outs == (0,)
    assert program.arg.threads == body.arg.ring.storage_size
    assert f"void {sink.arg.name}(" in source.arg


def test_ntt_rotation_and_multiplication_share_cuda_source():
    ring = _ring(4, [31])
    x, y = (Poly(values, ring).ntt().realize() for values in ([1, 2, 3, 4], [4, 3, 2, 1]))
    linear = schedule_for(x.rotate(1).node, (x * y).node)
    rotate, mul = linear.src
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


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("target,mode", [(RING[:3], Residue.BALANCED), (RING[2:], Residue.NONNEGATIVE)], ids=["prefix", "base_change"])
def test_to_ring_generates_one_thread_per_coefficient(target, mode, indexed, python_tables):
    ring = RING[:2]
    body = _specialized(Op.TO_RING, ring, arg=ToRingArg(target, mode), out_size=target.storage_size)
    if indexed:
        out, value = body.src[0].src
        body = body.replace(src=(out.index(Node(Op.GIDX, dtypes.index)).store(value),))
    (call,) = _lower(body)
    sink, source = call.body.src
    assert call.inputs == kernel_params(body.toposort())
    assert set(call.body.arg.outs) == {0} and call.body.arg.threads == N
    assert sink.arg.ring == ring[:1] and sink.arg.domain is Domain.COEFF
    assert len(sink.src) == len(target.moduli)
    assert all(n.op not in (Op.TO_RING, Op.TO_RNS, Op.FROM_RNS) for n in sink.toposort())
    assert f"if (idx >= {N}ULL) return;" in source.arg
    assert_matches_signature(call)


@pytest.mark.parametrize("indexed", [False, True])
def test_to_rns_generates_one_thread_per_residue(indexed, python_tables):
    ring = RING[:2]
    body = _specialized(Op.TO_RNS, ring, arg=ToRnsArg(ring, 3), in_dtype=dtypes.uint32, in_size=N * 3)
    if indexed:
        out, value = body.src[0].src
        body = body.replace(src=(out.index(Node(Op.GIDX, dtypes.index)).store(value),))
    (call,) = _lower(body)
    assert call.body.arg.outs == (0,)
    assert call.body.arg.threads == ring.storage_size
    assert all(n.op is not Op.TO_RNS for n in call.body.src[0].toposort())
    assert f"if (idx >= {ring.storage_size}ULL) return;" in call.body.src[1].arg


@pytest.mark.parametrize("case", CASES)
def test_lowered_program_matches_kernel_signature(case, python_tables):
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


def test_lowered_rescale_binds_caller_operands(python_tables):
    body = CASES["rescale_quotient"][0]
    out, source = kernel_params(body.toposort())
    args = [(Node.param(i, out), Node.param(i + 1, source)) for i in (4, 6)]
    linear = compile_linear(Node(Op.LINEAR, src=tuple(body.call(*pair) for pair in args)))
    assert [call.inputs[:2] for call in linear.src] == [(src, dst) for dst, src in args]


@pytest.mark.parametrize("body", [_generated(), _specialized(Op.NTT, RING[:2])], ids=["generated", "ntt"])
def test_profile_uses_kernel_entry_point(body, monkeypatch, python_tables):
    events = []
    monkeypatch.setattr(prof, "cpu_events", events)
    with Context(PROFILE=1):
        (call,) = _lower(body)
    assert [event.name for event in events if event.name.startswith("make_kernel:")] == [f"make_kernel:{call.body.src[0].arg.name}"]
