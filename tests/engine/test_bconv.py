"""Exact RNS basis changes via a single generated kernel."""

from math import prod
from random import Random
import shutil
from unittest.mock import patch

import pytest

from ren import jit
from ren.backends.c.compiler import CCompiler
from ren.backends.python import PythonRenderer
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls, lower_kernel
from ren.engine.rules import rns
from ren.ir import Node, Op
from ren.ir.call import kernel_params
from ren.poly import Poly
from ren.ring import Domain, Residue, RingSpec
from tests.utils import _ring, eval_scalar, schedule_for


def _expected(values, src, dst, mode):
    radix = 1 << (8 * src.dtype.itemsize)
    half = src.q // 2 if mode is Residue.BALANCED else 0
    reps = [(x + half) % src.q - half for x in values]
    return b"".join((x * radix % q).to_bytes(src.dtype.itemsize, "little") for q in dst.moduli for x in reps)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("mode", list(Residue))
@pytest.mark.parametrize(
    "device",
    [
        "python",
        pytest.param("c", marks=pytest.mark.skipif(shutil.which(CCompiler().args[0]) is None, reason="requires a C compiler")),
        pytest.param("cuda:0", marks=pytest.mark.requires_cuda),
    ],
)
def test_bconv_exact_boundary_and_replay(dtype, mode, device):
    src = RingSpec(8, (17, 97), dtype)
    dst = RingSpec(8, (113, 97, 17), dtype)
    values = [0, 1, 823, 824, 825, 826, 1647, 1648]
    source = Poly(values, src, device=device).realize()
    expected = _expected(values, src, dst, mode)

    def lift(x: Poly) -> Poly:
        return x.lift_to_ring(dst, residue=mode)

    result = lift(source)
    assert result.tobytes() == expected
    assert result.ring == dst and result.domain is Domain.COEFF

    exported = lift(source)
    body, bindings = exported.export()
    linear = Poly.compile(body)
    (call,) = linear.src
    assert set(call.body.arg.outs) == {0} and call.body.arg.threads == src.n
    Poly.run(linear, bindings)
    assert exported.tobytes() == expected

    replay = jit(lift)
    assert replay(source).tobytes() == expected
    changed = [-1, -2, -824, -825, 0, 824, 825, 1649]
    assert replay(Poly(changed, src, device=device).realize()).tobytes() == _expected(changed, src, dst, mode)


def test_bconv_shares_loads_and_writes_disjoint_planes():
    src = RingSpec(8, (17, 97))
    dst = RingSpec(8, (113, 97, 17))
    x = Poly(list(range(src.n)), src, device="python").realize()
    linear = schedule_for(x.lift_to_ring(dst).node)
    (call,) = lower_calls(linear).src
    assert call.inputs == linear.src[0].inputs
    body = call.body
    assert body.op is Op.SINK and body.arg.ring == src[:1] and body.arg.domain is Domain.COEFF
    nodes = tuple(body.toposort())
    out, source = kernel_params(nodes)
    assert (out.arg.slot, out.size, source.arg.slot, source.size) == (0, dst.storage_size, 1, src.storage_size)
    idx = Node(Op.GIDX, dtypes.index)
    assert {n for n in nodes if n.op is Op.LOAD} == {source.index(idx + i * src.n).load() for i in range(2)}
    assert [store.src[0] for store in body.src] == [out.index(idx + j * src.n) for j in range(3)]
    assert not {n.op for n in nodes} & {Op.TO_RING, Op.TO_RNS, Op.FROM_RNS, Op.BUFFER, Op.RANGE}
    lowered = lower_kernel(body, PythonRenderer.supported_dtypes)
    assert all(n.dtype is not dtypes.uint128 for n in lowered.toposort())


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("mode", list(Residue))
def test_bconv_preserves_unreduced_shared_words(dtype, mode):
    src = RingSpec(8, (17, 97), dtype)
    values = [0, -1, 1, 824, 825, -825, 1648, 1649]
    radix = 1 << (8 * dtype.itemsize)
    # The highest word congruent to xR can be much larger than its prime.
    raw = b"".join((radix - 1 - (radix - 1 - x * radix) % p).to_bytes(dtype.itemsize, "little") for p in src.moduli for x in values)
    x = Poly.frombytes(raw, ring=src)
    dst = RingSpec(src.n, (97, 113), dtype)
    assert x._to_ring(dst, residue=mode).tobytes() == raw[src.n * dtype.itemsize :] + _expected(values, src, dst[1:], mode)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_bconv_single_digit_and_same_shape_specialization(dtype):
    dst = RingSpec(8, (17,), dtype)
    for moduli in [(113,), (113, 97), (113, 193)]:
        src = RingSpec(8, moduli, dtype)
        values = [0, 16, 17, 112, 113, src.q // 2, src.q // 2 + 1, -1]
        x = Poly(values, src).realize()
        for mode in Residue:
            assert x._to_ring(dst, residue=mode).tobytes() == _expected(values, src, dst, mode)


@pytest.mark.parametrize("device", ["python", pytest.param("cuda:0", marks=pytest.mark.requires_cuda)])
def test_bconv_ntt_segment_lift_and_consumer(device):
    dst = RingSpec(8, (113, 17, 97, 193), dtypes.uint32)
    src = dst[1:3]
    values = [0, 1, 412, 413, 824, 825, -1, -2]
    x = Poly(values, dst, device=device).realize()
    view = x.to_quotient_ring(src).realize()
    assert view.lift_to_ring(dst).tobytes() == _expected(values, src, dst, Residue.BALANCED)
    segment = x.ntt().realize().to_quotient_ring(src).realize()
    lifted = (segment + segment).lift_to_ring(dst)
    result = (lifted.ntt() * 3).realize()
    assert result.ring == dst and result.domain is Domain.NTT
    expected = [3 * ((2 * v + src.q // 2) % src.q - src.q // 2) for v in values]
    assert result.intt().tobytes() == _expected(expected, dst, dst, Residue.BALANCED)


@pytest.mark.parametrize(
    "src,q",
    [
        (RingSpec(8, (113,), dtypes.uint32), 17),
        (RingSpec(8, (17, 97), dtypes.uint32), 113),
        # The bound including the last digit is exactly q * 2**32.
        (RingSpec(8, (1494760049, 1944489473, 2131570321, 2105439569, 627088897), dtypes.uint32), 17),
        *((ring[:20], ring.moduli[-1]) for ring in (_ring(8, [31] * 21, dtype=dtypes.uint32), _ring(8, [63] * 21))),
    ],
    ids=["one-digit", "one-group", "exact-limit", "many-u32", "many-u64"],
)
def test_bconv_weighted_sum_delays_reduction_until_the_bound(src, q):
    radix = 1 << (8 * src.dtype.itemsize)
    prefixes = [prod(src.moduli[:i]) for i in range(len(src.moduli))]
    bounds = [(p - 1) * (w * radix**2 % q) for p, w in zip(src.moduli, prefixes)]
    rng = Random(7)
    columns = [[0, p - 1, p // 2, 1, *(rng.randrange(p) for _ in range(4))] for p in src.moduli]
    values = [sum(d * w for d, w in zip(digits, prefixes)) for digits in zip(*columns)]

    with patch.object(rns, "mont_reduce", wraps=rns.mont_reduce) as reduce:
        actual = eval_scalar(lambda *digits: rns._weighted_sum(list(digits), src, q), columns, src.dtype)
    assert actual == [v * radix % q for v in values]
    # Each REDC must consume the longest safe consecutive group, including the last partial group.
    if len(src.moduli) <= 2:
        assert reduce.call_count == 1
    else:
        assert reduce.call_count > 1
    start = 0
    for call in reduce.call_args_list:
        slots = sorted(n.arg.slot for n in call.args[0].toposort() if n.op is Op.PARAM)
        assert slots
        end = start + len(slots)
        assert slots == list(range(start + 1, end + 1))
        assert sum(bounds[start:end]) < q * radix
        if end < len(bounds):
            assert sum(bounds[start : end + 1]) >= q * radix
        start = end
    assert start == len(bounds)
