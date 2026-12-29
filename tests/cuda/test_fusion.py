"""Graph safety and byte-exact CUDA replay for the optional Blackwell schedules."""

from dataclasses import replace

import pytest

from ren import jit
from ren.backends.cuda.fusion import fuse_permutations, fuse_transform_views
from ren.backends.cuda.rescale_bconv import fuse_rescale_bconv
from ren.backends.cuda.rescale_fusion import fuse_rescales
from ren.context import Context
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls
from ren.ir import Node, Op
from ren.poly import Poly
from ren.ring import Residue
from tests.cuda.program_signature import assert_matches_signature
from tests.utils import _ring, schedule_for


def _inputs(ring):
    return [Poly(Node.new_buffer("cuda:0", ring.storage_size, ring.dtype), ring) for _ in range(3)]


def _two_dots(x, y, z):
    a, b, c = x.ntt(), y.ntt(), z.ntt()
    dst = x.ring[:2].moduli
    return (a * b + a * c).intt().rescale(dst), (c * b + a * c).intt().rescale(dst)


def _scatter(x, y, z):
    a, b = x.ntt(), y.ntt()
    return ((a * b).automorphism(3) * a,)


def _views(x, y, z):
    m = x + y
    return m.to_quotient_ring(x.ring[:2]).ntt() * 3, m.ntt() * 5


def _chain(x, y, z):
    v = (x * -17 + y).rescale(x.ring[:-1].moduli)
    t = v + z.to_quotient_ring(v.ring)
    return (t.rescale(x.ring[:2].moduli).ntt(),)


def _lower(linear, mode=1, arch="sm_120"):
    with Context(DEV=f"cuda::{arch}", CUDA_FUSION=mode, RESCALE_BCONV=0):
        return lower_calls(linear)


def _names(linear):
    return [c.body.src[0].arg.name for c in linear.src if c.body.op is Op.PROGRAM]


def test_three_forward_rows_two_inverse_rows():
    ring = _ring(65536, [31, 30, 29], dtype=dtypes.uint32)
    linear = schedule_for(*(p.node for p in _two_dots(*_inputs(ring))))
    lowered = _lower(linear)
    assert _names(lowered).count("ren_fused_ntt_dot_intt") == 1
    assert len(lowered.src) == len(_lower(linear, 0).src) - 5
    dot = lowered.src[3]
    assert dot.body.arg.local_size == (64, 2)
    assert dot.body.arg.shared_mem == 6 * 512 * 4
    for c in lowered.src:
        assert_matches_signature(c)
    assert _lower(linear, 1, "sm_89") == _lower(linear, 0, "sm_89")


@pytest.mark.parametrize("n,dtype", [(1024, dtypes.uint32), (65536, dtypes.uint64)])
def test_unmatched_transform_schedule(n, dtype):
    ring = _ring(n, [30] * 3, dtype=dtype)
    linear = schedule_for(*(p.node for p in _two_dots(*_inputs(ring))))
    assert _lower(linear) == _lower(linear, 0)
    if dtype == dtypes.uint64:
        scatter = schedule_for(*(p.node for p in _scatter(*_inputs(ring))))
        assert _lower(scatter) == _lower(scatter, 0)


def test_ntt_output_that_escapes_is_not_replaced():
    ring = _ring(65536, [30] * 3, dtype=dtypes.uint32)
    x, y, _ = _inputs(ring)
    a, b = x.ntt(), y.ntt()
    linear = schedule_for(a.node, b.node, (a * b).node)
    assert _lower(linear) == _lower(linear, 0)


def test_transform_reuse_requires_single_writer_and_matching_moduli():
    ring = _ring(512, [30] * 4, dtype=dtypes.uint32)
    linear = schedule_for(*(p.node for p in _views(*_inputs(ring))))
    add, short, use, long, other = linear.src
    shared = fuse_transform_views(linear)
    assert len(shared.src) == 4
    assert shared.src[1] is long
    assert shared.src[2].inputs[1].buffer_view == (long.inputs[0], 0)
    overwritten = Node.linear(add, short, use, add, long, other)
    assert fuse_transform_views(overwritten) is overwritten
    # Same input address with a different assignment of moduli is not a common prefix.
    wrong = short.body.replace(arg=replace(short.body.arg, ring=ring[1:3])).call(*short.inputs)
    mismatched = Node.linear(add, wrong, use, long, other)
    assert fuse_transform_views(mismatched) is mismatched


def test_scatter_cannot_overwrite_a_live_destination():
    ring = _ring(512, [30] * 3, dtype=dtypes.uint32)
    linear = schedule_for(*(p.node for p in _scatter(*_inputs(ring))))
    a, b, mul, scatter, use = linear.src
    assert len(fuse_permutations(linear).src) == 4
    prior = Node.linear(a, b, mul, use, scatter)
    assert fuse_permutations(prior) is prior


def test_rescale_does_not_move_a_read_across_a_write():
    ring = _ring(512, [30] * 4, dtype=dtypes.uint32)
    x, y, z = _inputs(ring)
    out = (x + y).rescale(ring[:2].moduli).ntt()
    linear = schedule_for(out.node)
    add, scale, ntt = linear.src
    assert len(fuse_rescales(linear).src) == 2
    intervening = add.body.call(add.inputs[1], z.node.base, add.inputs[2])
    overwritten = Node.linear(add, intervening, scale, ntt)
    assert fuse_rescales(overwritten) is overwritten


def test_rescale_shape_selection():
    ring = _ring(512, [30] * 5, dtype=dtypes.uint32)
    x, _, _ = _inputs(ring)
    mid = x.rescale(ring[:4].moduli)
    linear = schedule_for(*(mid.to_quotient_ring(ring[a:b]).lift_to_ring(ring).node for a, b in [(1, 4), (0, 1)]))
    assert fuse_rescale_bconv(linear, 3, select=lambda shape: False) is linear
    result = fuse_rescale_bconv(linear, 3, select=lambda shape: shape == "5-4-1x5+3x5", specialize=True)
    (call,) = result.src
    assert_matches_signature(call)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("removed", [1, 12])
@pytest.mark.parametrize("residue", list(Residue))
def test_specialized_rescale_digits(cuda_device, removed, residue):
    if cuda_device.arch != "sm_120":
        pytest.skip("Blackwell schedule")
    # Large removed primes require multiple bounded accumulations before reduction.
    ring = _ring(512, [25, 29, 30, 31] + [31] * removed, dtype=dtypes.uint32)

    def compute(x):
        y = x.rescale(ring[:4].moduli)
        return tuple(y.to_quotient_ring(part).lift_to_ring(ring, residue=residue) for part in (ring[1:4], ring[:1]))

    baseline, fused = jit(compute), jit(compute)
    for _ in range(3):
        x = Poly.uniform(ring, device="cuda:0").realize()
        with Context(CUDA_FUSION=0, RESCALE_BCONV=0):
            expected = tuple(y.tobytes() for y in baseline(x))
        with Context(CUDA_FUSION=1, RESCALE_BCONV=0):
            assert tuple(y.tobytes() for y in fused(x)) == expected
    (plan,) = fused._plans.values()
    assert _names(plan.linear) == ["ren_fused_rescale_bconv"]


@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "compute,name",
    [
        (_two_dots, "ren_fused_ntt_dot_intt"),
        (_scatter, "ren_fused_ntt_dot"),
        (_views, None),
        (_chain, "ren_fused_rescale"),
    ],
)
@pytest.mark.parametrize("mode", [1, 2])
def test_fusion_replay(cuda_device, compute, name, mode):
    if cuda_device.arch != "sm_120":
        pytest.skip("Blackwell schedule")
    ring = _ring(65536, [30, 31, 29, 30, 31], dtype=dtypes.uint32)
    reference, candidate = jit(compute), jit(compute)
    for _ in range(3):
        inputs = [Poly.uniform(ring, device="cuda:0").realize() for _ in range(3)]
        with Context(CUDA_FUSION=0, RESCALE_BCONV=0):
            expected = tuple(y.tobytes() for y in reference(*inputs))
        with Context(CUDA_FUSION=mode, RESCALE_BCONV=0):
            assert tuple(y.tobytes() for y in candidate(*inputs)) == expected
    (base,) = reference._plans.values()
    (plan,) = candidate._plans.values()
    assert plan.runner is not None and len(plan.linear.src) < len(base.linear.src)
    if name:
        assert name in _names(plan.linear)
