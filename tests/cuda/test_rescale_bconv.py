"""CUDA fusion of coefficient-wise rescale and its basis-change consumers."""

import pytest

from ren import jit
from ren.context import Context
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls
from ren.ir import Node, Op
from ren.poly import Poly
from ren.ring import Residue
from tests.cuda.program_signature import assert_matches_signature
from tests.utils import _ring, schedule_for


_FULL = ((0, 5),)
_SPLIT = ((1, 5), (0, 1))  # Consumers need not be scheduled in limb order.
_FOUR = ((0, 1), (1, 2), (2, 3), (3, 5))


def _lift(mid, dst, segments, residue=Residue.BALANCED):
    return tuple(mid.to_quotient_ring(mid.ring[a:b]).lift_to_ring(dst, residue=residue) for a, b in segments)


def _schedule(segments, *, dtype=dtypes.uint32, device="cuda:0", extra=None):
    dst = _ring(16, [30] * 8, dtype=dtype)
    src = dst[:6]
    x = Poly(Node.new_buffer(device, src.storage_size, dtype), src)
    mid = x.rescale(dst[:5].moduli)
    outputs = list(_lift(mid, dst, segments))
    if extra == "interleaved":
        outputs.insert(1, x.ntt())
    elif extra == "exposed":
        outputs.append(mid)
    elif extra == "reader":
        outputs.append(mid.ntt())
    return schedule_for(*(p.node for p in outputs))


def _lower(linear, mode):
    with Context(DEV="cuda::sm_120", RESCALE_BCONV=mode):
        return lower_calls(linear).src


@pytest.mark.parametrize("segments,mode", [(_FULL, 1), (_SPLIT, 2), (_FOUR, 2)])
def test_rescale_bconv_modes_and_signature(segments, mode):
    linear = _schedule(segments)
    producer, *consumers = linear.src
    tmp, source = producer.inputs
    assert tmp.op is Op.ALLOC
    baseline = _lower(linear, 0)
    assert len(baseline) == len(segments) + 1
    assert _lower(linear, 3 ^ mode) == baseline
    (call,) = _lower(linear, mode)
    assert _lower(linear, 3) == (call,)
    assert call.body.op is Op.PROGRAM and call.body.src[0].arg.name.startswith("ren_fused_rescale_bconv")
    assert tuple(call.body.arg.outs) == tuple(range(len(segments)))
    assert set(call.inputs[: len(segments)]) == {c.inputs[0] for c in consumers}
    assert source in call.inputs and tmp not in {n.storage_base for n in call.inputs}
    assert_matches_signature(call)


def test_rescale_bconv_across_unrelated_call():
    linear = _schedule(_SPLIT, extra="interleaved")
    _, first, other, last = linear.src
    assert other.body.arg.name == "ren_kernel_ntt"
    fused, *rest = _lower(linear, 2)
    assert set(fused.inputs[:2]) == {first.inputs[0], last.inputs[0]}
    assert tuple(rest) == _lower(linear.replace(src=(other,)), 0)
    assert_matches_signature(fused)


def test_rescale_bconv_preserves_read_before_overwrite():
    linear = _schedule(_SPLIT, extra="interleaved")
    producer, first, other, last = linear.src
    # An intervening read through a view must still see the old destination.
    dst, src = other.inputs
    read = other.body.call(dst, last.inputs[0].view(src.size, 0))
    linear = Node.linear(producer, first, read, last)
    assert _lower(linear, 3) == _lower(linear, 0)


@pytest.mark.parametrize("expose", [False, True])
def test_rescale_bconv_mixed_jit_capture(expose):
    dst = _ring(16, [30] * 8, dtype=dtypes.uint32)
    src = dst[:6]
    x = Poly(Node.new_buffer("cuda:0", src.storage_size, src.dtype).as_extern(0), src)

    @jit
    def compute(x):
        mid = x.rescale(dst[2:7].moduli)
        ys = _lift(mid, dst, _SPLIT, Residue.NONNEGATIVE)
        return (mid, *ys) if expose else ys

    linear, _, _ = compute.capture((x,), {}, 1)
    if expose:
        assert linear.src[0].inputs[0].op is Op.PARAM
        assert _lower(linear, 3) == _lower(linear, 0)
    else:
        (call,) = _lower(linear, 3)
        assert all(n.op is Op.PARAM for n in call.inputs[:3])
        assert_matches_signature(call)


@pytest.mark.parametrize(
    "segments,options",
    [
        (_FULL, {"extra": "exposed"}),
        (_SPLIT, {"extra": "reader"}),
        (_FULL, {"dtype": dtypes.uint64}),
        (_FULL, {"device": "python"}),
        (((0, 4),), {}),
        (((0, 2), (3, 5)), {}),
        (((0, 3), (2, 5)), {}),
        (tuple((i, i + 1) for i in range(5)), {}),
    ],
    ids=["exposed", "extra-reader", "uint64", "python", "partial", "gap", "overlap", "too-many"],
)
def test_rescale_bconv_fallbacks(segments, options):
    linear = _schedule(segments, **options)
    assert _lower(linear, 3) == _lower(linear, 0)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("segments,src_limbs,offset", [(_FULL, 6, 0), (_SPLIT, 6, 2), (_FOUR, 7, 0)], ids=["single-drop", "mixed", "multi-drop"])
@pytest.mark.parametrize("residue", list(Residue))
def test_rescale_bconv_gpu_replay(segments, src_limbs, offset, residue):
    dst = _ring(512, [30] * 8, dtype=dtypes.uint32)
    target = dst[offset : offset + 5]

    def compute(x):
        return _lift(x.rescale(target.moduli), dst, segments, residue)

    baseline, fused = jit(compute), jit(compute)
    for _ in range(2):
        x = Poly.uniform(dst[:src_limbs], device="cuda:0").realize()
        with Context(RESCALE_BCONV=0):
            expected = tuple(y.tobytes() for y in baseline(x))
        with Context(RESCALE_BCONV=3):
            assert tuple(y.tobytes() for y in fused(x)) == expected
    (plan,) = fused._plans.values()
    (call,) = plan.linear.src
    assert call.body.src[0].arg.name.startswith("ren_fused_rescale_bconv")
