import pytest

from ren.dtype import dtypes
from ren.engine.pattern import rewrite
from ren.engine.rules import algebraic
from ren.ir import Node, Op, spec
from ren.ir.node import ParamArg
from ren.kernel import KernelInfo
from ren.ring import RingSpec
from tests.utils import eval_scalar, render_cuda


def test_fp64_division_rounds_once_before_truncation():
    numerators = [49, 7, (1 << 53) + 3, (1 << 63) + 1025]
    divisors = [49, 2, 4, 1]
    # 49 * (1.0 / 49) is just below 1. The larger integers round during the cast to binary64.
    result = eval_scalar(lambda a, b: (a.cast(dtypes.float64) / b.cast(dtypes.float64)).cast(dtypes.uint64), [numerators, divisors], dtypes.uint64)
    assert result == [1, 3, (1 << 51) + 1, (1 << 63) + 2048]


def test_fp64_algebraic_rewrite_preserves_rounding_and_nan_comparison():
    fp64 = dtypes.float64
    idx = Node(Op.GIDX, dtypes.index)
    x = Node(Op.PARAM, fp64, arg=ParamArg(0, 1, "python")).index(idx).load()
    one = Node.const(1.0, fp64)
    ordered = rewrite((x + one) + one, algebraic)
    # Each unit increment at 2**53 rounds away. Reassociating to x + 2 changes the result.
    assert ordered.substitute({x: Node.const(1 << 53, fp64)}).const_val == 1 << 53
    comparison = rewrite(x.eq(x), algebraic)
    assert comparison.substitute({x: Node.const(float("nan"), fp64)}).const_val == 0


def test_cuda_renders_fp64_division_and_fractional_literal():
    idx = Node(Op.GIDX, dtypes.index)
    dst, src = [Node(Op.PARAM, dtypes.uint32, arg=ParamArg(slot, 2, "cuda:0")) for slot in (0, 1)]
    quotient = src.index(idx).load().cast(dtypes.float64) / Node.const(3, dtypes.float64)
    value = (quotient >= Node.const(0.5, dtypes.float64)).cast(dtypes.uint32)
    kernel = Node(Op.SINK, src=(dst.index(idx).store(value),), arg=KernelInfo("cuda:0", RingSpec(2, (5,))))
    source = render_cuda(kernel)
    assert "double" in source and (" / " in source or "__ddiv_rn(" in source)
    assert "0.5" in source or "0x1.0000000000000p-1" in source


@pytest.mark.parametrize(("op", "dtype"), [(Op.FDIV, dtypes.uint64), (Op.IDIV, dtypes.float64)])
def test_division_requires_matching_numeric_domain(op, dtype):
    args = tuple(Node.const(i, dtype) for i in (7, 2))
    with pytest.raises(ValueError, match=op.name):
        spec.validate((Node(op, dtype, src=args),), spec.scalar)
