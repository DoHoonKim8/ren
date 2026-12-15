import shutil

import pytest

from ren.backends.c.compiler import CCompiler
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Op
from ren.ir.node import Node
from ren.poly import Poly

from tests.utils import eval_scalar, mixed_prime_ring, rand_int_arr

pytestmark = pytest.mark.skipif(shutil.which(CCompiler().args[0]) is None, reason="requires a C compiler")


def test_disabled_cache_leaves_cache_dir_untouched(tmp_path):
    cache_dir = tmp_path / "cache"
    with Context(CCACHE=0, CACHE_DIR=str(cache_dir)):
        lib = CCompiler().compile("int add(int a, int b) { return a + b; }")
        assert lib.add(2, 3) == 5
    assert not cache_dir.exists()


def _bitreverse(x: Node, bits: int) -> Node:
    return Node(Op.BITREVERSE, dtypes.index, (x.cast(dtypes.index),), bits).cast(x.dtype)


@pytest.mark.parametrize(
    "dtype, build, expected",
    [
        (dtypes.uint32, lambda x, y: (x < y).where(x * y + x, x - y), lambda x, y: x * y + x if x < y else x - y),
        (dtypes.uint64, lambda x, y: (x < y).where(x * y + x, x - y), lambda x, y: x * y + x if x < y else x - y),
        (dtypes.uint64, lambda x, y: ((x.cast(dtypes.uint128) * y.cast(dtypes.uint128)) >> 64).cast(dtypes.uint64), lambda x, y: (x * y) >> 64),
        (dtypes.uint64, lambda x, y: _bitreverse(x, 10) + y, lambda x, y: (int(f"{x:064b}"[::-1], 2) >> 54) + y),
        (dtypes.uint32, lambda _, y: y + y, lambda _, y: 2 * y),
    ],
    ids=["select-uint32", "select-uint64", "uint128-product", "bitreverse", "sparse-slots"],
)
def test_scalar_kernel(dtype, build, expected):
    bits = dtype.itemsize * 8
    edges = [0, 1, (1 << bits) - 1]
    a = edges + rand_int_arr(size=61, bound=1 << bits)
    b = edges[::-1] + rand_int_arr(size=61, bound=1 << bits)
    with Device.scope("c"):
        out = eval_scalar(build, [a, b], dtype)
    assert out == [expected(x, y) & ((1 << bits) - 1) for x, y in zip(a, b)]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_signed_rns_round_trip(dtype):
    ring = mixed_prime_ring(4, dtype)
    coeffs = [0, -1, 1 << 32, -(1 << 100)]
    assert Poly(coeffs, ring, device="c").to_centered_list() == coeffs


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_poly_sum(dtype):
    ring = mixed_prime_ring(16, dtype)
    a, b = rand_int_arr(size=16, bound=1 << 20), rand_int_arr(size=16, bound=1 << 20)
    total = Poly(a, ring, device="python").to("c") + Poly(b, ring, device="python").to("c")
    assert total.to("python").tolist() == [(x + y) % ring.q for x, y in zip(a, b)]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_from_rns(dtype):
    ring = mixed_prime_ring(4, dtype)[:3]
    half = ring.q // 2
    coeffs = [-half, -1, 0, half]
    poly = Poly(coeffs, ring, device="python").realize().to("c")
    assert poly.to_centered_list() == coeffs
