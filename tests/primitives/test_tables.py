"""Tests for sharing tables across rings."""

from math import prod

import numpy as np
import pytest

import ren
import ren.montgomery as mont
from ren.dtype import dtypes, to_np_dtype
from ren.engine.codegen import lower_calls
from ren.ir import Node
from ren.poly import Poly
from ren.ring import RingSpec
from ren import tables
from tests.utils import _ring, schedule_for


def _read_buf(table: Node) -> np.ndarray:
    return np.asarray(table.as_typed_buffer())


P0, P1, P2, P3, P4 = 17, 41, 73, 89, 97
N = 4


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("start", [0, 2])
def test_contiguous_table_views(dtype, start):
    # Use a fresh basis so the larger table is built first.
    ring = _ring(N, [19] * 5, dtype=dtype)
    child = tables.ring(ring[start : start + 3])
    full = tables.ring(ring)
    for attr in ("primes", "mont_radix32", "mont_r2", "n_inv", "mont_p_inv", "ntt_psis", "ntt_psis_inv"):
        root = getattr(full, attr)
        view = getattr(child, attr)
        assert view.dtype is dtype
        assert view.storage_base is root
        np.testing.assert_array_equal(_read_buf(view), _read_buf(root).reshape(5, -1)[start : start + 3].ravel())


def test_lower_calls_shares_ntt_tables_without_reordering_calls():
    ring = _ring(N, [23] * 5)
    small = ring[2:]
    x, y = (Poly.frombytes(bytes(r.nbytes), ring=r, device="c").realize() for r in (small, ring))
    first, second = lower_calls(schedule_for(x.ntt().node, y.ntt().node)).src

    view, root = tables.ring(small).ntt_psis, tables.ring(ring).ntt_psis
    assert view in first.inputs and root in second.inputs
    assert view.storage_base is root


def test_export_shares_tables_across_functions():
    ring = _ring(N, [29] * 5)
    child = ring[1:]
    small, large = (Poly.frombytes(bytes(r.nbytes), ring=r, device="python").realize() for r in (child, ring))
    ren.export({"small": (Poly.ntt, (small,)), "large": (Poly.ntt, (large,))}, name="ops")
    assert tables.ring(child).ntt_psis.storage_base is tables.ring(ring).ntt_psis


def test_forward_and_inverse_tables_share_independently():
    ring = RingSpec(N, (P0, P1, P2, P3, P4))
    full, child = tables.ring(ring), tables.ring(ring[1:])
    inverse = full.ntt_psis_inv
    assert child.ntt_psis_inv.storage_base is inverse
    assert child.ntt_psis.storage_base is not inverse.storage_base


def test_non_contiguous_independence():
    full = tables.ring(RingSpec(N, (P0, P1, P2, P3, P4))).primes
    subset = tables.ring(RingSpec(N, (P0, P2, P4))).primes
    assert subset.storage_base is not full
    np.testing.assert_array_equal(_read_buf(subset), [P0, P2, P4])


def test_rotation_factors_reuse_equivalent_offsets():
    ring = RingSpec(N, (P0, P1, P2, P3, P4))
    full, child = tables.ring(ring), tables.ring(ring[2:])
    root = full.rotation_factors(-1)
    view = child.rotation_factors(2 * N - 1)
    assert view is child.rotation_factors(-1)
    assert view.storage_base is root
    np.testing.assert_array_equal(_read_buf(view), _read_buf(root)[2 * N :])
    assert child.rotation_factors(1).storage_base is not root.storage_base


def test_views_do_not_cross_dtype():
    full = tables.ring(RingSpec(N, (P0, P1, P2, P3, P4), dtypes.uint64)).primes
    subset = tables.ring(RingSpec(N, (P0, P1, P2), dtypes.uint32)).primes
    assert subset.storage_base is not full
    assert subset.dtype is dtypes.uint32


def test_only_degree_independent_tables_share_across_degrees():
    small, large = (tables.ring(RingSpec(n, (P0, P4))) for n in (4, 8))
    assert small.mont_p_inv is large.mont_p_inv
    assert small.ntt_psis.size == 8
    assert large.ntt_psis.size == 16
    assert not np.array_equal(_read_buf(small.n_inv), _read_buf(large.n_inv))


def test_single_prime_base_change_reuses_montgomery_r2():
    src, dst = RingSpec(N, (P0,)), RingSpec(N, (P1, P2, P3))
    assert tables.base_change(src, dst).mi_r2_scaled is tables.ring(dst).mont_r2


def test_base_change_shares_destination_rows_for_the_same_source():
    src, dst = RingSpec(N, (P0, P1)), RingSpec(N, (P2, P3, P4))
    full = tables.base_change(src, dst)
    tail = tables.rescale(RingSpec(N, src.moduli + dst.moduli[1:]), dst[1:]).base_change
    assert full.inv_src is tail.inv_src
    for root, view in ((full.mi_r2_scaled, tail.mi_r2_scaled), (full.prod_r2_scaled, tail.prod_r2_scaled)):
        assert view.storage_base is root
        np.testing.assert_array_equal(_read_buf(view), _read_buf(root)[root.size // 3 :])

    reversed_src = tables.base_change(RingSpec(N, (P1, P0)), dst)
    np.testing.assert_array_equal(_read_buf(reversed_src.mi_r2_scaled).reshape(3, 2), _read_buf(full.mi_r2_scaled).reshape(3, 2)[:, ::-1])


@pytest.mark.parametrize("dtype,bits", [(dtypes.uint32, 31), (dtypes.uint64, 63)])
def test_base_change_r2_tables_match_exact_values(dtype, bits):
    primes = _ring(N, [bits] * 5, dtype=dtype).moduli
    src, dst = primes[:3], (primes[4], primes[3])
    bc = tables.base_change(RingSpec(N, src, dtype), RingSpec(N, dst, dtype))
    partial_products = [prod(p for j, p in enumerate(src) if i != j) for i in range(len(src))]
    shift = 2 * dtype.itemsize * 8
    expected_mi = [(partial << shift) % q for q in dst for partial in partial_products]
    expected_prod = [(prod(src) << shift) % q for q in dst]

    np.testing.assert_array_equal(_read_buf(bc.mi_r2_scaled), np.asarray(expected_mi, dtype=to_np_dtype(dtype)), strict=True)
    np.testing.assert_array_equal(_read_buf(bc.prod_r2_scaled), np.asarray(expected_prod, dtype=to_np_dtype(dtype)), strict=True)


def test_rescale_tables_non_quotient_metadata():
    src_ring = RingSpec(n=N, moduli=(P1, P2, P3, P4), dtype=dtypes.uint32)
    dst_ring = RingSpec(n=N, moduli=(P0, P1, P3), dtype=dtypes.uint32)

    rt = tables.rescale(src_ring, dst_ring)

    assert rt.removed_src_indices == (1, 3)
    assert rt.dst_src_indices == (None, 0, 2)

    added_prod = P0
    expected_removed = [mont.context(src_ring.dtype, modulus).encode(added_prod) for modulus in (P2, P4)]
    expected_dst = [mont.context(dst_ring.dtype, modulus).encode(added_prod) for modulus in dst_ring.moduli]
    np.testing.assert_array_equal(_read_buf(rt.added_prod_removed_mont), expected_removed)
    np.testing.assert_array_equal(_read_buf(rt.added_prod_dst_mont), expected_dst)


def test_rescale_tables_quotient_added_prod_is_one():
    src_ring = RingSpec(n=N, moduli=(P0, P1, P2, P3), dtype=dtypes.uint32)
    dst_ring = RingSpec(n=N, moduli=(P0, P1), dtype=dtypes.uint32)

    rt = tables.rescale(src_ring, dst_ring)

    one_removed = [mont.context(src_ring.dtype, modulus).encode(1) for modulus in (P2, P3)]
    one_dst = [mont.context(dst_ring.dtype, modulus).encode(1) for modulus in dst_ring.moduli]
    np.testing.assert_array_equal(_read_buf(rt.added_prod_removed_mont), one_removed)
    np.testing.assert_array_equal(_read_buf(rt.added_prod_dst_mont), one_dst)


def test_rescale_shares_rows_when_the_removed_primes_match():
    src = RingSpec(N, (P1, P2, P3, P4), dtypes.uint32)
    dst = RingSpec(N, (P0, P1, P3), dtypes.uint32)
    full, child = tables.rescale(src, dst), tables.rescale(src, dst[1:])
    root, view = full.inv_prod_mont, child.inv_prod_mont
    assert view.storage_base is root
    np.testing.assert_array_equal(_read_buf(view), _read_buf(root)[1:])


def test_conversion_table_view_with_63_bit_parent():
    ring = _ring(8, [63, 61, 40])
    parent = tables.ring(ring).mont_radix32
    child = tables.ring(ring[1:]).mont_radix32
    actual = _read_buf(child)
    np.testing.assert_array_equal(actual, [(1 << 96) % q for q in ring.moduli[1:]])
    np.testing.assert_array_equal(actual, _read_buf(parent)[1:])
    assert child.storage_base is parent
