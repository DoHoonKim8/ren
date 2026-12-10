from math import prod

import numpy as np
import pytest

from ren.allocator import BufferSpec
from ren.backends.cuda.backend import _bconv_kernel
from ren.buffer import Buffer
from ren.ckks.utils import get_next_prime
from ren.context import Context
from ren.dtype import dtypes
from ren.ir import Node, Op
from ren.ir.node import ParamArg, ToRingArg
from ren.kernel import KernelInfo
from ren.ring import Residue, RingSpec
from tests.utils import _ring


def test_automatic_bconv_selection():
    ring = _ring(65536, [60] * 19)
    dst = ring[4:]
    with Context(BCONV_MMA=-1):
        assert _bconv_kernel("sm_120", ring[:3], dst) == "ren_base_change_shoup"
        assert _bconv_kernel("sm_120", ring[:3], _ring(65536, [63] * 16)) == "ren_base_change_mma_tiled"
        assert _bconv_kernel("sm_90", ring[:3], dst) == "ren_base_change_coeff"
        assert _bconv_kernel("sm_120", ring[:4], dst) == "ren_base_change_coeff"
        assert _bconv_kernel("sm_120", ring[:3], dst[:2]) == "ren_base_change_coeff"
        u32 = _ring(65536, [30] * 60, dtype=dtypes.uint32)
        assert _bconv_kernel("sm_120", u32[17:29], u32[:59]) == "ren_base_change_mma_u32"
        assert _bconv_kernel("sm_120", u32[12:59], u32[:59]) == "ren_base_change_mma_u32"
        assert _bconv_kernel("sm_90", u32[17:29], u32[:59]) == "ren_base_change_coeff"
        assert _bconv_kernel("sm_120", u32[17:29], u32[:16]) == "ren_base_change_coeff"


@pytest.mark.requires_cuda
@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("mode", [Residue.BALANCED, Residue.NONNEGATIVE])
@pytest.mark.parametrize("n,k,layout", [(8, 1, "tiny"), (256, 2, "tiles"), (64, 3, "prefix"), (256, 21, "mixed")])
def test_bconv_mma_matches_scalar_limbs(cuda_device, dtype, mode, n, k, layout):
    if int(cuda_device.arch.removeprefix("sm_")) < 80:
        pytest.skip("requires integer m16n8k16 MMA")
    bits = 31 if dtype is dtypes.uint32 else 63
    ring = _ring(n, [bits] * (k + (13 if layout == "tiles" else 3)), dtype=dtype)
    source = ring[:k]
    if layout == "tiny":
        destination = RingSpec(n, (17, 97), dtype)
    elif layout == "prefix":
        destination = ring
    elif layout == "tiles":
        destination = RingSpec(n, (ring.moduli[-1], *ring.moduli[:-1]), dtype)
    else:
        destination = RingSpec(n, (ring.moduli[-1], ring.moduli[0], ring.moduli[-2]), dtype)
    _compare_scalar(cuda_device, source, destination, mode, enabled=1, expected_kernel="ren_base_change_mma")


@pytest.mark.requires_cuda
@pytest.mark.parametrize("mode", [Residue.BALANCED, Residue.NONNEGATIVE])
@pytest.mark.parametrize("k,shared_start", [(8, 0), (11, 5), (12, 47), (23, -1), (47, 12)])
def test_u32_bconv_tiles_match_scalar(cuda_device, mode, k, shared_start):
    if int(cuda_device.arch.removeprefix("sm_")) < 80:
        pytest.skip("requires integer m16n8 MMA")
    n = 256
    ring = _ring(n, ([31, 24, 29, 30] * 15)[:59], dtype=dtypes.uint32)
    # Insert the source at the beginning, middle or end of the destination.
    # Reversing it exercises the path for noncontiguous or reordered limbs.
    if shared_start >= 0:
        source = ring[shared_start : shared_start + k]
    else:
        source = RingSpec(n, tuple(reversed(ring.moduli[:k])), ring.dtype)
    _compare_scalar(cuda_device, source, ring, mode, enabled=1, expected_kernel="ren_base_change_mma_u32")


@pytest.mark.requires_cuda
@pytest.mark.parametrize("mode", [Residue.BALANCED, Residue.NONNEGATIVE])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_shoup_matches_scalar_limbs(cuda_device, mode, k):
    if cuda_device.arch != "sm_120":
        pytest.skip("automatic Shoup dispatch is tuned for SM120")
    # Mix source/destination widths, including source partials several orders
    # of magnitude above a destination prime. Exercise copies in arbitrary order.
    ring = _ring(65536, [62, 40, 50, *([60] * 16)])
    source = ring[:k]
    # Include a modulus just above a power of two and one far enough away
    # to require the general conditional-subtraction reduction.
    extra = (get_next_prime(1 << 50, 2 * ring.n), get_next_prime(3 << 49, 2 * ring.n))
    destination = RingSpec(ring.n, (*extra, *reversed(source.moduli[1:]), *ring.moduli[5:]), ring.dtype)
    _compare_scalar(cuda_device, source, destination, mode, enabled=-1, expected_kernel="ren_base_change_shoup")


def _compare_scalar(cuda_device, source, destination, mode, enabled, expected_kernel):
    driver = pytest.importorskip("cuda.bindings.driver")
    dtype, n, k = source.dtype, source.n, len(source.moduli)
    dev = cuda_device.device
    params = [Node(Op.PARAM, dtype, arg=ParamArg(i, r.storage_size, dev)) for i, r in enumerate((source, destination))]
    convert = Node(Op.TO_RING, dtype, (params[0],), ToRingArg(destination, mode))
    ast = Node(Op.SINK, dtypes.void, (params[1].store(convert),), KernelInfo(dev, source))
    bufs = [Buffer(BufferSpec(dtype, r.storage_size, dev)).allocate() for r in (source, destination)]
    np_dtype = np.uint32 if dtype is dtypes.uint32 else np.uint64
    moduli = np.array(source.moduli, dtype=np_dtype)[:, None]
    data = np.random.default_rng(42).integers(0, moduli, (k, n), dtype=np_dtype)
    data[:, 0] = 0
    data[:, 1:2] = moduli - 1
    # Set CRT partials on both sides of the balanced and nonnegative rounding
    # boundaries. Their ratios differ in FP64 but can round together in FP32.
    radix = 1 << (8 * dtype.itemsize)
    modulus_product = prod(source.moduli)
    for i, p in enumerate(source.moduli):
        delta = max(1, p >> 30)
        half = p // 2
        partials = [half - delta, half + delta, p - delta, delta] if i == 0 else [0, 0, 0, 0]
        partials.extend((p - 1, p - delta))
        if n >= 16:
            # FP64 itself can round a term onto the discontinuity.
            partials.extend((half - 1, half, half + 1, p - 1) if i == 0 else (0, 0, 0, 0))
            if k >= 8:
                # Approach the upper end of the ratio sum from both sides of
                # the balanced rounding boundary after many FP32 additions.
                partials.extend((half - delta, half + delta) if i == 0 else (p - 1, p - 1))
        data[i, 2 : 2 + len(partials)] = [t * (modulus_product // p) * radix % p for t in partials]
    bufs[0].copyin(memoryview(data).cast("B"))

    results = []
    for setting in (0, enabled):
        with Context(BCONV_MMA=setting):
            program = cuda_device.make_kernel(ast)
            status, symbol = driver.cuFuncGetName(program.specs[0].func)
            assert status == driver.CUresult.CUDA_SUCCESS and (expected_kernel.encode() in symbol) == bool(setting)
            # A missing write in the second kernel must not inherit a correct scalar limb.
            bufs[1].copyin(memoryview(bytes([255]) * destination.nbytes))
            program(bufs)
            cuda_device.synchronize()
            results.append(bytes(bufs[1].as_buffer()))
    assert results[1] == results[0]
