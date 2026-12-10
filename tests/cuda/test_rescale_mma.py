from math import prod
from unittest.mock import patch

import numpy as np
import pytest

from ren.backends.cuda import api as cuda
from ren.backends.cuda.backend import _rescale_kernel
from ren.context import Context
from ren.dtype import dtypes
from ren.poly import Poly
from ren.ring import RingSpec
from tests.utils import _ring


def test_automatic_rescale_mma_selection():
    ring = _ring(65536, [60] * 31)
    with Context(RESCALE_MMA=-1):
        for d in (12, 27):
            assert _rescale_kernel("sm_120", ring[: d + 3], ring[:d]) == "ren_rescale_mma"
        for d in (11, 28):
            assert _rescale_kernel("sm_120", ring[: d + 3], ring[:d]) == "ren_rescale_quotient"
        assert _rescale_kernel("sm_90", ring[:18], ring[:15]) == "ren_rescale_quotient"
        assert _rescale_kernel("sm_120", ring[:16], ring[:15]) == "ren_rescale_quotient"


@pytest.mark.parametrize(
    "arch,dtype,removed,add_prime,expected",
    [
        ("sm_80", dtypes.uint64, 1, False, "ren_rescale_quotient"),
        ("sm_80", dtypes.uint64, 3, True, "ren_rescale_mixed"),
        ("sm_80", dtypes.uint32, 3, False, "ren_rescale_quotient"),
        ("sm_75", dtypes.uint64, 3, False, "ren_rescale_quotient"),
    ],
)
def test_forced_rescale_mma_fallback(arch, dtype, removed, add_prime, expected):
    ring = _ring(64, [29] * 8, dtype=dtype)
    source = ring[:-1]
    moduli = source.moduli[removed:] + ((ring.moduli[-1],) if add_prime else ())
    destination = RingSpec(ring.n, moduli, dtype)
    with Context(RESCALE_MMA=1):
        assert _rescale_kernel(arch, source, destination) == expected


@pytest.mark.requires_cuda
@pytest.mark.parametrize("n,d", [(8, 1), (32, 8), (256, 17)])
def test_rescale_mma_matches_scalar(cuda_device, n, d):
    driver = pytest.importorskip("cuda.bindings.driver")

    if int(cuda_device.arch.removeprefix("sm_")) < 80:
        pytest.skip("requires integer m16n8 MMA")
    ring = _ring(n, ([63, 40, 52, 61] * (d + 3))[: d + 3])
    removed = (0, len(ring.moduli) // 2, len(ring.moduli) - 1)
    destination = tuple(p for i, p in reversed(list(enumerate(ring.moduli))) if i not in removed)
    moduli = np.array(ring.moduli, dtype=np.uint64)[:, None]
    data = np.random.default_rng(42).integers(0, moduli, (len(moduli), n), dtype=np.uint64)
    data[:, 0] = 0
    data[:, 1:2] = moduli - 1

    # Prescribe the three CRT partials before the kernel rounds their ratio sum.
    # Check both sides of 0.5 and 2.5, including values that round to ties in FP64.
    product = prod(ring.moduli[i] for i in removed)
    for j, i in enumerate(removed):
        p = ring.moduli[i]
        delta = max(1, p >> 30)
        half = p // 2
        partials = [half - delta, half + delta, half, half + 1, half - delta, half + delta] if j == 0 else [0, 0, 0, 0, p - 1, p - 1]
        data[i, 2:8] = [t * (product // p) * (1 << 64) % p for t in partials]
    source = Poly.frombytes(data.tobytes(), ring=ring, device=cuda_device.device).realize()

    outputs = []
    for enabled, name in [(0, b"ren_rescale_quotient"), (1, b"ren_rescale_mma")]:
        with Context(RESCALE_MMA=enabled), patch.object(cuda, "launch_kernel", wraps=cuda.launch_kernel) as launch:
            outputs.append(source.rescale(destination).realize())
            launch.assert_called_once()
            status, symbol = driver.cuFuncGetName(launch.call_args.args[0])
            assert status == driver.CUresult.CUDA_SUCCESS and name in symbol

    assert outputs[0].tobytes() == outputs[1].tobytes()
