import numpy as np
import pytest

pytest.importorskip("cuda.bindings")

from ren.backends.cuda.backend import CUDABackend, CUDAProgram
from ren.backends.cuda.kernels import load_kernel
from ren.buffer import Buffer
from ren.context import Context
from ren.dtype import dtypes
from ren.engine.compile import compile_linear
from ren.engine.realize import call_args, link_linear, resolve_buffer
from ren.poly import Poly
from ren.ir import Op
from ren.ir.node import KernelInfo, Node, ParamArg
from ren.ring import Domain, RingSpec
from tests.utils import _ring, cuda_function


@pytest.mark.requires_cuda
@pytest.mark.parametrize(
    "n,moduli,dtype,lazy",
    [
        (65536, (2147352577,), dtypes.uint32, False),
        (65536, (2013265921, 2147352577, 469762049), dtypes.uint32, False),
        (65536, (469762049, 2147352577, 2013265921), dtypes.uint32, False),
        (32768, (2147352577,), dtypes.uint32, False),
        (65536, (2147352577,), dtypes.uint64, False),
        (65536, _ring(65536, [40, 60, 63, 63]).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [40, 60, 63, 60, 63]).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [40, 60, 63, 60, 63]).moduli[::-1], dtypes.uint64, False),
        (65536, _ring(65536, [63] * 5).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [40, 60, 63] * 2).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [63] * 7).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [40, 60, 63, 40, 60, 63, 60, 63]).moduli, dtypes.uint64, False),
        (32768, _ring(32768, [63] * 5).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [29] * 5, dtype=dtypes.uint32).moduli, dtypes.uint32, True),
        (65536, _ring(65536, [30], dtype=dtypes.uint32).moduli, dtypes.uint32, True),
        (65536, _ring(65536, [29, 30, 30], dtype=dtypes.uint32).moduli, dtypes.uint32, True),
        (65536, _ring(65536, [61] * 4).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [61] * 5).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [40, 60, 61] * 2).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [61] * 7).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [40, 60, 61, 40, 60, 61, 60, 61]).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [62] * 5).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [61, 61, 62, 61, 61]).moduli, dtypes.uint64, True),
        (65536, _ring(65536, [63, 61, 61, 61, 61]).moduli, dtypes.uint64, False),
        (65536, _ring(65536, [61, 61, 61, 61, 63]).moduli, dtypes.uint64, False),
        (32768, _ring(32768, [61] * 5).moduli, dtypes.uint64, False),
    ],
)
@pytest.mark.parametrize("pattern", ["zero", "one", "max", "alternating", "impulse", "random"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("mode", ["default", "generated"])
def test_ntt_matches_merge_and_roundtrip(cuda_device: CUDABackend, n, moduli, dtype, lazy, pattern, inverse, mode):
    """Exercise raw kernels so IR cannot cancel the forward/inverse pair."""
    backend = cuda_device
    ring = RingSpec(n, moduli, dtype=dtype)
    source = load_kernel("ntt.cu")
    coeff_type = "unsigned int" if dtype is dtypes.uint32 else "unsigned long long"
    direction = "inverse" if inverse else "forward"
    merge = cuda_function(backend, source, f"ren_ntt_{direction}_merge<{coeff_type}>")
    slot = Node(Op.PARAM, dtype, arg=ParamArg(0, ring.storage_size, backend.device))
    output = Node(Op.PARAM, dtype, arg=ParamArg(1, ring.storage_size, backend.device))

    def phases(op, implementation=mode):
        body = Node.sink(output.store(Node(op, dtype, (slot,)))).replace(arg=KernelInfo(backend.device, ring))
        with Context(CUDA_NTT=implementation):
            calls = link_linear(compile_linear(Node.linear(body.call(slot, output)))).src
        return [(backend.runtime(call.body), call) for call in calls]

    launches = phases(Op.INTT if inverse else Op.NTT)
    recovery = phases(Op.NTT if inverse else Op.INTT)
    (phase0, _), (phase1, _) = launches
    generated = mode == "generated" and n == 65536
    use_radix8 = generated or (backend.arch == "sm_120" and n == 65536 and (dtype is dtypes.uint32 or len(moduli) >= 5))
    assert (int(phase0.func) != int(merge)) == use_radix8
    assert (int(phase1.func) != int(merge)) == use_radix8
    if use_radix8:
        if not generated:
            assert lazy == all(q < 1 << (8 * dtype.itemsize - 2) for q in moduli)
        for i, (_, call) in enumerate(launches):
            name = f"ren_ntt_{direction}_radix8_phase{i}"
            if not generated:
                name += f"<{coeff_type},{str(lazy).lower()}>"
            assert call.body.src[0].arg.name == name
        large, small = (phase1, phase0) if inverse else (phase0, phase1)
        grid, threads = (32, 256) if dtype is dtypes.uint32 else (64, 128)
        assert large.grid == (grid, 1, len(moduli)) and large.block == ((threads, 1, 1) if generated else (threads, 1))
        assert small.grid == (1, 128, len(moduli)) and small.block == ((64, 1, 1) if generated else (64, 1))
        assert (large.shared_mem, small.shared_mem) == ((0, 0) if generated else (8192, 512 * dtype.itemsize))
    baseline = phases(Op.INTT if inverse else Op.NTT, "merge")
    assert all(int(launch.func) == int(merge) for launch, _ in baseline)
    bufs = [Buffer(backend.device, ring.nbytes).allocate() for _ in range(4)]
    np_dtype = np.uint32 if dtype is dtypes.uint32 else np.uint64
    q = np.array(moduli, dtype=np_dtype)[:, None]
    data = np.zeros((len(moduli), n), dtype=np_dtype)
    if pattern == "one":
        data.fill(1)
    elif pattern == "max":
        data[:] = q - 1
    elif pattern == "alternating":
        data[:, 1::2] = q - 1
    elif pattern == "impulse":
        data[:, [0, 1, n // 2, n - 1]] = q - 1
    elif pattern == "random":
        data = np.random.default_rng(3000).integers(0, q, size=data.shape, dtype=np_dtype)
    bufs[0].copyin(memoryview(data).cast("B"))
    backend.synchronize()

    def run(phase: tuple[CUDAProgram, Node], src: int, dst: int, *, separate=False) -> None:
        launch, call = phase
        if separate:
            call = call.body.call(slot, output, *call.inputs[2:])
        launch(call_args(call, lambda arg: resolve_buffer(arg, (bufs[src], bufs[dst]))))

    def read(index: int):
        backend.synchronize()
        return np.frombuffer(bufs[index].as_buffer(), dtype=np_dtype).copy()

    run(baseline[0], 0, 1)
    intermediate = read(1)
    run(baseline[1], 1, 2, separate=True)
    expected = read(2)
    run(launches[0], 0, 3)
    np.testing.assert_array_equal(read(3), intermediate)
    assert np.all(intermediate.reshape(len(moduli), n) < q)
    np.testing.assert_array_equal(read(0), data.ravel())
    if not generated:
        run(launches[1], 3, 1, separate=True)
        np.testing.assert_array_equal(read(1), expected)
        np.testing.assert_array_equal(read(3), intermediate)
    # Keep both external bindings distinct. Phase 1 must select the phase 0 output itself.
    run(launches[1], 0, 3)
    np.testing.assert_array_equal(read(3), expected)
    np.testing.assert_array_equal(read(0), data.ravel())
    if not generated:
        bufs[1].copyin(memoryview(data).cast("B"))
        backend.synchronize()
        run(launches[0], 1, 1)
        np.testing.assert_array_equal(read(1), intermediate)
        run(launches[1], 1, 1)
        np.testing.assert_array_equal(read(1), expected)
    assert np.all(expected.reshape(len(moduli), n) < q)
    run(recovery[0], 3, 1)
    run(recovery[1], 3, 1)
    np.testing.assert_array_equal(read(1), data.ravel())


@pytest.mark.requires_cuda
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("dtype,bits", [(dtypes.uint32, [29]), (dtypes.uint32, [30, 31]), (dtypes.uint64, [62]), (dtypes.uint64, [60, 63])])
def test_ntt_canonical_inputs_match_c(cuda_device: CUDABackend, dtype, bits, inverse):
    ring = _ring(65536, bits, dtype=dtype)
    word = np.uint32 if dtype is dtypes.uint32 else np.uint64
    rng = np.random.default_rng(2027)
    values = np.empty((len(bits), ring.n), dtype=word)
    for row, p in zip(values, ring.moduli, strict=True):
        row[:] = rng.integers(0, p, ring.n, dtype=word)
        row[:6] = [0, 1, p // 2, p // 2 + 1, p - 2, p - 1]
    data = values.tobytes()

    def transform(device):
        x = Poly.frombytes(data, ring=ring, domain=Domain.NTT if inverse else Domain.COEFF, device=device).realize()
        y = (x.intt() if inverse else x.ntt()).realize()
        assert x.tobytes() == data
        return y.tobytes()

    expected = transform("c")
    for mode in ("generated", "handwritten", "merge"):
        with Context(CUDA_NTT=mode):
            assert transform(cuda_device.device) == expected, mode


@pytest.mark.requires_cuda
def test_launch_buffer_arguments_have_independent_addresses(cuda_device: CUDABackend):
    x = Poly(list(range(16)), _ring(16, [31]), device=cuda_device.device).realize()
    body, bindings = x.ntt().export()
    (call,) = link_linear(Poly.compile(body), bindings).src
    launch = cuda_device.runtime(call.body)
    first, second = (launch.args(call_args(call, lambda src: resolve_buffer(src, ()))) for _ in range(2))
    address = second[0].value
    assert address
    first[0].value = None
    assert second[0].value == address
