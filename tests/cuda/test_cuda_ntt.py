from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("cuda.bindings")

from ren.allocator import BufferSpec
from ren.backends.cuda.backend import CUDABackend, CUDAProgram
from ren.backends.cuda.kernels import load_kernel
from ren.backends.cuda.ntt import _build_merge_ntt_schedule
from ren.buffer import Buffer
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls
from ren.engine.realize import call_args, compile_linear, resolve_buffer
from ren.engine.schedule import schedule
from ren.poly import Poly
from ren.ir import Op
from ren.ir.node import KernelInfo, Node, ParamArg
from ren.ring import RingSpec
from ren.tables import Tables
from tests.utils import _ring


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
def test_ntt_matches_merge_and_roundtrip(cuda_device: CUDABackend, n, moduli, dtype, lazy, pattern, inverse):
    """Exercise raw kernels so IR cannot cancel the forward/inverse pair."""
    backend = cuda_device
    ring = RingSpec(n, moduli, dtype=dtype)
    source = load_kernel("ntt.cu")
    coeff_type = "unsigned int" if dtype is dtypes.uint32 else "unsigned long long"
    direction = "inverse" if inverse else "forward"
    merge = backend._compile(source, f"ren_ntt_{direction}_merge<{coeff_type}>")
    slot = Node(Op.PARAM, dtype, arg=ParamArg(0, ring.storage_size, backend.device))
    output = Node(Op.PARAM, dtype, arg=ParamArg(1, ring.storage_size, backend.device))

    def phases(op):
        body = Node.sink(output.store(Node(op, dtype, (slot,)))).replace(arg=KernelInfo(backend.device, ring))
        calls = lower_calls(Node(Op.LINEAR, src=(body.call(slot, output),))).src
        return [(backend.make_kernel(call.body), call) for call in calls]

    launches = phases(Op.INTT if inverse else Op.NTT)
    recovery = phases(Op.NTT if inverse else Op.INTT)
    (phase0, _), (phase1, _) = launches
    use_radix8 = backend.arch == "sm_120" and n == 65536 and (dtype is dtypes.uint32 or len(moduli) >= 5)
    assert (int(phase0.func) != int(merge)) == use_radix8
    assert (int(phase1.func) != int(merge)) == use_radix8
    if use_radix8:
        for i, (phase, _) in enumerate(launches):
            name = f"ren_ntt_{direction}_radix8_phase{i}<{coeff_type},{str(lazy).lower()}>"
            assert int(phase.func) == int(backend._compile(source, name))
        large, small = (phase1, phase0) if inverse else (phase0, phase1)
        grid, threads = (32, 256) if dtype is dtypes.uint32 else (64, 128)
        assert large.grid == (grid, 1, len(moduli)) and large.block == (threads, 1) and large.shared_mem == 8192
        assert small.grid == (1, 128, len(moduli)) and small.block == (64, 1) and small.shared_mem == 512 * dtype.itemsize
    baseline = []
    for (launch, call), phase in zip(launches, _build_merge_ntt_schedule(ring, inverse=inverse), strict=True):
        ref = replace(launch, func=merge, grid=(*phase.grid_xy, len(moduli)), block=phase.block, shared_mem=phase.shared_bytes)
        args = (*call.inputs[:-2], Node.const(phase.logm, dtypes.int32), Node.const(phase.outer_count, dtypes.int32))
        baseline.append((ref, call.body.call(*args)))
    bufs = [Buffer(BufferSpec(dtype, ring.storage_size, backend.device)).allocate() for _ in range(4)]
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

    def run(phase: tuple[CUDAProgram, Node], src: int, dst: int) -> None:
        launch, call = phase
        bound = call.body.call(slot, output, *call.inputs[2:])
        launch(call_args(bound, lambda arg: resolve_buffer(arg, (bufs[src], bufs[dst]))))

    def read(index: int):
        backend.synchronize()
        return np.frombuffer(bufs[index].as_buffer(), dtype=np_dtype).copy()

    run(baseline[0], 0, 1)
    intermediate = read(1)
    run(baseline[1], 1, 2)
    expected = read(2)
    run(launches[0], 0, 3)
    np.testing.assert_array_equal(read(3), intermediate)
    assert np.all(intermediate.reshape(len(moduli), n) < q)
    np.testing.assert_array_equal(read(0), data.ravel())
    run(launches[1], 3, 1)
    np.testing.assert_array_equal(read(1), expected)
    np.testing.assert_array_equal(read(3), intermediate)
    run(launches[1], 3, 3)
    np.testing.assert_array_equal(read(3), expected)
    bufs[1].copyin(memoryview(data).cast("B"))
    backend.synchronize()
    run(launches[0], 1, 1)
    np.testing.assert_array_equal(read(1), intermediate)
    run(launches[1], 1, 1)
    np.testing.assert_array_equal(read(1), expected)
    assert np.all(expected.reshape(len(moduli), n) < q)
    run(recovery[0], 1, 3)
    run(recovery[1], 3, 3)
    np.testing.assert_array_equal(read(3), data.ravel())


@pytest.mark.requires_cuda
def test_ntt_binds_current_tables_after_clear(cuda_device: CUDABackend):
    device, ring = cuda_device.device, _ring(16, [31, 31])
    source, out = (Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, device)) for i in range(2))
    body = Node.sink(out.store(Node(Op.NTT, ring.dtype, (source,)))).replace(arg=KernelInfo(device, ring))
    linear = Node(Op.LINEAR, src=(body.call(source, out),))

    for _ in range(2):
        primes = Tables(device).ring(ring).primes
        (call,) = lower_calls(linear).src
        assert any(arg.op is Op.BUFFER and arg.buffer is primes for arg in call.inputs)
        Tables.clear(device)


@pytest.mark.requires_cuda
def test_launch_buffer_arguments_have_independent_addresses(cuda_device: CUDABackend):
    x = Poly(list(range(16)), _ring(16, [31]), device=cuda_device.device).realize()
    linear, _ = schedule(Node.sink(x.ntt().node))
    (call,) = compile_linear(linear).src
    launch = cuda_device.make_kernel(call.body)
    first, second = (launch.args(call_args(call, lambda src: resolve_buffer(src, ()))) for _ in range(2))
    address = second[0].value
    assert address
    first[0].value = None
    assert second[0].value == address
