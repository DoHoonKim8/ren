import pytest

from ren.backends.cuda.lowering import call_lowering
from ren.backends.cuda.ntt import NTTLaunchConfig, _build_merge_ntt_schedule, _build_radix8_ntt_schedule
from ren.backends.cuda.renderer import CUDARenderer
from ren.dtype import dtypes
from ren.engine.codegen import render_kernel
from ren.ir import Op
from ren.ir.node import KernelInfo, Node, ParamArg
from ren import tables
from tests.cuda.program_signature import assert_matches_signature
from tests.utils import _ring, stand_in_ring_tables


def _ntt_calls(rules, ring, inverse, *, device="cuda:0", out_slot=1):
    source, out = (Node(Op.PARAM, ring.dtype, arg=ParamArg(i, ring.storage_size, device)) for i in (0, out_slot))
    kernel = Node.sink(out.store(Node(Op.INTT if inverse else Op.NTT, ring.dtype, (source,)))).replace(arg=KernelInfo(device, ring))
    linear = rules.match(kernel)
    assert linear is not None
    return linear.src


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("build,logn", [(_build_merge_ntt_schedule, n) for n in (1, 10, 11, 12, 15, 16, 17)] + [(_build_radix8_ntt_schedule, 16)])
@pytest.mark.parametrize("inverse", [False, True])
def test_ntt_schedule_kernel_contract(build, dtype, logn, inverse):
    ring = _ring(1 << logn, [31], dtype=dtype)
    schedule = build(ring, inverse=inverse)
    assert sum(phase.outer_count for phase in schedule) == logn
    forward_order = schedule[::-1] if inverse else schedule
    next_stage = 0
    for phase in forward_order:
        assert phase.logm == next_stage
        next_stage += phase.outer_count

    direction = "inverse" if inverse else "forward"
    for i, phase in enumerate(schedule):
        if build is _build_radix8_ntt_schedule:
            assert phase.kernel_name == f"ren_ntt_{direction}_radix8_phase{i}"
            values = 512 if i == (0 if inverse else 1) else 8192 // dtype.itemsize
            assert phase.block[0] * phase.block[1] * 8 == values
            assert phase.shared_bytes == values * dtype.itemsize
            assert phase.grid_xy[0] * phase.grid_xy[1] * values == ring.n
        else:
            assert phase.kernel_name == f"ren_ntt_{direction}_merge<{dtype.name}>"
            # These are the merge kernel's thread-group and coverage contracts.
            gx, gy = phase.grid_xy
            bx, by = phase.block
            assert by == 1 << (phase.outer_count - 1)
            assert gy == 1 << phase.logm
            assert gx * gy * bx * by * 2 == ring.n
            assert phase.shared_bytes == 2 * bx * by * dtype.itemsize


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("inverse", [False, True])
def test_merge_schedule_at_65536(dtype, inverse):
    ring = _ring(65536, [31], dtype=dtype)
    baseline = _build_merge_ntt_schedule(ring, inverse=inverse)
    direction = "inverse" if inverse else "forward"
    name = f"ren_ntt_{direction}_merge<{dtype.name}>"
    expected = (
        NTTLaunchConfig(name, (128, 1), (4, 64), 512 * dtype.itemsize, 0, 7),
        NTTLaunchConfig(name, (1, 128), (1, 256), 512 * dtype.itemsize, 7, 9),
    )
    assert baseline == (expected[::-1] if inverse else expected)


@pytest.mark.parametrize("arch", ["sm_89", "sm_120"])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_ntt_calls_bind_each_phase(arch, inverse, dtype):
    ring = _ring(65536, [31] * 5, dtype=dtype)
    rules = call_lowering(arch)
    build = _build_radix8_ntt_schedule if arch == "sm_120" else _build_merge_ntt_schedule
    phases = build(ring, inverse=inverse)
    assert len(phases) > 1
    rt = tables.ring(ring)
    for device in ("cuda:0", "cuda:1"):
        calls, rebound = (_ntt_calls(rules, ring, inverse, device=device, out_slot=slot) for slot in (1, 2))
        args = (rt.ntt_psis_inv, rt.primes, rt.mont_p_inv, rt.n_inv) if inverse else (rt.ntt_psis, rt.primes, rt.mont_p_inv)
        for i, (call, other_call, phase) in enumerate(zip(calls, rebound, phases, strict=True)):
            assert call.body is other_call.body
            program = render_kernel(call.body, CUDARenderer(arch))
            assert_matches_signature(program.call(*call.inputs))
            info = program.arg
            assert program.src[0].arg.name == phase.kernel_name
            assert info.threads == 0 and info.global_size == (*phase.grid_xy, 5)
            if build is _build_radix8_ntt_schedule:
                assert call.body.op is Op.SINK and info.outs == (1 - i,)
                assert info.local_size == (*phase.block, 1) and info.shared_mem == 0
                assert call.inputs[2 - i :] == (args if i else args[:3])
                # Reuse the tile only at the eight addresses this lane has just read.
                nodes = call.body.toposort()
                first, second = (n for n in nodes if n.op is Op.BARRIER)
                (ready,) = (n for n in nodes if n.op is Op.AFTER and n.src[1] is first)
                reads = {n.src[0] for n in nodes if n.op is Op.LOAD and n.src[0].src[0] is ready}
                assert len(reads) == 8 and reads == {store.src[0] for store in second.src}
                source = program.src[1].arg
                assert source.count("__syncthreads()") == 2
                assert f"__shared__ {dtype.name} tile0[{phase.shared_bytes // dtype.itemsize}];" in source
                assert ("__ldg(&buf0[" in source) == (i == 0)
                assert [arg.arg.slot for arg in call.inputs[: 2 - i]] == [0, 1][i:]
                assert [arg.arg.slot for arg in other_call.inputs[: 2 - i]] == [0, 2][i:]
            else:
                assert info.local_size == phase.block and info.shared_mem == phase.shared_bytes
                assert [arg.arg.slot for arg in call.inputs[:2]] == [0 if i == 0 else 1, 1]
                assert [arg.arg.slot for arg in other_call.inputs[:2]] == [0 if i == 0 else 2, 2]
                assert call.inputs[2:-3] == args
                assert [arg.const_val for arg in call.inputs[-3:]] == [16, phase.logm, phase.outer_count]


@pytest.mark.parametrize(
    "arch,n,dtype,prime_sizes,arithmetic",
    [
        ("sm_120", 65536, dtypes.uint64, [61] * 4, "merge"),
        ("sm_120", 65536, dtypes.uint64, [61] * 5, "true"),
        ("sm_120", 65536, dtypes.uint64, [31] * 30, "true"),
        ("sm_120", 65536, dtypes.uint64, [40, 60, 61, 40, 61], "true"),
        ("sm_120", 65536, dtypes.uint64, [62] * 5, "true"),
        ("sm_120", 65536, dtypes.uint64, [61, 61, 62, 61, 61], "true"),
        ("sm_120", 65536, dtypes.uint64, [63, 62, 62, 62, 62], "false"),
        ("sm_120", 65536, dtypes.uint64, [62, 62, 63, 62, 62], "false"),
        ("sm_120", 65536, dtypes.uint64, [62, 62, 62, 62, 63], "false"),
        ("sm_120", 65536, dtypes.uint64, [63] * 5, "false"),
        ("sm_120", 65536, dtypes.uint32, [29] * 5, "true"),
        ("sm_120", 65536, dtypes.uint32, [30], "true"),
        ("sm_120", 65536, dtypes.uint32, [29, 30, 30], "true"),
        ("sm_120", 65536, dtypes.uint32, [31, 30, 30], "false"),
        ("sm_120", 65536, dtypes.uint32, [30, 31, 30], "false"),
        ("sm_120", 65536, dtypes.uint32, [30, 30, 31], "false"),
        ("sm_120", 65536, dtypes.uint32, [31] * 5, "false"),
        ("sm_89", 65536, dtypes.uint64, [61] * 5, "merge"),
        ("sm_120", 32768, dtypes.uint64, [61] * 5, "merge"),
        ("sm_120", 131072, dtypes.uint64, [61] * 5, "merge"),
    ],
)
@pytest.mark.parametrize("inverse", [False, True])
def test_ntt_schedule_lazy_prime_boundary(arch, n, dtype, prime_sizes, arithmetic, inverse, monkeypatch):
    """A single wide prime disables lazy arithmetic without changing the radix schedule."""
    ring = _ring(n, prime_sizes, dtype=dtype)
    monkeypatch.setattr(tables, "ring", lambda _: stand_in_ring_tables(dtype))
    calls = _ntt_calls(call_lowering(arch), ring, inverse)
    direction = "inverse" if inverse else "forward"
    if arithmetic == "merge":
        names = [call.body.src[0].arg.name for call in calls]
        assert names == [f"ren_ntt_{direction}_merge<{dtype.name}>"] * 2
    else:
        for i, call in enumerate(calls):
            assert call.body.arg.name == f"ren_ntt_{direction}_radix8_phase{i}"
            nodes = call.body.toposort()
            # Only lazy butterflies form the bound 2p.
            (p,) = (n for n in nodes if n.op is Op.LOAD and n.src[0].src[0].op is Op.PARAM and n.src[0].src[0].arg.slot == 3 - i)
            assert (p + p in nodes) == (arithmetic == "true")
