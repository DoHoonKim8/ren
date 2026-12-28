import gc
from array import array
import weakref
from unittest.mock import Mock

import pytest

pytest.importorskip("cuda.bindings")

from ren.allocator import BufferSpec
import ren
from ren.backends.cuda import api as cuda_api
from ren.backends.cuda import graph as cuda_graph
from ren.backends.cuda.backend import CUDABackend
from ren.device import Device
from ren.backends.cuda.graph import CUDAGraphRunner
from ren.buffer import Buffer
from ren.context import Context
from ren.dtype import dtypes
from ren.engine.realize import compile_replay
from ren.ir import AxisType, Op
from ren.ir.node import KernelInfo, Node, ParamArg, ProgramInfo
from ren.poly import Poly
from ren.ring import Domain

from tests.utils import _ring, cuda_function, render_cuda


def test_graph_instantiate(monkeypatch: pytest.MonkeyPatch):
    drv = cuda_api._drv
    instantiate = Mock(return_value=(drv.CUresult.CUDA_SUCCESS, "exec_handle"))
    monkeypatch.setattr(drv, "cuGraphInstantiateWithParams", instantiate)

    assert cuda_api.graph_instantiate("graph", 7) == "exec_handle"
    (call,) = instantiate.call_args_list
    graph, params = call.args
    assert graph == "graph"
    assert int(params.flags) == int(drv.CUgraphInstantiate_flags.CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD)
    assert int(params.hUploadStream) == 7


def test_generated_kernel_name_is_stable():
    """A domain-only difference must not churn the symbol name or rendered source."""
    ring = _ring(8, [60, 60])  # uint64
    idx = Node.range(ring.storage_size, 0, AxisType.WEAK)
    in_slot = Node(Op.PARAM, ring.dtype, arg=ParamArg(0, ring.storage_size, "cuda:0"))
    out_slot = Node(Op.PARAM, ring.dtype, arg=ParamArg(1, ring.storage_size, "cuda:0"))
    load = in_slot.index(idx).load()
    root = Node(Op.MOD_REDUCE, ring.dtype, src=(load,))
    store = out_slot.index(idx).store(root)

    def render(domain: Domain):
        body = Node(Op.SINK, src=(store.end(idx),), arg=KernelInfo("cuda:0", ring, domain))
        return render_cuda(body)

    a, b = render(Domain.COEFF), render(Domain.NTT)
    assert a == b
    assert "void ren_kernel(" in a


def _delay(backend: CUDABackend) -> int:
    cuda_api.ctx_set_current(backend.context)
    delay = cuda_function(
        backend,
        "__attribute__((global)) void delay() { unsigned long long start = clock64(); while (clock64() - start < 1000000000ULL) {} }",
        "delay",
    )
    done = cuda_api.event_create()
    backend.synchronize()
    cuda_api.launch_kernel(delay, (1,), (1,), [], backend.stream)
    cuda_api.event_record(done, backend.stream)

    return done


@pytest.mark.requires_cuda
def test_jit_propagates_graph_construction_errors(monkeypatch):
    ring = _ring(64, [60])
    x = Poly([2] * ring.n, ring, device="cuda:0").realize()
    add_one = ren.jit(lambda x: x + 1)
    monkeypatch.setattr(cuda_api, "graph_instantiate", Mock(side_effect=RuntimeError("graph failed")))
    with Context(GRAPH=1), pytest.raises(RuntimeError, match="graph failed"):
        add_one(x)
    with Context(GRAPH=0):
        assert add_one(x).tolist() == [3] + [2] * (ring.n - 1)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
def test_jit_reuses_allocations_with_gpu_work_pending(graph):
    ring = _ring(64, [60])
    backend = Device["cuda:0"]
    assert isinstance(backend, CUDABackend)

    @ren.jit
    def add_one(poly):
        return poly + 1

    x = Poly([2] * ring.n, ring, device="cuda:0").realize()
    with Context(GRAPH=graph):
        add_one(x)
    retained = add_one(x)
    # Reserve all storage before the delay: cudaMalloc can synchronize the device.
    reserve = [Buffer("cuda:0", ring.nbytes).ensure_allocated() for _ in range(40)]
    del reserve
    done = _delay(backend)

    outputs = []
    try:
        for _ in range(16):
            temporary = add_one(x)
            address = temporary.node.base.buffer._buf
            buffer_ref = weakref.ref(temporary.node.base.buffer)
            outputs.append(add_one(temporary))
            del temporary
            assert buffer_ref() is None
            # Overwrite the released input while its readers are pending.
            replacement = Poly([9] * ring.n, ring, device="cuda:0").realize()
            assert replacement.node.base.buffer._buf == address
            del replacement
        assert cuda_api._drv.cuEventQuery(done)[0] == cuda_api._drv.CUresult.CUDA_ERROR_NOT_READY
    finally:
        backend.synchronize()
        cuda_api.event_destroy(done)
    assert retained.tolist() == [3] + [2] * (ring.n - 1)
    assert all(output.tolist() == [4] + [2] * (ring.n - 1) for output in outputs)


@pytest.mark.requires_multi_gpu
def test_jit_collection_preserves_active_cuda_context():
    source, destination = Device["cuda:0"], Device["cuda:1"]
    assert isinstance(source, CUDABackend) and isinstance(destination, CUDABackend)
    ring = _ring(64, [60])
    jitted = ren.jit(lambda x: x + 1)
    jitted(Poly([1] * ring.n, ring, device=source.device))
    source.synchronize()
    cycle: list[object] = [jitted]
    cycle.append(cycle)
    del jitted, cycle

    cuda_api.ctx_set_current(destination.context)
    gc.collect()
    event = cuda_api.event_create()
    try:
        cuda_api.event_record(event, destination.stream)
        cuda_api.event_synchronize(event)
    finally:
        cuda_api.event_destroy(event)


@pytest.mark.requires_multi_gpu
def test_graph_peer_and_host_copies_with_unallocated_peer_source():
    peer = Node.from_buffer(Buffer("cuda:0", 4, BufferSpec(nolru=True)), dtypes.uint8)
    host = Buffer("python", 4)
    host_param = Node.param(0, Node.from_buffer(host, dtypes.uint8))
    outputs = [Buffer("cuda:1", 4).ensure_allocated() for _ in range(2)]
    calls = tuple(
        Node.param(1, src).copy_to_device(dst.device).call(Node.from_buffer(dst, dtypes.uint8), src)
        for dst, src in zip(outputs, (peer, host_param), strict=True)
    )
    with Context(GRAPH=1):
        _, runner = compile_replay(Node.linear(*calls), [host])
    assert isinstance(runner, CUDAGraphRunner)
    try:
        peer.buffer.copyin(memoryview(b"peer"))
        host.copyin(memoryview(b"host"))
        runner([host])
        assert [bytes(dst.as_buffer()) for dst in outputs] == [b"peer", b"host"]
    finally:
        runner.close()


@pytest.mark.requires_multi_gpu
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_cross_device_copies_release_source_before_destination_compute(dynamic):
    source, destination = Device["cuda:0"], Device["cuda:1"]
    assert isinstance(source, CUDABackend) and isinstance(destination, CUDABackend)

    kernel_source = """__attribute__((global)) void delayed_add(unsigned int *out, const unsigned int *a, const unsigned int *b,
                                                   unsigned long long cycles) {
          unsigned long long start = clock64();
          while (clock64() - start < cycles) {}
          for (int i = 0; i < 4; ++i) out[i] = a[i] + b[i];
        }"""
    cuda_api.ctx_set_current(destination.context)
    done = cuda_api.event_create()
    inputs = [Buffer(source.device, 8 * dtypes.uint32.itemsize).ensure_allocated() for _ in range(2)]
    left, right, output = [Buffer(destination.device, 4 * dtypes.uint32.itemsize).ensure_allocated() for _ in range(3)]
    input_node = Node.from_buffer(inputs[0], dtypes.uint32)
    if dynamic:
        input_node = Node.param(0, input_node)
    a, b = input_node.view(4, 0), input_node.view(4, 4)

    def copy(dst, src):
        return Node.param(1, src).copy_to_device(destination.device).call(Node.from_buffer(dst, dtypes.uint32), src)

    def compute(dst, a, b, cycles):
        args = (*(Node.from_buffer(buf, dtypes.uint32) for buf in (dst, a, b)), Node.const(cycles, dtypes.uint64))
        params = tuple(Node.param(i, arg) for i, arg in enumerate(args))
        sink = Node.sink(*params).replace(arg=KernelInfo(destination.device, name="delayed_add"))
        info = ProgramInfo(params, outs=(0,), global_size=(1,), local_size=(1,))
        return Node(Op.PROGRAM, src=(sink, Node(Op.SOURCE, arg=kernel_source)), arg=info).call(*args)

    # Delay the second copy, then keep computing after both copies have finished.
    calls = (copy(left, a), compute(right, left, left, 100000000), copy(right, b), compute(output, left, right, 1000000000))
    with Context(GRAPH=1):
        _, runner = compile_replay(Node.linear(*calls), [inputs[0]])
    assert isinstance(runner, CUDAGraphRunner)
    try:
        for iteration in range(3):
            src = inputs[iteration % 2] if dynamic else inputs[0]
            values = array("I", range(iteration * 10, iteration * 10 + 8))
            src.copyin(memoryview(values))
            runner([src])
            cuda_api.event_record(done, destination.stream)
            # Reuse the source while the destination is still computing on its copies.
            src.copyin(memoryview(array("I", [99] * 8)))
            source.synchronize()
            assert cuda_api._drv.cuEventQuery(done)[0] == cuda_api._drv.CUresult.CUDA_ERROR_NOT_READY
            assert list(output.as_buffer().cast("I")) == [values[i] + values[i + 4] for i in range(4)]
    finally:
        source.synchronize()
        destination.synchronize()
        runner.close()
        cuda_api.event_destroy(done)


@pytest.mark.requires_multi_gpu
@pytest.mark.parametrize("mode", ["graph", "sequential", "eager"])
def test_cross_device_copy_protects_reused_source(mode):
    ring = _ring(64, [60])
    source, destination = Device["cuda:0"], Device["cuda:1"]
    assert isinstance(source, CUDABackend) and isinstance(destination, CUDABackend)

    @ren.jit
    def produce(poly):
        return poly + 1

    def copy(poly):
        return poly.to("cuda:1") + 1

    consume = copy if mode == "eager" else ren.jit(copy)
    a, b = [Poly([value] * ring.n, ring, device="cuda:0").realize() for value in (2, 9)]
    with Context(GRAPH=int(mode != "sequential")):
        consume(produce(a)).realize()
    consume(produce(a)).realize()
    for backend in (source, destination):
        reserve = [Buffer(backend.device, ring.nbytes).ensure_allocated() for _ in range(8)]
        del reserve
    source.synchronize()
    done = _delay(destination)
    outputs, replacements = [], []
    try:
        for _ in range(3):
            temporary = produce(a)
            address = temporary.node.base.buffer._buf
            outputs.append(consume(temporary).realize())
            del temporary
            cuda_api.ctx_set_current(destination.context)
            assert cuda_api._drv.cuEventQuery(done)[0] == cuda_api._drv.CUresult.CUDA_ERROR_NOT_READY
            replacements.append(produce(b))
            assert replacements[-1].node.base.buffer._buf == address
    finally:
        source.synchronize()
        destination.synchronize()
        cuda_api.event_destroy(done)
    assert all(output.tolist() == [4] + [2] * (ring.n - 1) for output in outputs)
    assert all(replacement.tolist() == [10] + [9] * (ring.n - 1) for replacement in replacements)


@pytest.mark.requires_multi_gpu
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
def test_bidirectional_replays_protect_reused_sources(graph):
    ring = _ring(64, [60])
    zero, one = Device["cuda:0"], Device["cuda:1"]
    assert isinstance(zero, CUDABackend) and isinstance(one, CUDABackend)
    backends = (zero, one)

    @ren.jit
    def to_one(poly):
        return poly.to("cuda:1") + 1

    @ren.jit
    def to_zero(poly):
        return poly.to("cuda:0") + 1

    transfers = (to_one, to_zero)
    producers = (ren.jit(lambda x: x + 1), ren.jit(lambda x: x + 1))
    seeds = [Poly([2] * ring.n, ring, device=backend.device).realize() for backend in backends]
    overwrite = [Poly([98, *([99] * (ring.n - 1))], ring, device=backend.device).realize() for backend in backends]
    with Context(GRAPH=graph):
        for transfer, producer, seed in zip(transfers, producers, seeds, strict=True):
            transfer(producer(seed))
    # Collect old buffers now. Freeing one with a lower address during the loop
    # could change which address the allocator reuses.
    gc.collect()
    current = producers[0](seeds[0])
    for backend in backends:
        # Allocate before launch so the work stays pending during the reuse check.
        reserve = [Buffer(backend.device, ring.nbytes).ensure_allocated() for _ in range(16)]
        del reserve
        backend.synchronize()
    events = [_delay(backend) for backend in backends]
    replacements = []
    copied = []
    try:
        for iteration, transfer in enumerate(transfers * 4):
            source = iteration % 2
            address = current.node.base.buffer._buf
            result = transfer(current)
            copied.append(result)
            del current
            replacement = producers[source](overwrite[source])
            assert replacement.node.base.buffer._buf == address
            replacements.append(replacement)
            current = producers[1 - source](result)
            del result
        assert all(cuda_api._drv.cuEventQuery(event)[0] == cuda_api._drv.CUresult.CUDA_ERROR_NOT_READY for event in events)
    finally:
        for backend, event in zip(backends, events, strict=True):
            backend.synchronize()
            cuda_api.event_destroy(event)
        for transfer in transfers:
            transfer.clear_jit()
    assert current.tolist() == [19] + [2] * (ring.n - 1)
    assert all(replacement.tolist() == [99] * ring.n for replacement in replacements)


@pytest.mark.requires_cuda
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
@pytest.mark.parametrize("source_device", ["python", "cuda:0"])
def test_jit_copy_then_compute(monkeypatch: pytest.MonkeyPatch, graph: int, source_device: str):
    ring = _ring(64, [60])

    @ren.jit
    def copy_and_add(poly):
        return poly.to("cuda:0") + 1

    with Context(GRAPH=graph):
        copy_and_add(Poly([0] * ring.n, ring, device=source_device))

    runner = next(iter(copy_and_add._plans.values())).runner
    assert isinstance(runner, CUDAGraphRunner) if graph else runner is None

    inputs = [Poly([value] * ring.n, ring, device=source_device).realize() for value in (2, 5, 9)]
    record = Mock(wraps=cuda_api.event_record)
    synchronize = Mock(wraps=cuda_api.event_synchronize)
    monkeypatch.setattr(cuda_api, "event_record", record)
    monkeypatch.setattr(cuda_api, "event_synchronize", synchronize)
    outputs = [copy_and_add(poly) for poly in inputs]
    if graph:
        assert record.call_count == synchronize.call_count == (len(inputs) if source_device == "python" else 0)
    for output, value in zip(outputs, (2, 5, 9), strict=True):
        assert output.tolist() == [value + 1] + [value] * (ring.n - 1)
    copy_and_add.clear_jit()


@pytest.mark.requires_cuda
def test_graph_refreshes_host_data_with_fixed_addresses():
    ring = _ring(64, [60])
    upload = ren.jit(lambda x: x.to("cuda:0"), static_output=True)
    with Context(GRAPH=1):
        for value in (2, 5, 9):
            values = [value] * ring.n
            assert upload(Poly(values, ring, device="python")).tolist() == values


@pytest.mark.requires_cuda
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
def test_jit_static_host_copy_and_kernel(graph):
    ring = _ring(64, [60])
    source = Poly([3] * ring.n, ring, device="python").realize()
    one = Poly.const(1, ring, device="cuda:0")

    @ren.jit(static_output=True)
    def copy_and_add(scalar):
        return source.to("cuda:0") + scalar

    with Context(GRAPH=graph):
        copy_and_add(one)
    gc.collect()
    for _ in range(3):
        assert copy_and_add(one).tolist() == [4] + [3] * (ring.n - 1)
    copy_and_add.clear_jit()


@pytest.mark.requires_cuda
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
@pytest.mark.parametrize("source_device", ["python", pytest.param("cuda:1", marks=pytest.mark.requires_multi_gpu)])
def test_mixed_copy_compute_replays_fresh_inputs(graph, source_device):
    ring = _ring(64, [60])

    @ren.jit
    def add_one(poly):
        return poly.to("cuda:0") + 1

    retained = None
    with Context(GRAPH=graph):
        for iteration in range(3):
            values = [iteration * 100 + i for i in range(ring.n)]
            source = Poly(values, ring, source_device).realize()
            result = add_one(source)
            assert result.tolist() == [values[0] + 1, *values[1:]]
            if retained is not None:
                assert retained.tolist() == [1, *range(1, ring.n)]
            else:
                retained = result

    plan = next(iter(add_one._plans.values()))
    assert {call.body.op for call in plan.linear.calls} == {Op.COPY, Op.PROGRAM}


@pytest.mark.requires_cuda
def test_graph_rebinds_output_across_ntt_phases():
    ring = _ring(2048, [31])
    ntt = ren.jit(lambda x: x.ntt())
    inputs = [list(range(ring.n)), list(reversed(range(ring.n)))]
    with Context(GRAPH=1):
        outputs = [ntt(Poly(values, ring, device="cuda:0")) for values in inputs]
    runner = next(iter(ntt._plans.values())).runner
    assert isinstance(runner, CUDAGraphRunner)
    assert [out.tolist() for out in outputs] == inputs


@pytest.mark.requires_cuda
@pytest.mark.parametrize("graph", [1, 0], ids=["graph", "sequential"])
def test_jit_does_not_retain_dynamic_input_buffers(graph):
    ring = _ring(64, [60])

    @ren.jit
    def add_one(poly):
        return poly + 1

    def run(value: int) -> weakref.ReferenceType[Buffer]:
        poly = Poly([value] * ring.n, ring).realize()
        ref = weakref.ref(poly.node.base.buffer)
        assert add_one(poly).tolist()[0] == value + 1
        return ref

    with Context(GRAPH=graph):
        for value in (2, 5):
            ref = run(value)
            gc.collect()
            assert ref() is None


@pytest.mark.requires_cuda
def test_graph_runner_resolves_shared_bindings_once_per_replay(monkeypatch: pytest.MonkeyPatch):
    ring = _ring(64, [60])
    captures = []

    @ren.function
    def double(poly):
        return poly + poly

    @ren.jit
    def jitted(poly):
        captures.append(None)
        doubled = double(poly).realize()
        return doubled, (poly * 3).realize()

    with Context(GRAPH=1):
        outputs = [jitted(Poly([1] * ring.n, ring))]

    plan = next(iter(jitted._plans.values()))
    assert isinstance(plan.runner, CUDAGraphRunner)

    resolved = []
    resolve = cuda_graph.resolve_buffer

    def tracked_resolve(node, bindings):
        resolved.append(node)
        return resolve(node, bindings)

    monkeypatch.setattr(cuda_graph, "resolve_buffer", tracked_resolve)
    for value in (3, 5):
        resolved.clear()
        outputs.append(jitted(Poly([value] * ring.n, ring)))
        assert resolved and len(resolved) == len(set(resolved))

    assert len(captures) == 1
    for value, (doubled, tripled) in zip((1, 3, 5), outputs, strict=True):
        assert doubled.tolist() == [2 * value] * ring.n
        assert tripled.tolist() == [3 * value] * ring.n


@pytest.mark.requires_cuda
@pytest.mark.parametrize("source_device", ["python", "cuda:0"])
def test_graph_rebinds_copy_views(source_device, cuda_device):
    source = Node.param(0, Node.new_buffer(source_device, 16, dtypes.uint8))
    destination = Node.param(1, Node.new_buffer(cuda_device.device, 12, dtypes.uint8))

    inner = source.view(6, 2, dtypes.int16)
    left, right = inner.view(4, 1, dtypes.uint8), inner.view(4, 3, dtypes.uint8)
    calls = tuple(
        Node(Op.CALL, src=(Node.param(1, src).copy_to_device(cuda_device.device), destination.view(4, offset), src))
        for offset, src in ((0, left), (4, left), (8, right))
    )
    with Context(GRAPH=1):
        _, runner = compile_replay(Node.linear(*calls), [Buffer(source_device, 16), Buffer(cuda_device.device, 12)])
    assert isinstance(runner, CUDAGraphRunner)
    outputs = []
    try:
        for seed, offset in ((0, 1), (100, 5)):
            storage = Buffer(source_device, 32)
            storage.copyin(memoryview(bytes(range(seed, seed + 32))))
            output = Buffer(cuda_device.device, 12)
            runner([storage.view(16, offset), output])
            cuda_device.synchronize()
            start = seed + offset + 4
            outputs.append((output, list(range(start, start + 4)) * 2 + list(range(start + 4, start + 8))))

        with pytest.raises(ValueError, match="does not match its parameter"):
            runner([storage.view(15, 0), output])
        with pytest.raises(RuntimeError, match="missing execution buffer"):
            runner([])
        for output, expected in outputs:
            assert list(output.as_buffer()) == expected
    finally:
        runner.close()
