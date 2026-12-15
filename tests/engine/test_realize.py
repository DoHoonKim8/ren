from array import array
import gc
import tracemalloc
import weakref

import numpy as np
import pytest

from ren.backends.python import PythonBackend, PythonRenderer
from ren.buffer import Buffer
from ren.dtype import dtypes, to_np_dtype
from ren.engine.codegen import to_program
from ren.engine.realize import resolve_buffer
from ren.ir import Node, Op
from ren.ir.node import KernelInfo
from ren.ring import RingSpec
from ren.utils import disable_gc
from tests.utils import large_prime_ring


@pytest.mark.parametrize("readonly", [False, True], ids=["success", "failed_store"])
@disable_gc()
def test_python_kernel_releases_input_storage(readonly):
    ring = RingSpec(n=8, moduli=(17,))
    prototype = Node.new_buffer("python", ring.storage_size, ring.dtype)
    target, operand = (Node.param(i, prototype) for i in range(2))
    idx = Node(Op.GIDX, dtypes.index)
    value = operand.index(idx).load()
    body = Node.sink(target.index(idx).store(value + value)).replace(arg=KernelInfo("python", ring))
    program = to_program(body, PythonRenderer())
    kernel = PythonBackend().make_kernel(program)

    def execute():
        data = np.arange(ring.n, dtype=to_np_dtype(ring.dtype))
        source = Buffer("python", ring.nbytes).allocate(opaque=data)
        output = Buffer("python", ring.nbytes).allocate(opaque=bytes(source.nbytes) if readonly else None)
        if readonly:
            with pytest.raises(ValueError, match="read-only"):
                kernel([output._buf, source._buf])
        else:
            kernel([output._buf, source._buf])
        return weakref.ref(data), output

    source_ref, output = execute()
    assert source_ref() is None
    assert np.frombuffer(output.as_buffer(), dtype=to_np_dtype(ring.dtype)).tolist() == ([0] * ring.n if readonly else [2 * i for i in range(ring.n)])


def test_python_kernel_bounds_temporary_memory():
    ring = RingSpec(n=4096, moduli=(65537,), dtype=dtypes.uint64)
    prototype = Node.new_buffer("python", ring.storage_size, ring.dtype)
    target, operand = (Node.param(i, prototype) for i in range(2))
    idx = Node(Op.GIDX, dtypes.index)
    value = operand.index(idx).load()
    for _ in range(32):
        value = value + value
    body = Node.sink(target.index(idx).store(value)).replace(arg=KernelInfo("python", ring))
    program = to_program(body, PythonRenderer())
    kernel = PythonBackend().make_kernel(program)
    source = Buffer("python", ring.nbytes).allocate(opaque=np.arange(ring.n, dtype=to_np_dtype(ring.dtype)))
    output = Buffer("python", ring.nbytes).allocate()

    tracemalloc.start()
    try:
        kernel([output._buf, source._buf])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert np.frombuffer(output.as_buffer(), dtype=to_np_dtype(ring.dtype)).tolist() == [i * (1 << 32) for i in range(ring.n)]
    # Allow indexing and arithmetic temporaries without retaining the 32-step chain.
    assert peak < 8 * source.nbytes


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_python_kernel_preserves_modular_and_word_arithmetic(dtype):
    ring = large_prime_ring(4, dtype)[:2]
    prototype = Node.new_buffer("python", ring.storage_size, dtype)
    target, left, right = (Node.param(i, prototype) for i in range(3))
    idx = Node(Op.GIDX, dtypes.index)
    product = left.index(idx).load() * right.index(idx).load()
    constant = -(1 << 130) + 7
    encoded = Node(Op.MOD_REDUCE, dtype, src=(Node.const(constant),))
    value = product + product.mod_reduce(None) + encoded
    body = Node.sink(target.index(idx).store(value)).replace(arg=KernelInfo("python", ring))
    program = to_program(body, PythonRenderer())
    kernel = PythonBackend().make_kernel(program)
    left_values = [a for q in ring.moduli for a in (q - 1, 0, 1, q - 2)]
    right_values = [b for q in ring.moduli for b in (q - 2, q - 1, 3, q - 1)]
    inputs = [Buffer("python", ring.nbytes).allocate(opaque=np.asarray(values, dtype=to_np_dtype(dtype))) for values in (left_values, right_values)]
    output = Buffer("python", ring.nbytes).allocate()

    kernel([buf._buf for buf in (output, *inputs)])

    radix = 1 << (dtype.itemsize * 8)
    expected = []
    for i, (a, b) in enumerate(zip(left_values, right_values)):
        q = ring.moduli[i // ring.n]
        expected.append((a * b + a * b * pow(radix, -1, q) % q + constant * radix % q) % radix)
    assert np.frombuffer(output.as_buffer(), dtype=to_np_dtype(ring.dtype)).tolist() == expected


def test_reusable_multi_output_call_allocates_each_output_per_invocation():
    from ren.engine.pattern import rewrite
    from ren.engine.rules.callify import resolve_calls

    source = Node.new_buffer("python", 4, dtypes.uint32)
    left, right = (Node.alloc("python", 4, dtypes.uint32) for _ in range(2))
    out0, operand, out1 = (Node.param(i, source) for i in range(3))
    body = Node.sink(out0.store(operand), out1.store(operand)).replace(arg=KernelInfo("python"))
    call = body.call(left, Node.param(0, source), right)
    linear = Node(Op.LINEAR, src=(call,))
    first, second = (rewrite(linear.call(source), resolve_calls).src[0] for _ in range(2))

    assert first.src[2] is second.src[2] is source
    assert first.src[1].op is first.src[3].op is Op.ALLOC
    assert len({first.src[1], first.src[3], second.src[1], second.src[3]}) == 4


def test_view_keeps_storage_alive_until_released():
    source = Node.new_buffer("python", 16, dtypes.uint32)
    view = source.view(8, 3)
    storage = weakref.ref(source.buffer)
    assert not view.buffer.is_allocated()
    assert view.buffer.base is source.buffer

    del source
    gc.collect()
    assert storage() is not None

    del view
    gc.collect()
    assert storage() is None


def test_view_binding_releases_producer_inputs():
    source, output = (Node.new_buffer("python", 16, dtypes.uint32) for _ in range(2))
    source_ref = weakref.ref(source.buffer)
    target, operand = Node.param(0, output), Node.param(1, source)
    producer = Node(Op.CALL, src=(Node.sink(target.store(operand)), output, source))
    wrapped = output.after(producer)
    view = wrapped.view(8, 3)
    binding = view.buffer_binding
    assert output.buffer_binding is wrapped.buffer_binding is output
    assert binding.op is Op.BUFFER_VIEW and binding.src[0] is output
    del view, wrapped, source, producer
    gc.collect()

    assert source_ref() is None
    resolved = resolve_buffer(binding, [])
    assert resolved.base is output.buffer and resolved.nbytes == 8 * output.dtype.itemsize and resolved.offset == 3 * output.dtype.itemsize


def test_nested_parameter_views_rebind_to_current_storage():
    prototype = Node.new_buffer("python", 16, dtypes.uint32)
    param = Node.param(0, prototype)
    binding = param.view(8, 3).view(3, 2)

    for seed, input_offset in ((0, 0), (100, 4)):
        source = Buffer("python", 32 * dtypes.uint32.itemsize)
        source.copyin(memoryview(array("I", range(seed, seed + 32))).cast("B"))
        bound = source.view(prototype.buffer.nbytes, input_offset * dtypes.uint32.itemsize)
        result = resolve_buffer(binding, [bound])
        assert result.base is source
        assert result.nbytes == 3 * dtypes.uint32.itemsize
        assert result.offset == (input_offset + 5) * dtypes.uint32.itemsize
        assert result.as_buffer().cast("I").tolist() == list(range(seed + input_offset + 5, seed + input_offset + 8))


def test_bare_binding_preserves_identity_and_explicit_view_remains_a_view():
    node = Node.new_buffer("python", 16, dtypes.uint32)
    param = Node.param(0, node)
    source = node.buffer
    assert resolve_buffer(param, [source]) is source
    call = Node(Op.CALL, src=(Node.param(1, node).copy_to_device("python"), node, node))
    assert resolve_buffer(node.after(call), []) is source
    viewed = resolve_buffer(param.view(16, 0), [source])
    assert viewed is not source
    assert viewed._base is source


@pytest.mark.parametrize("size,offset", [(4, 2), (-1, 0), (1, -1)])
def test_nested_view_must_fit_its_immediate_parent(size: int, offset: int):
    node = Node.new_buffer("python", 16, dtypes.uint32)
    binding = Node.param(0, node).view(4, 3).view(size, offset)
    with pytest.raises(AssertionError, match="invalid buffer view range"):
        resolve_buffer(binding, [node.buffer])


def test_nested_view_cannot_hide_invalid_inner_range():
    node = Node.new_buffer("python", 16, dtypes.uint32)
    binding = Node.param(0, node).view(16, 4).view(1, 0)
    with pytest.raises(AssertionError, match="invalid buffer view range"):
        resolve_buffer(binding, [node.buffer])


@pytest.mark.parametrize("transfer", [False, True])
def test_copy_from_materializes_view_source(monkeypatch: pytest.MonkeyPatch, transfer: bool):
    source = Buffer("python", 4).copyin(memoryview(bytes([1, 2, 3, 4])))
    view = source.view(2, 1)
    monkeypatch.setattr(source._allocator, "supports_transfer", transfer)
    snapshot = Buffer(view.device, view.nbytes).copy_from(view)
    assert list(snapshot.as_buffer()) == [2, 3]


def test_buffer_dtype_belongs_to_the_node():
    buf = Buffer("python", 8).copyin(memoryview(array("I", [7, 11])).cast("B"))
    words = Node.from_buffer(buf, dtypes.uint32)
    wide = Node.from_buffer(buf, dtypes.uint64)
    assert words.buffer is wide.buffer is buf
    assert words.size == 2 and wide.size == 1
    assert list(words.as_typed_buffer()) == [7, 11]
    with pytest.raises(ValueError, match="whole number"):
        Node.from_buffer(buf.view(6, 0), dtypes.uint32)


def test_view_counts_offset_in_source_elements_and_size_in_result_elements():
    node = Node.new_buffer("python", 16, dtypes.uint32)
    for src in (node, Node.param(0, node)):
        inner = src.view(size=4, offset=2, dtype=dtypes.uint64)
        view = inner.view(size=3, offset=1, dtype=dtypes.uint32)
        assert view.size == 3
        buf = resolve_buffer(view, [node.buffer])
        assert buf.base is node.buffer and buf.offset == 16 and buf.nbytes == 12


@pytest.mark.parametrize("nbytes,device", [(60, "python"), (128, "python"), (64, "cuda:0")])
def test_view_parameter_still_validates_bound_storage(nbytes: int, device: str):
    node = Node.new_buffer("python", 16, dtypes.uint32)
    source = Buffer(device, nbytes)
    with pytest.raises(ValueError, match="does not match its parameter"):
        resolve_buffer(Node.param(0, node).view(1, 0), [source])


def test_view_parameter_requires_a_binding():
    node = Node.new_buffer("python", 16, dtypes.uint32)
    with pytest.raises(RuntimeError, match="missing execution buffer"):
        resolve_buffer(Node.param(0, node).view(1, 0), [])
