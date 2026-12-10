import pytest

from ren.backends.cuda import SUPPORTED_DTYPES as CUDA_DTYPES
from ren.backends.cuda.renderer import CUDARenderer
from ren.backends.python import PythonBackend
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import lower_kernel
from ren.engine.rules.rns import rns_lowerings
from ren.engine.schedule import schedule
from ren.ir import Node, Op
from ren.poly import Poly
from ren.ring import RingSpec
from tests.utils import mixed_prime_ring


def _output_kernel(poly: Poly) -> Node:
    linear, _ = schedule(Node.sink(poly.node))
    return linear.src[-1].src[0]


@pytest.fixture
def backend(monkeypatch):
    backend = PythonBackend()
    monkeypatch.setattr(backend, "_lowerings", rns_lowerings)
    monkeypatch.setitem(Device._backends, "python", backend)
    return backend


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_rns_conversions_lower_and_round_trip_wide_signed_coefficients(dtype, backend):
    ring = mixed_prime_ring(8, dtype)[:3]
    half = ring.q // 2
    coeffs = [0, -1, half, half + 1, -half - 1, -(1 << 32), 1 << 100, -(1 << 180)]
    poly = Poly(coeffs, ring, device="python")
    to_rns = backend.make_kernel(_output_kernel(poly))
    assert to_rns.ring.storage_size == ring.storage_size
    assert all(node.op is not Op.TO_RNS for node, *_ in to_rns.program)

    poly.realize()
    radix = 1 << (8 * dtype.itemsize)
    assert poly.node.buffer.as_typed_buffer().tolist() == [x * radix % q for q in ring.moduli for x in coeffs]

    from_rns = backend.make_kernel(_output_kernel(Poly(poly.node.from_rns())))
    assert from_rns.ring.storage_size == ring.n
    assert all(node.op is not Op.FROM_RNS for node, *_ in from_rns.program)
    assert poly.to_centered_list() == [(x + half) % ring.q - half for x in coeffs]


@pytest.mark.parametrize(
    ("target", "removed"),
    [
        ((17, 97), 113),  # drop last
        ((97, 113), 17),  # drop first
        ((17,), None),  # drop two
        ((17, 193), None),  # mixed basis
    ],
)
def test_rescale_lowers_only_single_prime_quotients(target, removed, backend):
    ring = RingSpec(8, (17, 97, 113))
    coeffs = [-171, -57, -56, -9, 8, 9, 56, 57]
    rescaled = Poly(coeffs, ring, device="python").rescale(target)
    program = backend.make_kernel(_output_kernel(rescaled))
    ops = {node.op for node, *_ in program.program}
    if removed is None:
        assert Op.RESCALE in ops
    else:
        assert Op.RESCALE not in ops
        assert program.ring == rescaled.ring
        assert rescaled.to_centered_list() == [(x + removed // 2) // removed for x in coeffs]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.usefixtures("backend")
def test_lowered_rns_reads_unreduced_words_frombytes(dtype):
    ring = RingSpec(4, (17, 97), dtype)
    coeffs = [-1, 0, 48, 49]
    radix = 1 << (8 * dtype.itemsize)
    # Choose the largest word equal to each Montgomery residue modulo its prime.
    raw = b"".join((radix - 1 - (radix - 1 - x * radix) % q).to_bytes(dtype.itemsize, "little") for q in ring.moduli for x in coeffs)
    poly = Poly.frombytes(raw, ring=ring, device="python")
    assert poly.to_centered_list() == coeffs
    assert poly.rescale((17,)).to_centered_list() == [0, 0, 0, 1]


def test_cuda_can_render_all_three_scalar_lowerings():
    ring = mixed_prime_ring(8, dtypes.uint64)[:3]
    poly = Poly([1, -1] * (ring.n // 2), ring, device="python")
    conversions = [
        (Op.TO_RNS, poly, ring.storage_size),
        (Op.FROM_RNS, Poly(poly.node.from_rns()), ring.n),
        (Op.RESCALE, poly.rescale(ring.moduli[:-1]), ring.n * 2),
    ]
    for op, result, extent in conversions:
        ast = _output_kernel(result)
        assert any(n.op is op for n in lower_kernel(ast, CUDA_DTYPES).toposort())
        scalar = lower_kernel(ast, CUDA_DTYPES, lowerings=rns_lowerings)
        assert all(n.op is not op for n in scalar.toposort())
        source = CUDARenderer().render(tuple(scalar.toposort()))
        assert f"if (idx >= {extent}ULL) return;" in source


@pytest.mark.requires_cuda
@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_cuda_executes_scalar_rns_lowerings(dtype, cuda_device, monkeypatch):
    monkeypatch.setattr(cuda_device, "_lowerings", rns_lowerings)
    monkeypatch.setattr(cuda_device, "_make_kernel_cache", {})
    ring = mixed_prime_ring(8, dtype)[:3]
    b, half = ring.moduli[-1], ring.q // 2
    coeffs = [half, -half, 0, -1, b // 2, b // 2 + 1, -(b // 2), -(b // 2) - 1]
    poly = Poly(coeffs, ring, device=cuda_device.device)
    assert poly.to_centered_list() == coeffs
    target = ring.moduli[:-1]
    q = ring.q // b
    expected = [((x + b // 2) // b + q // 2) % q - q // 2 for x in coeffs]
    assert poly.rescale(target).to_centered_list() == expected
