from math import nextafter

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
from ren.ring import Residue, RingSpec
from tests.utils import large_prime_ring, mixed_prime_ring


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


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("residue", list(Residue))
def test_bconv_preserves_shared_words_and_encodes_new_rows(dtype, residue, backend):
    ring = RingSpec(8, (17, 97), dtype)
    half = ring.q // 2
    coeffs = [0, 1, -1, half, half + 1, -half, -half - 1, 91]
    radix = 1 << (8 * dtype.itemsize)
    # frombytes permits unreduced input. Shared rows must be copied bit for bit.
    source_rows = {q: [(x * radix) % q + q for x in coeffs] for q in ring.moduli}
    raw = b"".join(word.to_bytes(dtype.itemsize, "little") for row in source_rows.values() for word in row)
    source = Poly.frombytes(raw, ring=ring, device="python")
    reps = [(x + half) % ring.q - half if residue is Residue.BALANCED else x % ring.q for x in coeffs]

    for moduli in [(17, 97, 113, 193), (113, 97, 193), (97, 17)]:
        target = RingSpec(ring.n, moduli, dtype)
        result = source._to_ring(target, residue=residue)
        if 113 in moduli:
            program = backend.make_kernel(_output_kernel(result))
            ops = {node.op for node, *_ in program.program}
            assert Op.TO_RING not in ops and Op.FDIV in ops
            assert program.ring.storage_size == ring.n
        expected = [word for p in moduli for word in (source_rows[p] if p in source_rows else [(x * radix) % p for x in reps])]
        assert result.tobytes() == b"".join(word.to_bytes(dtype.itemsize, "little") for word in expected)


@pytest.mark.parametrize("residue", list(Residue))
@pytest.mark.parametrize("device", ["python", pytest.param("cuda:0", marks=pytest.mark.requires_cuda)])
def test_bconv_fp64_correction_boundaries(residue, device, monkeypatch):
    src = RingSpec(4, (1152921504606846577,))
    dst = RingSpec(4, (97,))
    q = src.q
    below_half = int(nextafter(float(q) / 2, 0))
    coeffs = [below_half, q // 2, q - 1, 0]
    # Direct division gives nextafter(0.5, 0) for the first value. Multiplication
    # by the reciprocal rounds to 0.5, and adding 0.5 before truncation rounds to 1.
    # The next two divisions round to exactly 0.5 and 1, unlike the exact fractions.
    corrections = (0, 1, 1, 0) if residue is Residue.BALANCED else (0, 0, 1, 0)
    expected = [(x - k * q) % dst.q for x, k in zip(coeffs, corrections, strict=True)]
    backend = Device[device]
    choices = (None, rns_lowerings) if Device.is_cuda(device) else (rns_lowerings,)
    for lowerings in choices:
        monkeypatch.setattr(backend, "_lowerings", lowerings)
        monkeypatch.setattr(backend, "_make_kernel_cache", {})
        result = Poly(coeffs, src, device=device)._to_ring(dst, residue=residue)
        assert result.tolist() == expected


@pytest.mark.usefixtures("backend")
def test_bconv_accumulates_fp64_in_source_order():
    ring = large_prime_ring(4, dtypes.uint64)[:3]
    p0, p1, p2 = ring.moduli
    partials = (p0 // 3, p1 // 3, 5 * p2 // 6)
    weighted_sum = sum(t * (ring.q // p) for t, p in zip(partials, ring.moduli, strict=True))
    target = RingSpec(4, (97,))
    # With these 60-bit primes, ((1/3 + 1/3) + 5/6) rounds to 1.5.
    # Summing in the opposite order rounds to the preceding double.
    for moduli, correction in [(ring.moduli, 2), (ring.moduli[::-1], 1)]:
        src = Poly([weighted_sum % ring.q, 0, 0, 0], RingSpec(4, moduli), device="python")
        assert src._to_ring(target, residue=Residue.BALANCED).tolist()[0] == (weighted_sum - correction * ring.q) % target.q


def test_cuda_can_render_scalar_rns_lowerings():
    full = mixed_prime_ring(8, dtypes.uint64)
    ring = full[:3]
    poly = Poly([1, -1] * (ring.n // 2), ring, device="python")
    conversions = [
        (Op.TO_RNS, poly, ring.storage_size),
        (Op.FROM_RNS, Poly(poly.node.from_rns()), ring.n),
        (Op.RESCALE, poly.rescale(ring.moduli[:-1]), ring.n * 2),
        (Op.TO_RING, poly.lift_to_ring(full[:4]), ring.n),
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
