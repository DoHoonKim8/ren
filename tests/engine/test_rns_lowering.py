from collections import Counter

import pytest

from ren.backends.cuda.renderer import CUDARenderer
from ren.backends.python import PythonBackend, PythonRenderer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls, lower_kernel, to_program
from ren.engine.schedule import schedule
from ren.ir import Node, Op
from ren.ir.node import ToRnsArg, from_rns_limb_count
from ren.poly import Poly
from ren.ring import RingSpec
from ren.tables import Tables
from tests.utils import mixed_prime_ring, render_cuda, run_kernel


def _output_kernel(poly: Poly) -> Node:
    linear, _ = schedule(Node.sink(poly.node))
    return lower_calls(linear).src[-1].body


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("bits", [32, 128])
def test_to_rns_encodes_signed_words_as_canonical_montgomery_residues(dtype, bits):
    ring = mixed_prime_ring(8, dtype)[:3]
    limit = 1 << (bits - 1)
    coeffs = [0, 1, -1, -limit, limit - 1, -limit + 1, limit // 2, -(limit // 2)]
    radix = 1 << (8 * dtype.itemsize)
    expected = b"".join((x * radix % p).to_bytes(dtype.itemsize, "little") for p in ring.moduli for x in coeffs)
    assert Poly(coeffs, ring).tobytes() == expected


def test_to_rns_uses_destination_ring_when_reencoding_reconstructed_words():
    full = mixed_prime_ring(4, dtypes.uint32)
    src, dst = full[:4], full[4:5]
    half = src.q // 2
    coeffs = [-1, half, half + 1, src.q + 1]
    words = Poly(coeffs, src).node.from_rns()
    converted = Node(Op.TO_RNS, dst.dtype, src=(words,), arg=ToRnsArg(dst, from_rns_limb_count(src)))
    assert Poly(converted).tolist() == [x % dst.q for x in (-1, half, -half, 1)]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_from_rns_lowers_and_round_trips_wide_signed_coefficients(dtype):
    ring = mixed_prime_ring(8, dtype)[:3]
    half = ring.q // 2
    coeffs = [0, -1, half, half + 1, -half - 1, -(1 << 32), 1 << 100, -(1 << 180)]
    poly = Poly(coeffs, ring, device="python").realize()

    kernel = _output_kernel(Poly(poly.node.from_rns()))
    from_rns = PythonBackend().make_kernel(to_program(kernel, PythonRenderer()))
    assert from_rns.ring.storage_size == ring.n
    assert all(node.op is not Op.FROM_RNS for node, *_ in from_rns.program)
    assert poly.to_centered_list() == [(x + half) % ring.q - half for x in coeffs]


def test_from_rns_lowers_indexed_store():
    ring = RingSpec(4, (17, 97), dtypes.uint64)
    poly = Poly([1, -1, 0, 42], ring, device="python").realize().to(Device.DEFAULT).realize()
    linear, _ = schedule(Node.sink(poly.node.from_rns()))
    body = linear.src[-1].body
    out, value = body.src[0].src
    indexed = out.index(Node(Op.GIDX, dtypes.index)).store(value)
    dst = Node.new_buffer(Device.DEFAULT, ring.n, dtypes.uint32)
    run_kernel(body.replace(src=(indexed,)), [dst.buffer, poly.node.buffer])
    Device[Device.DEFAULT].synchronize()
    assert list(dst.buffer.as_typed_buffer()) == [1, 0xFFFFFFFF, 0, 42]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_lowered_from_rns_reads_unreduced_words_frombytes(dtype):
    ring = RingSpec(4, (17, 97), dtype)
    coeffs = [-1, 0, 48, 49]
    radix = 1 << (8 * dtype.itemsize)
    # Choose the largest word equal to each Montgomery residue modulo its prime.
    raw = b"".join((radix - 1 - (radix - 1 - x * radix) % q).to_bytes(dtype.itemsize, "little") for q in ring.moduli for x in coeffs)
    poly = Poly.frombytes(raw, ring=ring, device="python")
    assert poly.to_centered_list() == coeffs


def test_cuda_can_render_the_scheduled_from_rns_kernel():
    ring = mixed_prime_ring(8, dtypes.uint64)[:3]
    poly = Poly([1, -1] * (ring.n // 2), ring, device="python")
    ast = _output_kernel(Poly(poly.node.from_rns()))
    assert all(n.op is not Op.FROM_RNS for n in ast.toposort())
    source = render_cuda(ast)
    assert f"if (idx >= {ring.n}ULL) return;" in source


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("op, loops", [(Op.TO_RNS, 1), (Op.FROM_RNS, 6)])
def test_rns_lowering_loops_instead_of_growing_with_the_ring(dtype, op, loops):
    full = mixed_prime_ring(8, dtype)
    operations = []
    for ring in (full[:2], full):
        poly = Poly([ring.q, -ring.q] * (ring.n // 2), ring, device="python")
        kernel = _output_kernel(poly if op is Op.TO_RNS else Poly(poly.node.from_rns()))
        scalar = lower_kernel(kernel, CUDARenderer.supported_dtypes)
        # Equal constants share a node, so their number can differ between rings.
        constants = {n for n in scalar.toposort() if n.op is Op.CONST or (n.op is Op.CAST and n.src[0].op is Op.CONST)}
        operations.append(Counter(n.op for n in scalar.toposort() if n not in constants))
    assert operations[0][Op.RANGE] == loops
    assert operations[0] == operations[1]


@pytest.mark.parametrize("op", [Op.TO_RNS, Op.FROM_RNS])
def test_rns_reads_its_tables_from_buffers_so_rings_of_one_shape_share_a_kernel(op):
    full = mixed_prime_ring(8, dtypes.uint64)
    sources = []
    for ring in (full[3:6], full[4:7]):
        poly = Poly([1, -1] * (ring.n // 2), ring, device="python")
        linear, _ = schedule(Node.sink(poly.node if op is Op.TO_RNS else poly.node.from_rns()))
        call = lower_calls(linear).src[-1]
        assert call.inputs[2].buffer is Tables("python").ring(ring).primes
        assert all(n.op is not Op.CONST_ARRAY for n in call.src[0].toposort())
        sources.append(render_cuda(call.src[0]))
    assert sources[0] == sources[1]


@pytest.mark.requires_cuda
@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_cuda_executes_the_from_rns_lowering(dtype, cuda_device):
    ring = mixed_prime_ring(8, dtype)[:3]
    half = ring.q // 2
    coeffs = [0, -1, half, half + 1, -half - 1, -(1 << 32), 1 << 100, -(1 << 180)]
    poly = Poly(coeffs, ring, device=cuda_device.device)
    assert poly.to_centered_list() == [(x + half) % ring.q - half for x in coeffs]
