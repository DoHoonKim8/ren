from fractions import Fraction
from math import prod
from random import Random
import subprocess
from unittest.mock import patch

import pytest

from ren import tables
from ren.backends.c.compiler import CCompiler
from ren.backends.c.lowering import _source
from ren.backends.lowering import program
from ren.context import Context
from ren.device import Device
from ren.dtype import dtypes
from ren.engine.codegen import lower_calls, to_program
from ren.engine.compile import compile_linear
from ren.engine.realize import link_linear, run_linear
from ren.ir import AxisType, Op
from ren.ir.node import KernelInfo, Node
from ren.ir.ranges import split_work_range
from ren.poly import Poly
from ren.polydist import DiscreteGaussian, SparseTernary, Ternary, UniformBounded, UniformModQ
from ren.random import ChaChaRng
from ren.ring import Domain

from tests.utils import _ring, eval_scalar, mixed_prime_ring, neg_convolve_naive, rand_int_arr, schedule_for

pytestmark = pytest.mark.skipif(not CCompiler().is_available(), reason="requires a C compiler")


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("n,k", [(1, 1), (2, 3), (16, 4), (256, 2), pytest.param(65536, 4, marks=pytest.mark.slow)])
@pytest.mark.parametrize("inverse", [False, True])
def test_generated_ntt_matches_handwritten(dtype, n, k, inverse):
    bits = dtype.itemsize * 8
    ring = _ring(n, [bits - 1] * k, dtype=dtype)
    raw = bytearray(Random(2027).randbytes(ring.nbytes))
    for i, p in enumerate(ring.moduli):
        for j, value in enumerate([(1 << bits) - 1, p + 1, p, p - 1, 0, 1][:n]):
            offset = (i * n + j) * dtype.itemsize
            raw[offset : offset + dtype.itemsize] = value.to_bytes(dtype.itemsize, "little")
    x = Poly.frombytes(raw, ring=ring, domain=Domain.NTT if inverse else Domain.COEFF, device="c").realize()
    result = x.intt() if inverse else x.ntt()
    (call,) = lower_calls(schedule_for(result.node)).src
    assert call.body.op is Op.SINK
    loops = [node for node in call.body.toposort() if node.op is Op.RANGE]
    assert sum(loop.axis_type is AxisType.WEAK for loop in loops) == 1
    assert sum(loop.axis_type is AxisType.LOOP for loop in loops) == (5 if inverse else 4)
    assert all(node.op is not Op.BUFFER for node in call.body.toposort())

    rt = tables.ring(ring)
    dst = Node.new_buffer("c", ring.storage_size, dtype)
    factors = (rt.ntt_psis_inv, rt.n_inv) if inverse else (rt.ntt_psis,)
    args = (x.node.base, dst, rt.primes, rt.mont_p_inv, *factors)
    source, suffix = _source(ring, "ntt.c")
    reference = program(source, f"{'intt' if inverse else 'ntt'}_{suffix}", args, outs=(1,))
    run_linear(link_linear(compile_linear(Node.linear(reference))))
    assert result.realize().tobytes() == bytes(dst.buffer.as_buffer())
    assert x.tobytes() == raw


@pytest.mark.parametrize("inverse", [False, True])
def test_generated_ntt_initializes_and_stays_in_each_prime_row(inverse):
    ring = _ring(8, [31, 30, 29])
    x = Poly.frombytes(bytes(ring.nbytes), ring=ring, domain=Domain.NTT if inverse else Domain.COEFF, device="c").realize()
    (call,) = lower_calls(schedule_for((x.intt() if inverse else x.ntt()).node)).src
    prime, _ = split_work_range(call.body)
    assert prime is not None and prime.src[0].const_val == len(ring.moduli)
    init = call.body.stores[0].src[0]
    dst = init.src[0]
    assert dst.op is Op.PARAM

    def addresses(index):
        loop = next((n for n in index.toposort() if n.op is Op.RANGE), None)
        if loop is None:
            yield index.const_val
        else:
            for i in range(loop.src[0].const_val):
                yield from addresses(index.substitute({loop: Node.const(i, dtypes.index)}))

    for p in range(len(ring.moduli)):
        row = set(range(p * ring.n, (p + 1) * ring.n))
        for ptr in call.body.toposort():
            if ptr.op is Op.INDEX and ptr.src[0].base is dst:
                touched = set(addresses(ptr.src[1].substitute({prime: Node.const(p, dtypes.index)})))
                assert touched == row if ptr is init else touched <= row


def test_native_calls():
    src, dst = (Node.new_buffer("c", 4, dtypes.uint32) for _ in range(2))
    src.buffer.copyin(memoryview(b"0123456789abcdef"))
    x, y = Node.param(0, src), Node.param(1, dst)
    value = Node.native("abs", dtypes.int32).call(Node.const(-7, dtypes.int32))
    store = y.index(Node.const(3, dtypes.index)).store(value.cast(dtypes.uint32))
    i = Node.range(3, 0)
    src_addr, dst_addr = x.index(i + 1).getaddr(), y.after(store).index(i).getaddr()
    copy = Node.inline("__builtin_memcpy((void *){0}, (void *){1}, 4)").call(dst_addr, src_addr)
    # Only the explicit check stops the program before the last store.
    check = Node.inline("if ({0}) return {0}").call(value)
    final = y.index(Node.const(0, dtypes.index)).store(Node.const(0, dtypes.uint32))
    sink = Node.sink(copy.end(i), check, final).replace(dtype=dtypes.int32, arg=KernelInfo("c", name="submit"))
    program = to_program(Node(Op.PROGRAM, src=(sink,)), Device.renderer_for("c"))
    with pytest.raises(RuntimeError, match="submit failed with status 7"):
        run_linear(Node.linear(program.call(src, dst)))
    assert bytes(dst.buffer.as_buffer())[:12] == b"456789abcdef"
    assert dst.buffer.as_buffer().cast("I")[3] == 7


def test_shared_table_view_links_on_each_consuming_device():
    ring = _ring(16, [27] * 3)
    primes = tables.ring(ring).primes
    coeffs = list(range(ring.n))
    x, y = (Poly(coeffs, ring[1:], device=device) for device in ("c", "python"))
    body, bindings = x.export(y)
    linear = Poly.compile(body)
    view = tables.ring(ring[1:]).primes
    assert view.storage_base is primes
    assert {call.device for call in linear.src if view in call.inputs} == {"c", "python"}

    linked = link_linear(linear, bindings)
    again = link_linear(linear, bindings)
    for before, first, second in zip(linear.src, linked.src, again.src, strict=True):
        if view in before.inputs:
            slot = before.inputs.index(view)
            assert first.inputs[slot].device == before.device
            assert first.inputs[slot].storage_base is second.inputs[slot].storage_base
    run_linear(linked)
    assert list(x) == list(y) == coeffs


def test_compile_one_library_for_two_entry_points_without_disk_cache(tmp_path):
    compiler = CCompiler()
    source = "void first(void) {}\nvoid second(void) {}"
    cache_dir = tmp_path / "cache"
    with Context(CCACHE=0, CACHE_DIR=str(cache_dir)), patch("subprocess.run", wraps=subprocess.run) as cc:
        compiler.compile(source, "first")
        compiler.compile(source, "second")
    assert cc.call_count == 1
    assert not cache_dir.exists()


def _bitreverse(x: Node, bits: int) -> Node:
    return Node(Op.BITREVERSE, dtypes.index, (x.cast(dtypes.index),), bits).cast(x.dtype)


@pytest.mark.parametrize(
    "dtype, build, expected",
    [
        (dtypes.uint32, lambda x, y: (x < y).where(x * y + x, x - y), lambda x, y: x * y + x if x < y else x - y),
        (dtypes.uint64, lambda x, y: (x < y).where(x * y + x, x - y), lambda x, y: x * y + x if x < y else x - y),
        (dtypes.uint64, lambda x, y: ((x.cast(dtypes.uint128) * y.cast(dtypes.uint128)) >> 64).cast(dtypes.uint64), lambda x, y: (x * y) >> 64),
        (dtypes.uint64, lambda x, y: _bitreverse(x, 10) + y, lambda x, y: (int(f"{x:064b}"[::-1], 2) >> 54) + y),
        (dtypes.uint32, lambda _, y: y + y, lambda _, y: 2 * y),
    ],
    ids=["select-uint32", "select-uint64", "uint128-product", "bitreverse", "sparse-slots"],
)
def test_scalar_kernel(dtype, build, expected):
    bits = dtype.itemsize * 8
    edges = [0, 1, (1 << bits) - 1]
    a = edges + rand_int_arr(size=61, bound=1 << bits)
    b = edges[::-1] + rand_int_arr(size=61, bound=1 << bits)
    with Device.scope("c"):
        out = eval_scalar(build, [a, b], dtype)
    assert out == [expected(x, y) & ((1 << bits) - 1) for x, y in zip(a, b)]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_signed_rns_round_trip(dtype):
    ring = mixed_prime_ring(4, dtype)
    coeffs = [0, -1, 1 << 32, -(1 << 100)]
    assert Poly(coeffs, ring, device="c").to_centered_list() == coeffs


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_poly_sum(dtype):
    ring = mixed_prime_ring(16, dtype)
    a, b = rand_int_arr(size=16, bound=1 << 20), rand_int_arr(size=16, bound=1 << 20)
    total = Poly(a, ring, device="python").to("c") + Poly(b, ring, device="python").to("c")
    assert total.to("python").tolist() == [(x + y) % ring.q for x, y in zip(a, b)]


def test_long_sum():
    ring = _ring(4, [50])
    polys = [Poly([i, 1, 0, -1], ring, device="c").realize() for i in range(300)]
    assert sum(polys[1:], polys[0]).to_centered_list() == [sum(range(300)), 300, 0, -300]


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_from_rns(dtype):
    ring = mixed_prime_ring(4, dtype)[:3]
    half = ring.q // 2
    coeffs = [-half, -1, 0, half]
    poly = Poly(coeffs, ring, device="python").realize().to("c")
    assert poly.to_centered_list() == coeffs


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_poly_product(dtype):
    ring = mixed_prime_ring(16, dtype)
    a, b = rand_int_arr(size=16, bound=ring.q), rand_int_arr(size=16, bound=ring.q)
    product = Poly(a, ring, device="c") * Poly(b, ring, device="c")
    assert product.tolist() == neg_convolve_naive(a, b, n=16, q=ring.q)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_random(dtype):
    def draw(dist):
        return Poly.rand(dist, mixed_prime_ring(64, dtype), device="c").to_centered_list()

    assert set(draw(Ternary(64))) <= {-1, 0, 1}
    assert sorted(map(abs, draw(SparseTernary(64, 8)))) == [0] * 56 + [1] * 8
    assert set(draw(UniformBounded(64, 5))) <= set(range(-5, 6))


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize(
    "dist",
    [
        Ternary(64),
        SparseTernary(64, 16),
        UniformBounded(64, 10),
        UniformModQ(64),
        DiscreteGaussian(64, Fraction(16, 5)),
        DiscreteGaussian(64, Fraction(1 << 130)),
    ],
    ids=["ternary", "sparse-ternary", "uniform-bounded", "uniform-mod-q", "gaussian", "wide-gaussian"],
)
def test_random_matches_python(dtype, dist):
    ring = mixed_prime_ring(64, dtype)
    seed = bytes(range(ChaChaRng.seed_size))
    expected, actual = (Poly.rand(dist, ring, rng=ChaChaRng(device, seed)) for device in ("python", "c"))
    assert list(actual) == list(expected)


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
@pytest.mark.parametrize("select", [lambda m: m[2:4], lambda m: m[1:5]], ids=["quotient", "mixed"])
def test_rescale(dtype, select):
    ring = mixed_prime_ring(16, dtype)
    moduli, target = ring.moduli[:4], select(ring.moduli)
    removed = prod(p for p in moduli if p not in target)
    added = prod(p for p in target if p not in moduli)
    coeffs = [0, 1, removed // 2, removed // 2 + 1, prod(moduli) - 1, *rand_int_arr(size=11, bound=prod(moduli))]
    rescaled = Poly(coeffs, ring[:4], device="c").rescale(target)
    assert rescaled.tolist() == [(2 * c * added + removed) // (2 * removed) % prod(target) for c in coeffs]
