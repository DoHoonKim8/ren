from fractions import Fraction
import shlex
import struct
import subprocess

import pytest

import ren
from ren import tree
from ren.backends.c.compiler import CCompiler
from ren.ckks import decrypt, encode, encrypt, keygen
from ren.context import getenv
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Node
from ren.poly import Poly
from ren.polydist import DiscreteGaussian
from ren.random import ChaChaRng, runtime_seed
from tests.ckks.params import small_params
from tests.utils import mixed_prime_ring


CC = shlex.split(getenv("CC", "cc"))
pytestmark = pytest.mark.skipif(not CCompiler().is_available(), reason="requires a C compiler")


def _build(tmp_path, fn, *args, outputs=1, **kwargs):
    for name, source in ren.export(fn, *args, name="test", **kwargs).items():
        (tmp_path / name).write_text(source)
    inputs = len(tree.collect(args, kwargs, leaf=(Poly, Node)))
    count = inputs + outputs
    sizes = ", ".join(f"ren_test_slot{i}_bytes" for i in range(count))
    (tmp_path / "caller.c").write_text(f"""
#include "test.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {{
  size_t sizes[] = {{{sizes}}};
  void *slots[{count}], *scratch = malloc(ren_test_scratch_bytes);
  for (int i = 0; i < {count}; i++) slots[i] = malloc(sizes[i]);
  for (;;) {{
    {" ".join(f"if (!fread(slots[{i}], sizes[{i}], 1, stdin)) return 0;" for i in range(inputs))}
    ren_test(slots, scratch);
    {" ".join(f"if (!fwrite(slots[{i}], sizes[{i}], 1, stdout)) return 1;" for i in range(inputs, count))}
  }}
}}
""")
    subprocess.run([*CC, "-std=c11", "-O2", "-Werror=incompatible-pointer-types", "caller.c", "test.c", "-o", "caller"], cwd=tmp_path, check=True)

    def run(data):
        return subprocess.run(["./caller"], cwd=tmp_path, input=data, stdout=subprocess.PIPE, check=True).stdout

    return run


@pytest.mark.parametrize("dtype", [dtypes.uint32, dtypes.uint64])
def test_random_draws_match_python(tmp_path, dtype):
    ring = mixed_prime_ring(16, dtype)

    def draw(rng=None):
        return (
            Poly.ternary(ring, rng=rng),
            Poly.sparse_ternary(ring, h=5, rng=rng),
            Poly.uniform_on_interval(ring, bound=1 << 40, rng=rng),
            Poly.uniform(ring, rng=rng),
            Poly.rand(DiscreteGaussian(ring.n, Fraction(16, 5)), ring, rng=rng),
            Poly.rand(DiscreteGaussian(ring.n, Fraction(1 << 130)), ring, rng=rng),
        )

    def sample(seed):
        with runtime_seed(seed):
            return draw()

    run = _build(tmp_path, sample, Node.new_buffer("c", ChaChaRng.key_words, dtypes.uint32), outputs=6)
    seeds = (bytes(range(32)), bytes(range(1, 33)))
    expected = b"".join(p.tobytes() for seed in seeds for p in draw(ChaChaRng("python", seed)))
    assert run(b"".join(seeds)) == expected


def test_decrypt(tmp_path):
    def sample(message):
        with Device.scope("python"):
            keys = keygen(small_params())
            assert keys.sk is not None
            with keys.context():
                return encrypt(encode([message], msg_bound=10)).realize(), keys.sk.realize()

    ct, secret = sample(1)
    run = _build(tmp_path, decrypt, ct, secret=secret)

    data, expected = bytearray(), bytearray()
    for message in (2, 3):
        ct, secret = sample(message)
        for p in (ct.a, ct.b, secret):
            data.extend(p.tobytes())
        expected.extend(decrypt(ct, secret=secret).m.tobytes())
    assert run(data) == expected


def test_raw_coefficients_and_polynomial(tmp_path):
    ring = mixed_prime_ring(16)
    x = Poly(list(range(16)), ring, device="c").realize()
    words = Node.new_buffer("c", ring.n, dtypes.uint32)

    def add(p, coefficients):
        return p + Poly(Node.coeffs_to_rns(coefficients, ring, 1))

    run = _build(tmp_path, add, x, words)
    values = list(range(-8, 8))
    assert run(x.tobytes() + struct.pack("<16i", *values)) == (x + Poly(values, ring, device="c")).tobytes()


def test_multiple_ring_specializations(tmp_path):
    ring = mixed_prime_ring(16)
    x, y = (Poly(list(range(16)), r, device="python").realize() for r in (ring, ring[1:]))

    def square_add(p):
        return (p * p + p).realize().intt()

    run = _build(tmp_path, lambda a, b: (square_add(a), square_add(b)), x, y, outputs=2)
    expected = b"".join(square_add(p).tobytes() for p in (x, y))
    assert run(x.tobytes() + y.tobytes()) == expected


def test_chained_rescales(tmp_path):
    ring = mixed_prime_ring(16)
    moduli = ring.moduli
    x = Poly([i * moduli[0] for i in range(ring.n)], ring[:4], device="python").realize()

    def rescale(p):
        return p.rescale(moduli[1:4]).rescale(moduli[2:5])

    run = _build(tmp_path, rescale, x)
    assert run(x.tobytes()) == rescale(x).tobytes()


def test_view_of_temporary(tmp_path):
    ring = mixed_prime_ring(16)
    x = Poly(list(range(16)), ring).realize()
    run = _build(tmp_path, lambda p: p.ntt().to_quotient_ring(ring[1:]), x)
    assert run(x.tobytes()) == x.ntt().to_quotient_ring(ring[1:]).tobytes()


def test_closed_over_buffer():
    ring = mixed_prime_ring(16)
    x = Poly(list(range(16)), ring, device="c").realize()
    with pytest.raises(ValueError, match="explicit export arguments"):
        ren.export(lambda arg: (arg + 1, x), x, name="closed")


def test_precomputed_polynomial(tmp_path):
    ring = mixed_prime_ring(16)
    weight = Poly(list(range(16)), ring).ntt().realize()
    fixed = Poly(Node.table(ring.dtype, weight.tobytes()).as_ring(ring, weight.domain))
    x = Poly([2] * 16, ring, device="python").realize()
    run = _build(tmp_path, lambda p: (p * fixed).intt(), x)
    assert run(x.tobytes()) == (x * weight.to("python")).intt().tobytes()


def test_link_exports(tmp_path):
    ring = mixed_prime_ring(16, dtypes.uint32)

    def sample_square(seed):
        with runtime_seed(seed):
            x = Poly.ternary(ring).ntt()
            return x * x

    def square(x):
        return (x * x).intt()

    # The public ren_mod_add_u32 must coexist with the private mod_add_u32.
    def mod_add_u32(x):
        return (x + x).intt()

    seed = bytes(range(32))
    key = ChaChaRng(Device.DEFAULT, seed).key
    x = sample_square(key).realize()
    files = ren.export({"sample_square": (sample_square, (key,)), "square": (square, (x,))}, name="ops")
    files.update(ren.export(mod_add_u32, x))
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    (tmp_path / "main.c").write_text("""
#include "ops.h"
#include "mod_add_u32.h"
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  void *seed = malloc(ren_ops_sample_square_slot0_bytes);
  if (!fread(seed, ren_ops_sample_square_slot0_bytes, 1, stdin)) return 1;
  void *x = malloc(ren_ops_sample_square_slot1_bytes), *y = malloc(ren_ops_square_slot1_bytes);
  ren_ops_sample_square((void *[]){seed, x}, malloc(ren_ops_sample_square_scratch_bytes));
  ren_ops_square((void *[]){x, y}, malloc(ren_ops_square_scratch_bytes));
  return !fwrite(y, ren_ops_square_slot1_bytes, 1, stdout);
}
""")
    subprocess.run([*CC, "-std=c11", "-Werror=unused-function", "main.c", "ops.c", "mod_add_u32.c", "-o", "caller"], cwd=tmp_path, check=True)
    result = subprocess.run(["./caller"], cwd=tmp_path, input=seed, stdout=subprocess.PIPE, check=True)
    assert result.stdout == square(x).tobytes()
