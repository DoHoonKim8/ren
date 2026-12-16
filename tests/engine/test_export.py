import pytest

import ren
from ren.poly import Poly
from tests.utils import large_prime_ring


def test_export_shared_capture_across_calls():
    ring = large_prime_ring(4)
    x, weight, replacement = (Poly([i] * ring.n, ring).realize() for i in (1, 2, 5))

    @ren.function
    def add_weight(a):
        return a + weight

    a, b = add_weight(x), add_weight(x + 1)
    body, bindings = a.export(b)
    assert bindings.count(weight.node.base) == 1
    assert set(bindings).isdisjoint(body.toposort(enter_calls=True))
    compiled = Poly.compile(body)
    Poly.run(compiled, bindings)
    assert a.tolist() == [3] * ring.n
    assert b.tolist() == [4, 3, 3, 3]
    rebound = tuple(replacement.node.base if n is weight.node.base else n for n in bindings)
    Poly.run(compiled, rebound)
    assert a.tolist() == [6] * ring.n
    assert b.tolist() == [7, 6, 6, 6]


def test_exported_output_requires_execution_before_reading():
    ring = large_prime_ring(4)
    x = Poly([3] * ring.n, ring).realize()
    y = x + x
    body, bindings = y.export()
    with pytest.raises(RuntimeError, match=r"Poly\.run"):
        y.realize()
    with pytest.raises(RuntimeError, match=r"Poly\.run"):
        y.tolist()
    Poly.run(Poly.compile(body), bindings)
    assert y.tolist() == [6] * ring.n


def test_export_rebinds_shared_input_view():
    ring = large_prime_ring(4)
    x, new = (Poly([v] * ring.n, ring).realize() for v in (1, 2))
    view = x.to_quotient_ring(ring[1:3])
    out, projected = x + 1, view + 1
    body, bindings = out.export(projected)
    rebound = tuple(new.node.base if n is x.node.base else n for n in bindings)
    Poly.run(Poly.compile(body), rebound)
    assert out.tolist() == projected.tolist() == [3, 2, 2, 2]


def test_run_requires_matching_bindings():
    x = Poly([1] * 8, large_prime_ring(8)).realize()
    smaller = Poly([1] * 4, large_prime_ring(4)).realize()
    body, bindings = (x + 1).export()
    compiled = Poly.compile(body)
    rebound = tuple(smaller.node.base if n is x.node.base else n for n in bindings)
    with pytest.raises(ValueError, match="external slot"):
        Poly.run(compiled, rebound)
    with pytest.raises(ValueError, match="external slot"):
        Poly.run(compiled, ())


@pytest.mark.parametrize("decorate, reason", [(ren.jit, "during JIT capture"), (ren.function, "while tracing a ren.function")])
def test_tracing_rejects_direct_run(decorate, reason):
    ring = large_prime_ring(4)

    @decorate
    def twice(x):
        y = x + x
        body, bindings = y.export()
        Poly.run(Poly.compile(body), bindings)
        return y

    with pytest.raises(RuntimeError, match=rf"Poly\.run\(\) {reason}"):
        twice(Poly([1] * ring.n, ring))
