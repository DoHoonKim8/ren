"""Insert modular reductions in indexed kernels and lower them to scalar operations."""

from collections.abc import Iterable, Sequence

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import GroupOp, Node, Op
from ren.ir.ranges import split_work_ranges
from ren.montgomery import context
from ren.ring import RingSpec


def _max_safe_bound(ring: RingSpec) -> int:
    max_prime_bits = max(p.bit_length() for p in ring.moduli)
    coeff_bits = ring.dtype.itemsize * 8
    return max(2, 1 << (coeff_bits - max_prime_bits - 1))


def _add_bounds(nodes: Iterable[Node]) -> dict[Node, int]:
    """Count the residues in each sum before inserting reductions."""
    bounds: dict[Node, int] = {}
    for n in nodes:
        if n.op is Op.ADD:
            a, b = n.src
            bounds[n] = bounds.get(a, 1) + bounds.get(b, 1)
    return bounds


def insert_mod_reductions(body: Node) -> Node | None:
    """Keep partial sums unreduced while they fit in one word. Index arithmetic stays unchanged."""
    if body.op is Op.LINEAR:
        return body
    if body.op is not Op.SINK or body.arg is None or body.src[0].op is not Op.END:
        return None

    nodes = body.toposort(gate=lambda n: n.op is not Op.INDEX and n.dtype not in (dtypes.index, dtypes.bool))
    ring = body.arg.ring
    limit = _max_safe_bound(ring) if ring is not None else 0
    bounds = _add_bounds(nodes) if ring is not None else {}
    values: dict[Node, Node] = {}

    def canonical(x: Node) -> Node:
        return Node(Op.MOD_REDUCE, ring.dtype, src=(x,))

    def read(x: Node) -> Node:
        return x.load() if x.op is Op.INDEX else values.get(x, x)

    def reduce_sum(x: Node) -> Node:
        value = read(x)
        return canonical(value) if x in bounds else value

    def lower(n: Node) -> Node:
        if n.op is Op.STORE:
            dst, value = n.src
            return dst.store(reduce_sum(value))
        if ring is None or n.op in {Op.SINK, Op.END}:
            return n.replace(src=tuple(map(read, n.src)))
        if n.op is Op.CONST:
            return canonical(n)
        operand = read if n.op is Op.ADD and bounds[n] <= limit else reduce_sum
        value = n.replace(dtype=ring.dtype, src=tuple(map(operand, n.src)))
        return canonical(value) if n.op in GroupOp.ReducedInputs else value

    for n in nodes:
        values[n] = lower(n)
    return values[body]


def mod_add(a: Node, b: Node, p: Node) -> Node:
    """Add two residues modulo p. Their sum fits in one word when p < 2^(word_bits - 1)."""
    s = a + b
    return (s < p).where(s, s - p)


def mod_sub(a: Node, b: Node, p: Node) -> Node:
    """Return a word congruent to a - b for b < p, canonical when a < p as well.

    For an unreduced word a >= p the selected branch is always a - b, which fits in a word.
    """
    return (a < b).where(a + p - b, a - b)


def mont_reduce(product: Node, p: Node, p_inv: Node, *, lazy: bool = False) -> Node:
    """product / R mod p for product < p*R, p < R/2. Lazy results are below 2p."""
    word, wide = p.dtype, product.dtype
    correction = product.cast(word) * p_inv
    total = product + correction.cast(wide) * p.cast(wide)
    r = (total >> (word.itemsize * 8)).cast(word)
    return r if lazy else (r < p).where(r, r - p)


def mont_mul(a: Node, b: Node, p: Node, p_inv: Node, *, lazy: bool = False) -> Node:
    """a * b / R mod p for a*b < p*R and p < R/2, where R = 2^word_bits."""
    # Order the operands so a*b and b*a share one product within the kernel.
    if b.tuplize < a.tuplize:
        a, b = b, a
    wide = dtypes.uint64 if a.dtype is dtypes.uint32 else dtypes.uint128
    return mont_reduce(a.cast(wide) * b.cast(wide), p, p_inv, lazy=lazy)


def lower_modular(nodes: Sequence[Node]) -> Node:
    ring = nodes[-1].arg.ring
    lowered: dict[Node, Node] = {}
    (idx,), _ = split_work_ranges(nodes[-1])
    limb = idx >> (ring.n.bit_length() - 1)

    def table(values: tuple[int, ...]) -> Node:
        if len(set(values)) == 1:
            return Node.const(values[0], ring.dtype)
        return Node(Op.CONST_ARRAY, ring.dtype, arg=values).index(limb).load()

    p = table(ring.moduli)
    contexts = tuple(context(ring.dtype, q) for q in ring.moduli)
    p_inv = table(tuple(c.p_inv for c in contexts))

    def reduced(x: Node) -> Node:
        return lowered[x] if x.base.op in {Op.LOAD, Op.MOD_REDUCE} else lowered[x] % p

    # Match the original operands so their reductions are still visible.
    expand = rules([
        (pat.c.const(), lambda c: table(tuple(c.arg * ctx.radix % ctx.modulus for ctx in contexts))),
        (pat.a + pat.b, lambda a, b: mod_add(reduced(a), reduced(b), p)),
        (pat.a - pat.b, lambda a, b: mod_sub(reduced(a), reduced(b), p)),
        (pat.a * pat.b, lambda a, b: mont_mul(reduced(a), reduced(b), p, p_inv)),
        (-pat.a, lambda a: mod_sub(Node.const(0, ring.dtype), reduced(a), p)),
    ])
    for n in nodes:
        if n.op is Op.MOD_REDUCE:
            (x,) = n.src
            value = expand.match(x)
            lowered[n] = value if value is not None else reduced(x).cast(ring.dtype)
        else:
            lowered[n] = n.replace(src=tuple(lowered[s] for s in n.src)) if n.src else n
    return lowered[nodes[-1]]
