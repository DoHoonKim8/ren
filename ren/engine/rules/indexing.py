from ren import tables
from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import AxisType, GroupOp, Node, Op
from ren.ring import Domain


def index_offset(node: Node, idx: Node, n: int) -> int | None:
    """Constant offset from the output index, aligned to an RNS limb."""
    if node is idx:
        return 0
    if node.op is not Op.ADD or node.src[0] is not idx:
        return None
    offset = node.src[1].const_val
    return offset if offset is not None and offset >= 0 and offset % n == 0 else None


def _read(value: Node, idx: Node) -> Node:
    x = value.unwrap(Op.AS_RING)
    if x.op is not Op.CONST:
        return x.index(idx)
    if value.domain is Domain.COEFF:
        ring, _ = value.arg
        return (idx & (ring.n - 1)).eq(0).where(x, 0)
    return x


def _permute(auto: Node, idx: Node, k: int) -> tuple[Node, Node | None]:
    """Map one coordinate under X -> X^k and return the coefficient sign bit."""
    ring = auto.ring
    assert ring is not None
    n = ring.n
    i = idx & (n - 1)
    base = idx - i
    if auto.domain is Domain.COEFF:
        # X^n = -1, so the upper half of the exponents changes sign.
        exp = i * k
        return base + (exp & (n - 1)), exp & n

    # NTT coordinates enumerate odd powers in bit-reversed order.
    bits = n.bit_length() - 1
    rev = Node(Op.BITREVERSE, dtypes.index, src=(i,), arg=bits)
    exp = ((rev * 2 + 1) * pow(k, -1, 2 * n)) & (2 * n - 1)
    return base + Node(Op.BITREVERSE, dtypes.index, src=(exp // 2,), arg=bits), None


def _signed_read(auto: Node, idx: Node, sign: Node | None) -> Node:
    value = _read(auto.src[0], idx)
    return value if sign is None else sign.eq(0).where(value, -value)


def _index_rotate(n: Node, x: Node, idx: Node) -> Node:
    assert n.ring is not None
    factors = tables.ring(n.ring).rotation_factors(n.arg)
    return _read(x, idx) * factors.index(idx)


def _index_quotient_store(target: Node, conversion: Node, x: Node) -> Node | None:
    src, dst = x.ring, conversion.arg.ring
    if src is None or conversion.view_offset is not None or not dst.is_quotient_of(src):
        return None
    indices = Node(Op.CONST_ARRAY, dtypes.uint32, arg=tuple(src.moduli.index(p) for p in dst.moduli))
    idx = Node.range(dst.storage_size, 0, AxisType.WEAK)
    limb = indices.index(idx // dst.n).load().cast(dtypes.index)
    value = x.index(limb * dst.n + idx % dst.n)
    return target.index(idx).store(value).end(idx)


def _add_range(target: Node, value: Node) -> Node | None:
    # Quotient views stay fused with the expression that produces them.
    base = value.base
    if value.has_buffer_identity or base.op in {Op.RANDOM, Op.COPY} or (base.op in GroupOp.Conversion and base.view_offset is None):
        return None
    idx = Node.range(target.base.size, 0, AxisType.WEAK)
    if value.op is Op.AUTOMORPHISM:
        dst, sign = _permute(value, idx, value.arg)
        return target.index(dst).store(_signed_read(value, idx, sign)).end(idx)
    return target.index(idx).store(_read(value, idx)).end(idx)


def _index_view(view: Node, x: Node, idx: Node) -> Node | None:
    if (offset := view.view_offset) is None:
        return None
    return _read(x, idx + offset if offset else idx)


# Push each output index through the expression while the storage identities are still shared.
indexify = rules([
    (pat.target.store(pat.conversion(Op.TO_RING, pat.x)), _index_quotient_store),
    (pat.n(Op.ROTATE, pat.x).index(pat.idx), _index_rotate),
    (pat(GroupOp.Defines | {Op.BUFFER_VIEW}).unwrap(Op.AS_RING, outer="target").store(pat.value), _add_range),
    (pat.view(Op.TO_RING, pat.x).index(pat.idx), _index_view),
    # A constant factor scales every coefficient, even in the coefficient domain.
    (pat(Op.MUL, [pat.x, pat(Op.AS_RING, pat.c(Op.CONST))]).index(pat.idx), lambda x, c, idx: _read(x, idx) * c),
    (pat.n(GroupOp.Elementwise).index(pat.idx), lambda n, idx: n.replace(src=tuple(_read(s, idx) for s in n.src))),
])
