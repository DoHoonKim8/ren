from ren.engine.pattern import RuleSet, pat, rules
from ren.ir import GroupOp, Node, Op
from ren.ring import RingSpec


def _is_view_over_compute(n: Node) -> bool:
    return n.view_offset is not None and not n.has_buffer_identity


def _max_safe_bound(ring: RingSpec) -> int:
    max_prime_bits = max(p.bit_length() for p in ring.moduli)
    coeff_bits = ring.dtype.itemsize * 8
    return max(2, 1 << (coeff_bits - max_prime_bits - 1))


def _add_bounds(body: Node) -> dict[Node, int]:
    """Count unreduced terms before inserting reductions. Views preserve the count."""
    bounds: dict[Node, int] = {}
    for n in body.toposort():
        if n.op is Op.ADD:
            bounds[n] = sum(bounds.get(s.base, 1) for s in n.src)
        elif n.view_offset is not None:
            bounds[n] = bounds.get(n.src[0].base, 1)
    return bounds


def lower_ring(body: Node) -> RuleSet:
    """Insert modular reductions before indexing polynomial expressions.

    Multiplication treats a constant factor as a scalar. Other uses of the
    same constant keep their polynomial meaning until indexing.

    Inserts MOD_REDUCE between a parent and child when:
      - The child is SUB/NEG/MUL (always need reduced inputs)
      - The parent is SUB/NEG/MUL (inputs to these must be reduced)
      - A STORE's value operand (slot 1)
      - An ADD would overflow without reducing a partial sum

    Skips nodes that are already reduced or inherently canonical (BUFFER, LOAD, CONST,
    conversion ops).

    Example:
        MUL(ADD(a, b), c)
      -> MUL(MOD_REDUCE(ADD(a, b)), MOD_REDUCE(c))
    """
    bounds = _add_bounds(body)

    def reduce_edge(parent: Node, child: Node, src_idx: int) -> Node:
        ring = child.ring
        if ring is None:
            return child
        child_base = child.base
        if (
            child_base.op in GroupOp.Defines
            or child_base.op in {Op.MOD_REDUCE, Op.CONST, Op.RANDOM, Op.BUFFER_VIEW, Op.LOAD}
            or (child_base.op in GroupOp.Conversion and not _is_view_over_compute(child_base))
        ):
            return child

        should_reduce = (
            (child_base.op in GroupOp.ReducedInputs and parent.op is not Op.MOD_REDUCE)
            or (parent.op in GroupOp.ReducedInputs)
            or (parent.op is Op.STORE and src_idx == 1)
            or (parent.op is Op.ADD and bounds.get(child_base, 1) > 1 and bounds.get(parent, 1) > _max_safe_bound(ring))
        )

        if not should_reduce:
            return child

        if _is_view_over_compute(child_base):
            src = child_base.src[0]
            if src.base.op is Op.MOD_REDUCE:
                return child
            src_ring = src.ring
            assert src_ring is not None, f"view-over-compute source missing ring for {child_base.op}"
            return child_base.replace(src=(src.base.mod_reduce(src_ring), *child_base.src[1:]))

        return child_base.mod_reduce(ring)

    def lower_node(n: Node) -> Node | None:
        src = n.inputs
        if not src:
            return None
        new_src = tuple(reduce_edge(n, s, i) for i, s in enumerate(src))
        return n.replace(src=(n.body, *new_src) if n.op is Op.CALL else new_src)

    return rules([
        (
            pat.n(Op.MUL, [pat.x, pat.c(Op.AS_RING, pat(Op.CONST))]),
            lambda n, x, c: n.replace(src=(x, c.src[0].mod_reduce(c.ring))),
        ),
        (pat.n(), lower_node),
    ])
