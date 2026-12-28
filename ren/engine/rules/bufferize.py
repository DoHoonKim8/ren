from collections import Counter
from collections.abc import Iterator

from ren.engine.pattern import pat, rewrite, rules
from ren.ir import GroupOp, Op
from ren.ir.node import Node
from ren.ring import Domain


def _realize_conversion(n: Node) -> Iterator[Node]:
    if n.view_offset is None:
        yield n
        # Conversion kernels read their inputs from buffers, even when an input is constant.
        yield from (s for s in n.src if s.base.op not in GroupOp.AlwaysRealized - {Op.CONST})


_output_store = rules([
    (
        pat.out(
            Op.AFTER,
            (pat.dst(Op.AS_RING, (pat(GroupOp.Defines),)), pat.dst.store(pat.value)),
        ).unwrap((Op.AS_RING, Op.BUFFER_VIEW)),
        lambda out, dst, value: (out, dst, value),
    ),
])


_collect_realize = rules([
    (pat(Op.BUFFERIZE, pat.x), lambda x: (x,) if x.base.op not in GroupOp.AlwaysRealized else None),
    (pat.n(GroupOp.Conversion | {Op.AUTOMORPHISM, Op.COPY}), _realize_conversion),
    (pat.n(Op.CONTIGUOUS), lambda n: (n,)),
    (pat.n(Op.AS_RING, pat(Op.RANDOM)), lambda n: (n,)),
    (pat.n(Op.AFTER), lambda n: (n.src[0],) if n._device is not None and n.src[0].base.op not in GroupOp.AlwaysRealized else None),
    (pat.n(Op.CALL), lambda n: (s for s in n.inputs if s.base.op is not Op.BUFFERIZE and not s.has_buffer_identity)),
])


def bufferize(root: Node) -> Node:
    """Mark values that need buffers, choose their devices, and reuse output buffers where possible.

    In STORE(dst, ADD(NTT(x), y)), NTT needs a buffer. Materialize x first
    if it has no buffer for NTT to read. ADD writes directly to dst.
    """
    realize: set[Node] = set()
    # Only an output store can supply its destination to other consumers.
    for output in root.src:
        if (store := _output_store.match(output)) is not None:
            _, _, value = store
            if not value.has_buffer_identity and value.base.op not in GroupOp.AlwaysRealized:
                realize.add(value)

    nodes = root.toposort()
    for node in nodes:
        if (candidates := _collect_realize.match(node)) is not None:
            realize.update(candidates)

    # Preserve metadata and view boundaries around materialized values.
    # Dependencies precede their wrappers, so one forward pass covers nested views.
    for n in nodes:
        if (n.op in GroupOp.Metadata or n.view_offset is not None) and n.src[0] in realize:
            realize.add(n)

    uses = Counter(s for n in nodes for s in n.inputs)

    def mark(s: Node) -> Node:
        return s.bufferize() if s in realize else s

    insert = rules([
        (pat(Op.STORE, (pat.dst, pat.x)), lambda dst, x: dst.store(mark(x)) if uses[x] > 1 else None),
        (pat.n(Op.AFTER), lambda n: n.replace(src=(mark(n.src[0]), *n.src[1:]))),
        (pat.n(Op.CALL), lambda n: n.body.call(*map(mark, n.inputs))),
        (
            pat.n(GroupOp.Elementwise | GroupOp.Conversion | {Op.ROTATE, Op.AUTOMORPHISM, Op.COPY, Op.AS_RING, Op.CONTIGUOUS}),
            lambda n: n.replace(src=tuple(map(mark, n.src))),
        ),
    ])
    root = rewrite(root, insert, bottom_up=True, name="bufferize")
    if any((n.op is Op.BUFFERIZE or n in realize) and n._device is None for n in nodes):
        root = rewrite(root, _place_buffers, bottom_up=True, name="place_buffers")
    return _forward_outputs(root)


def _place_inputs(n: Node) -> Node | None:
    """Give unplaced buffer requests the device of their nearest consumer."""
    if n.op is Op.SINK or (device := n._device) is None:
        return None

    def assign(s: Node) -> Node | None:
        if s is not n and s._device is not None:
            return s
        if s.op is Op.BUFFERIZE and s._device is None:
            return s.replace(arg=device)
        return None

    return n.map(assign)


_place_buffers = rules([(pat.n(), _place_inputs)])


def _forward_outputs(root: Node) -> Node:
    """Let other consumers read a shared value from its output buffer."""
    inputs = list(root.src)
    stores: dict[Node, tuple[Node, Node]] = {}
    for i, item in enumerate(root.src):
        if (store := _output_store.match(item)) is None:
            continue
        output, dst, value = store
        # Several output views can refer to the same store.
        if value.op is Op.BUFFERIZE and dst.device == value._device and (dst.base not in stores or stores[dst.base][0] is output):
            stores[dst.base] = (output, value)
            inputs[i] = value
    if not stores:
        return root

    # Ignore the destination's own store. Any other reference can read or overwrite it independently.
    referenced = Node.sink(*inputs).toposort()
    placed: dict[Node, Node] = {}
    for base, (output, value) in stores.items():
        if base not in referenced and value not in placed:
            dst = output.src[0]
            placed[value] = dst.after(dst.store(value.src[0]))
            placed[output] = value
    if not placed:
        return root
    forward = rules([(pat.n({Op.AFTER, Op.BUFFERIZE}), lambda n: placed.get(n))])
    return rewrite(root, forward, bottom_up=True, name="forward_outputs")


def _to_store(b: Node, x: Node) -> Node | None:
    if b._device is None:
        return None
    if x.has_buffer_identity and x.device == b.device:
        return x
    dst = x.empty_like(b.device)
    return dst.after(dst.store(x))


# Lower BUFFERIZE markers into STORE ops backed by fresh allocation requests.
# A storage view already has a buffer; other values become AFTER(dst, STORE(dst, x)).
# CONTIGUOUS wrappers are stripped first since the STORE itself guarantees contiguity.
#
# Example:
#   BUFFERIZE(ADD(x, y))
#     -> dst = AS_RING(ALLOC(size=n*L), ring, domain)
#       AFTER(dst, STORE(dst, ADD(x, y)))
bufferize_to_store = rules([
    (pat.dst.store(pat(Op.CONTIGUOUS, pat.x)), lambda dst, x: dst.store(x)),
    (pat.b(Op.BUFFERIZE, pat(Op.CONTIGUOUS, pat.x)), _to_store),
    (pat.b(Op.BUFFERIZE, pat.x), _to_store),
])


def _buffer_view(n: Node) -> Node | None:
    if n.view_offset is None:
        return None
    src = n.src[0].unwrap(Op.AS_RING)
    if not src.has_buffer_identity:
        return None

    dst_ring, dst_domain = n.ring, n.domain
    assert dst_ring is not None
    # NOTE: assumes storage-rows == len(moduli). Unreachable for FROM_RNS raw-limb buffers today
    # (nothing sub-views them), but would mis-size if narrowed-limb reads ever slice one -- such a
    # view's rows are limb_count, not len(moduli). See Node._storage_size for the analogous handling.
    view = src.view(dst_ring.storage_size, n.view_offset)
    return view.as_ring(dst_ring, dst_domain or Domain.COEFF)


buffer_views = rules([(pat.n(Op.TO_RING), _buffer_view)])


def _store_output(n: Node, outputs: set[Node], bound: dict[Node, Node]) -> Node:
    if n.has_buffer_identity or n._device is None:
        return n
    if n.op is Op.CONTIGUOUS:
        return _store_output(n.src[0], outputs, bound)
    if n.op is Op.AFTER:
        return n.replace(src=(_store_output(n.src[0], outputs, bound), *n.src[1:]))
    if n.view_offset is not None:
        # Keep a view of a transform, but let elementwise expressions compute just the requested limbs.
        base = n.src[0]
        if base in outputs or base in (_collect_realize.match(base) or ()):
            return n.replace(src=(_store_output(base, outputs, bound),))
    if n not in bound:
        value = n.src[0] if n.op is Op.BUFFERIZE else n
        bound[n] = value.clone(n.device)
    return bound[n]


def store_outputs(root: Node, requested: tuple[Node, ...]) -> Node:
    """Store the resolved results, reusing existing buffers and views."""
    # Folding x - x loses the device. Place only the requested output so other uses stay inline.
    src = tuple(
        value.bufferize(original.device) if value._device is None and original._device is not None else value
        for value, original in zip(root.src, requested, strict=True)
    )
    outputs = set(src)
    bound: dict[Node, Node] = {}
    return root.replace(src=tuple(_store_output(n, outputs, bound) for n in src))
