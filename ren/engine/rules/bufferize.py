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


def _realize_outputs(n: Node) -> Iterator[Node]:
    for output in n.src:
        if output.op is Op.STORE:
            output = output.src[1]
        if output._device is not None and output.base.op not in GroupOp.AlwaysRealized:
            yield output


_collect_realize = rules([
    (pat.n(Op.SINK), _realize_outputs),
    (pat(Op.BUFFERIZE, pat.x), lambda x: (x,) if x.base.op not in GroupOp.AlwaysRealized else None),
    (pat.n(GroupOp.Conversion), _realize_conversion),
    (pat.n(Op.CONTIGUOUS), lambda n: (n,)),
    (pat.n(Op.AS_RING, pat(Op.RANDOM)), lambda n: (n,)),
    (pat.n(Op.AFTER), lambda n: (n.src[0],) if n._device is not None and n.src[0].base.op not in GroupOp.AlwaysRealized else None),
    (pat.n(Op.CALL), lambda n: (s for s in n.inputs if s.base.op is not Op.BUFFERIZE and not s.has_buffer_identity)),
])


def bufferize(root: Node) -> Node:
    """Mark values that need buffers, choose their devices, and reuse output buffers where possible.

    In SINK(ADD(NTT(x), y)), both ADD and NTT need buffers. Materialize x first
    if it has no buffer for NTT to read. ADD can use a constant y directly.
    """
    realize: set[Node] = set()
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
        (pat.n(Op.CALL), lambda n: n.src[0].call(*map(mark, n.inputs))),
        (pat.n(Op.SINK), lambda n: n.replace(src=tuple(mark(s) if s._device is not None else s for s in n.src))),
        (
            pat.n(GroupOp.Elementwise | GroupOp.Conversion | GroupOp.Ring | {Op.AS_RING, Op.CONTIGUOUS}),
            lambda n: n.replace(src=tuple(map(mark, n.src))),
        ),
    ])
    root = rewrite(root, insert, bottom_up=True, name="bufferize")
    if any((n.op is Op.BUFFERIZE or n in realize) and n._device is None for n in nodes):
        root = rewrite(root, _place_buffers, bottom_up=True, name="place_buffers")
    return _forward_call_outputs(root)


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


_output_store = rules([
    (pat.dst(Op.PARAM).store(pat.value(Op.BUFFERIZE)), lambda dst, value: (dst, value)),
    (pat(Op.AFTER, (pat(Op.ALLOC).unwrap(Op.AS_RING, outer="dst"), pat.dst.store(pat.value(Op.BUFFERIZE)))), lambda dst, value: (dst, value)),
])


def _forward_call_outputs(root: Node) -> Node:
    """Write a shared value directly into a function output or clone when its other consumers can read it there."""
    inputs = list(root.src)
    stores: dict[Node, tuple[Node, Node, Node]] = {}
    for i, item in enumerate(root.src):
        if (store := _output_store.match(item)) is None:
            continue
        target, value = store
        if target.base not in stores and target.device == value._device:
            stores[target.base] = (item, target, value)
            inputs[i] = value
    if not stores:
        return root

    # Writing to a clone must leave the returned source and its views intact.
    returned_storage: set[Node] = set()
    for output in root.src:
        value = output.storage_base
        while value.op in {Op.BUFFERIZE, Op.CONTIGUOUS} or value.view_offset is not None:
            returned_storage.add(value)
            value = value.src[0].storage_base

    # Ignore each output store's own reference to its destination. Any remaining
    # reference can read or overwrite that buffer independently.
    referenced = Node.sink(*inputs).toposort()
    placed: dict[Node, Node] = {}
    for base, (item, target, value) in stores.items():
        if base in referenced or value in returned_storage or value in placed:
            continue
        assert value.ring is not None
        placed[value] = target.as_ring(value.ring, value.domain).after(target.store(value.src[0]))
        placed[item] = value
    if not placed:
        return root
    forward = rules([(pat.n({Op.STORE, Op.AFTER, Op.BUFFERIZE}), lambda n: placed.get(n))])
    return rewrite(root, forward, bottom_up=True, name="forward_call_outputs")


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
    src = n.src[0]
    while src.op is Op.AS_RING:
        src = src.src[0]
    if not src.has_buffer_identity:
        return None

    dst_ring, dst_domain = n.ring, n.domain
    assert dst_ring is not None
    # NOTE: assumes storage-rows == len(moduli). Unreachable for FROM_RNS raw-limb buffers today
    # (nothing sub-views them), but would mis-size if narrowed-limb reads ever slice one -- such a
    # view's rows are limb_count, not len(moduli). See Node._storage_size for the analogous handling.
    size = dst_ring.n * len(dst_ring.moduli)
    return Node(Op.BUFFER_VIEW, n.dtype, src=(src,), arg=(size, n.view_offset)).as_ring(dst_ring, dst_domain or Domain.COEFF)


buffer_views = rules([(pat.n(Op.TO_RING), _buffer_view)])
