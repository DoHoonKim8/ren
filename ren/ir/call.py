from collections.abc import Iterable, Sequence

from .node import Node
from .op import Op


def kernel_params(nodes: Iterable[Node]) -> tuple[Node, ...]:
    """Return parameters in CALL slot order, preserving gaps in the slot numbers."""
    return tuple(sorted((node for node in nodes if node.op is Op.PARAM), key=lambda node: node.arg.slot))


def program_bindings(call: Node) -> Iterable[tuple[Node, Node]]:
    """Pair each program parameter with its operand in signature order."""
    return ((p, call.src[1 + p.arg.slot]) for p in call.body.arg.params)


def buffer_bindings(call: Node) -> Iterable[tuple[int, Node]]:
    if call.body.op is Op.PROGRAM:
        return ((p.arg.slot, src) for p, src in program_bindings(call) if not p.is_scalar_param)
    return enumerate(call.inputs)


def loop_ranges(nodes: Sequence[Node]) -> dict[Node, frozenset[Node]]:
    """Map each node of a toposorted kernel to the loops it runs in.

    A node runs in every loop that one of its sources runs in. A RANGE also runs
    in itself, and the END of a loop leaves it. This follows tinygrad's `ranges`.
    """
    none: frozenset[Node] = frozenset()
    ranges: dict[Node, frozenset[Node]] = {}
    for node in nodes:
        active = none
        for source in node.src:
            if inner := ranges[source]:
                active = active | inner if active else inner
        if node.op is Op.RANGE:
            active = active | {node}
        elif node.op is Op.END:
            active = active - {node.src[1]}
        ranges[node] = active
    return ranges


def linearize(sink: Node) -> tuple[Node, ...]:
    """Order a kernel so that the body of each loop lies between its RANGE and its END.

    A node is placed in the innermost loop it runs in, so a value that depends
    only on outer loops is computed outside the inner ones. Nodes of the same
    block keep their dependency order. A kernel without loops keeps its toposort.
    """
    nodes = tuple(sink.toposort())
    if not any(node.op is Op.RANGE for node in nodes):
        return nodes
    ranges = loop_ranges(nodes)
    if ranges[sink]:
        raise ValueError("kernel uses a RANGE that no END closes")
    ends: dict[Node, Node] = {}
    for node in nodes:
        if node.op is Op.END:
            body, loop = node.src
            if loop.op is not Op.RANGE or loop in ends or loop not in ranges[body]:
                raise ValueError("END must close one RANGE that its body runs in, exactly once")
            ends[loop] = node
    # The END of a loop runs in exactly the loops that enclose it.
    enclosing = {loop: ranges[end] for loop, end in ends.items()}
    for outer in enclosing.values():
        # Enclosing loops form a chain: the k-th one is itself enclosed by the k before it.
        if any(not enclosing[loop] < outer for loop in outer) or sorted(len(enclosing[loop]) for loop in outer) != list(range(len(outer))):
            raise ValueError("loops must be properly nested")

    def block(node: Node) -> Node | None:
        """Innermost loop the node runs in."""
        active = ranges[node]
        if not active:
            return None
        loop = max(active, key=lambda r: len(enclosing[r]))
        if not active <= enclosing[loop] | {loop}:
            raise ValueError(f"{node.op} uses the variables of loops that are not nested")
        return loop

    # The END stands for its whole loop in the enclosing block.
    items: dict[Node | None, list[Node]] = {loop: [] for loop in (None, *ends)}
    for node in nodes:
        if node.op is not Op.RANGE:
            items[block(node)].append(node)

    order: list[Node] = []

    def emit(loop: Node | None) -> None:
        for node in items[loop]:
            if node.op is Op.END:
                order.append(node.src[1])
                emit(node.src[1])
            order.append(node)

    emit(None)
    return tuple(order)


def get_output_slots(body: Node) -> tuple[int, ...]:
    """Output buffer positions for a lowered kernel, program, or copy."""
    if body.op is Op.COPY:
        return (0,)
    if body.op is Op.PROGRAM:
        return body.arg.outs
    assert body.op is Op.SINK and body.src, "compute body must contain STOREs"
    stores = tuple(node for node in body.toposort() if node.op is Op.STORE)
    if set(stores) == set(body.src):
        targets = tuple(store_target(store) for store in body.src)
        assert all(target.op is Op.PARAM for target in targets)
        return tuple(target.arg.slot for target in targets)
    # Loops hold their STOREs in their bodies, next to STOREs to registers, also when a top-level STORE follows the loop.
    targets = tuple(store_target(store) for store in stores)
    return tuple(target.arg.slot for target in targets if target.op is Op.PARAM)


def store_target(store: Node) -> Node:
    """Storage a STORE writes, through its INDEX and any ordering wrappers."""
    target = store.src[0]
    return (target.src[0] if target.op is Op.INDEX else target).base


__all__ = ["kernel_params", "program_bindings", "buffer_bindings", "get_output_slots", "linearize", "loop_ranges", "store_target"]
