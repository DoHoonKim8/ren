from collections.abc import Iterable, Sequence

from ren.utils import unwrap

from .node import Node
from .op import AxisType, Op


def split_work_range(sink: Node) -> tuple[Node | None, tuple[Node, ...]]:
    """Separate the independent outer range, if present, from the effects of one iteration."""
    if len(sink.src) == 1 and (end := sink.src[0]).op is Op.END:
        body, idx = end.src
        if idx.axis_type is AxisType.WEAK:
            return idx, body.src if body.op is Op.SINK else (body,)
    return None, sink.src


def iteration_size(nodes: Iterable[Node]) -> int:
    """One work item per global index, or one in total for a scalar kernel."""
    return next((unwrap(n.src[0].const_val) for n in nodes if n.op is Op.GIDX), 1)


def range_scopes(nodes: Sequence[Node]) -> tuple[dict[Node, frozenset[Node]], dict[Node, int]]:
    """Return each node's active ranges and the position of each range's END in dependency order.

    Each node inherits its sources' ranges. RANGE adds itself and END closes it.
    """
    ranges: dict[Node, frozenset[Node]] = {}
    ends: dict[Node, int] = {}
    for pos, node in enumerate(nodes):
        active = frozenset().union(*(ranges[s] for s in node.inputs))
        if node.op is Op.RANGE:
            active |= {node}
        elif node.op is Op.END:
            loop = node.src[1]
            active -= {loop}
            ends[loop] = pos
        ranges[node] = active
    return ranges, ends


__all__ = ["split_work_range", "iteration_size", "range_scopes"]
