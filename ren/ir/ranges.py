from collections.abc import Iterable, Sequence

from .node import Node
from .op import AxisType, Op


def split_work_ranges(sink: Node) -> tuple[tuple[Node, ...], tuple[Node, ...]]:
    """Separate the outer parallel axes from the effects of one work item."""
    axes: list[Node] = []
    effects = sink.src
    while len(effects) == 1 and (end := effects[0]).op is Op.END and end.src[1].axis_type is not AxisType.LOOP:
        body, idx = end.src
        axes.append(idx)
        effects = body.src if body.op is Op.SINK else (body,)
    return tuple(axes), effects


def iteration_size(nodes: Iterable[Node]) -> int:
    """One item per global index, one for a scalar kernel, or zero for explicit launch dimensions."""
    for n in nodes:
        if n.op is Op.GIDX:
            size = n.src[0].const_val
            if size is None or size <= 0:
                raise ValueError("GIDX requires a positive constant extent")
            return size
        if n.op is Op.SPECIAL:
            return 0
    return 1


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


__all__ = ["split_work_ranges", "iteration_size", "range_scopes"]
