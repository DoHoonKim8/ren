"""Byte-range dependencies between scheduled calls."""

from dataclasses import dataclass, field

from ren.ir import Node
from ren.ir.call import buffer_bindings, get_output_slots


@dataclass(slots=True)
class _Interval:
    writer: int | None = None
    readers: list[int] = field(default_factory=list)


def _intervals(accesses: list[list[tuple[Node, bool]]]) -> dict[Node, list[_Interval]]:
    """Split writable buffers at view boundaries so overlapping views share intervals."""
    written = {src for row in accesses for src, write in row if write}
    views: dict[Node, list[tuple[Node, int, int]]] = {src.buffer_view[0]: [] for src in written}
    for src in {src for row in accesses for src, _ in row}:
        base, start = src.buffer_view
        if base in views:
            views[base].append((src, start, start + src.base.size * src.base.dtype.itemsize))

    spans: dict[Node, list[_Interval]] = {}
    for group in views.values():
        bounds = sorted({x for _, start, end in group for x in (start, end)})
        index = {x: i for i, x in enumerate(bounds)}
        intervals = [_Interval() for _ in range(len(bounds) - 1)]
        for src, start, end in group:
            spans[src] = intervals[index[start] : index[end]]
    return spans


def add_dependencies(linear: Node) -> Node:
    """Attach AFTER edges to calls that access overlapping storage.

    Views of writable storage must share a base node. A read waits for the last
    writer of each interval. A write also waits for all readers since that write.
    """
    accesses = []
    for call in linear.src:
        outs = get_output_slots(call.body)
        accesses.append([(src, slot in outs) for slot, src in buffer_bindings(call)])

    spans = _intervals(accesses)
    steps: list[Node] = []
    for idx, row in enumerate(accesses):
        waits: set[int] = set()
        for src, write in row:
            for interval in spans.get(src, ()):
                if interval.writer is not None:
                    waits.add(interval.writer)
                if write:
                    waits.update(interval.readers)
                    interval.writer = idx
                    interval.readers.clear()
                else:
                    interval.readers.append(idx)
        waits.discard(idx)  # An in-place call can touch the same interval twice.
        steps.append(linear.src[idx].after(*(steps[i] for i in sorted(waits))))
    return linear.replace(src=tuple(steps))
