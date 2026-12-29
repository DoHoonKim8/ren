"""Fuse independent pointwise stores that share reads."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator

from ren.device import Device
from ren.dtype import dtypes
from ren.engine.pattern import RuleSet, pat, rules
from ren.ir import Node, Op


def _compatible_stores(root: Node) -> Iterable[list[Node]]:
    """Group independent stores that can share a work range."""
    depths: dict[Node, int] = {}
    groups = defaultdict(list)
    for n in root.toposort():
        depths[n] = max((depths[s] for s in n.inputs), default=0) + (n.op in {Op.STORE, Op.CALL})
        if n.op is not Op.END:
            continue
        store, idx = n.src
        dst = store.src[0].unwrap(Op.INDEX)
        if dst.ring is not None:
            groups[dst.device, dst.ring, idx, depths[n]].append(n)
    return (group for group in groups.values() if len(group) > 1)


def _reads(loop: Node) -> set[Node]:
    store, _ = loop.src
    _, value = store.src
    return {x for x in value.toposort(gate=lambda x: x.op is not Op.AFTER and x.dtype is not dtypes.index) if x.op is Op.INDEX}


def _tiles(loops: list[Node], tile_size: int) -> Iterator[list[Node]]:
    """Grow each tile by choosing the store that shares the most reads, breaking ties in graph order."""
    remaining = {i: _reads(loop) for i, loop in enumerate(loops)}
    readers = defaultdict(list)
    for i, reads in remaining.items():
        for read in reads:
            readers[read].append(i)

    for seed in range(len(loops)):
        if not (tile_reads := remaining.pop(seed, None)):
            continue
        tile = [seed]
        while len(tile) < tile_size:
            scores = Counter(i for read in tile_reads for i in readers[read] if i in remaining)
            if not scores:
                break
            best = max(scores, key=lambda i: (scores[i], -i))
            tile.append(best)
            tile_reads.update(remaining.pop(best))
        if len(tile) > 1:
            yield [loops[i] for i in sorted(tile)]


def fuse_pointwise(root: Node, tile_size: int) -> RuleSet:
    """Share a work range across independent stores before splitting kernels."""
    replacements = {}
    for group in _compatible_stores(root):
        if not Device.is_cuda(group[0].device):
            continue
        for tile in _tiles(group, tile_size):
            merged = Node.sink(*(loop.src[0] for loop in tile)).end(tile[0].src[1])
            replacements.update(dict.fromkeys(tile, merged))
    return rules([(pat.n(Op.END), lambda n: replacements.get(n))])
