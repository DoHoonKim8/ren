from functools import lru_cache

from ren.context import DEBUG, DOT_TILE
from ren.engine import pattern, rules
from ren.engine.pattern import Gate, pat, rewrite
from ren.engine.realize import bind_alloc
from ren.engine.rules.simplify import simplify_graph
from ren.ir import Op
from ren.ir.node import Node
from ren.ring import Domain, RingSpec


_kernelize_rules = rules.bufferize_to_store + rules.buffer_views + rules.copy + rules.algebraic + rules.ring + rules.domain.simplify + rules.kernelize


@lru_cache(maxsize=256)
def _schedule_function(body: Node, tile_size: int) -> tuple[Node, tuple[tuple[int, RingSpec, Domain], ...]]:
    prepared = _prepare_body(body)
    outputs = []
    for value in prepared.src:
        assert value.ring is not None and value.domain is not None, "function output missing ring/domain metadata"
        outputs.append((value.base.arg.slot, value.ring, value.domain))
    # Simplification can introduce new temporaries in this scope.
    body = rewrite(prepared, rules.number_allocs(), bottom_up=True)
    return _schedule_body(body, tile_size), tuple(outputs)


def _schedule_calls() -> pattern.RuleSet:
    outputs: dict[tuple[Node, Node], Node] = {}

    def schedule_call(call: Node) -> Gate | None:
        body = call.body
        if body.op is not Op.SINK or body.arg is not None:
            return None
        linear, slots = _schedule_function(rules.domain.bind_inputs(call), DOT_TILE.value)
        bindings = list(call.inputs)
        for slot, ring, domain in slots:
            bindings[slot] = bindings[slot].as_ring(ring, domain)
        scheduled = linear.call(*bindings)
        for slot, _, _ in slots:
            value = bindings[slot]
            outputs[value.base, scheduled] = value.after(scheduled)
        return Gate(scheduled)

    def output_domain(alloc: Node, call: Node) -> Gate | None:
        if (output := outputs.get((alloc, call))) is not None:
            return Gate(output)
        return None

    return pattern.rules([
        (pat.call(Op.CALL), schedule_call),
        (pat(Op.AFTER, (pat(Op.AS_RING, (pat.alloc(Op.ALLOC),)), pat.call(Op.CALL))), output_domain),
    ])


def _prepare_body(root: Node) -> Node:
    """Resolve this scope's domains and schedule the functions it calls."""
    root = rewrite(root, simplify_graph, name="simplify")
    return rewrite(root, rules.domain.inject + _schedule_calls(), name="prepare")


@lru_cache(maxsize=256)
def _schedule_body(root: Node, tile_size: int) -> Node:
    # First decide materialization boundaries, then lower them to STORE/AFTER.
    root = rules.bufferize(root)
    root = rewrite(root, _kernelize_rules, name="kernelize")
    root = root.map(rules.prepare_kernel, enter_calls=True)
    root = rules.fuse_dots(root, tile_size)

    return Node(Op.LINEAR, src=tuple(node for node in root.toposort() if node.op is Op.CALL))


def schedule(root: Node) -> tuple[Node, dict[Node, Node]]:
    """Schedule the graph as a LINEAR of CALLs, leaving temporary ALLOCs for the memory planner."""
    assert root.op is Op.SINK, f"schedule expects SINK root, got {root.op}"

    original_outputs = root.src
    root = rules.store_outputs(_prepare_body(root), root.src)
    if any(n.view_offset is not None for n in root.src):
        root = rewrite(root, rules.buffer_views, name="output_views")
    allocs = {out.storage_base for out in root.src if out.storage_base.op is Op.ALLOC}
    root = root.substitute({alloc: bind_alloc(alloc) for alloc in allocs})
    bindings: list[Node] = []
    body = rewrite(root, rules.capture(bindings, outputs=root.src), bottom_up=True, name="export")
    linear = _schedule_body(body, DOT_TILE.value)
    linear = rewrite(linear, rules.instantiate(bindings), name="instantiate")
    linear = rewrite(linear, rules.resolve_calls, name="resolve_calls")
    calls = (node for node in linear.toposort() if node.op is Op.CALL)
    linear = Node(Op.LINEAR, src=tuple(call.body.call(*(arg.buffer_binding for arg in call.inputs)) for call in calls))
    if DEBUG:
        for call in linear.src:
            assert all(n.op is not Op.BUFFER for n in call.body.toposort(enter_calls=True)), "CALL body must not contain BUFFER nodes"

    if DEBUG >= 2:
        print(f"schedule: ops={len(linear.src)}")

    outputs: dict[Node, Node] = {}
    for original, value in zip(original_outputs, root.src, strict=True):
        assert value.ring is not None and value.domain is not None, "materialized output missing ring/domain metadata"
        outputs[original] = value.buffer_binding.as_ring(value.ring, value.domain)
    return linear, outputs
