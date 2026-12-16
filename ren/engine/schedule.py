from functools import lru_cache

from ren.context import DEBUG, DOT_TILE
from ren.engine import pattern, rules
from ren.engine.pattern import Gate, pat, rewrite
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

    return Node.linear(*(node for node in root.toposort() if node.op is Op.CALL))


def export(root: Node) -> tuple[Node, tuple[Node, ...]]:
    """Export a computation with input buffers followed by output allocation requests."""
    assert root.op is Op.SINK
    root = rules.store_outputs(_prepare_body(root), root.src)
    bindings: list[Node] = []
    body = rewrite(root, rules.capture(bindings, Op.EXTERN, outputs=root.src), bottom_up=True, name="export")
    # A quotient of an input must follow that input when its EXTERN is rebound.
    if any(n.view_offset is not None for n in body.src):
        body = rewrite(body, rules.buffer_views, name="output_views")
    outputs: dict[Node, Node] = {}
    for value in body.src:
        if (base := value.storage_base).op is Op.ALLOC and base not in outputs:
            outputs[base] = base.as_extern(len(bindings))
            bindings.append(base)
    return body.substitute(outputs), tuple(bindings)


def schedule(body: Node) -> Node:
    """Schedule an exported body as a LINEAR of calls, leaving its EXTERN slots unbound."""
    assert body.op is Op.SINK
    linear = _schedule_body(body, DOT_TILE.value)
    linear = rewrite(linear, rules.allocate, name="instantiate")
    linear = rewrite(linear, rules.resolve_calls, name="resolve_calls")
    calls = (node for node in linear.toposort() if node.op is Op.CALL)
    linear = Node.linear(*(call.body.call(*(arg.buffer_binding for arg in call.inputs)) for call in calls))
    if DEBUG:
        for call in linear.src:
            assert all(n.op is not Op.BUFFER for n in call.body.toposort(enter_calls=True)), "CALL body must not contain BUFFER nodes"

    if DEBUG >= 2:
        print(f"schedule: ops={len(linear.src)}")

    return linear
