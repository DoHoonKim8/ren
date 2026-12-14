from functools import lru_cache

from ren.context import DEBUG, DOT_TILE
from ren.engine import pattern, rules
from ren.engine.pattern import Gate, pat, rewrite
from ren.engine.rules.simplify import simplify_graph
from ren.ir import Op
from ren.ir.node import AddrSpace, Node
from ren.ring import Domain, RingSpec


_kernelize_rules = rules.bufferize_to_store + rules.buffer_views + rules.copy + rules.algebraic + rules.ring + rules.domain.simplify + rules.kernelize


@lru_cache(maxsize=256)
def _schedule_function(body: Node, tile_size: int) -> tuple[Node, tuple[tuple[int, RingSpec, Domain], ...]]:
    prepared = _prepare_body(body)
    outputs = []
    for store in prepared.src:
        target, value = store.src
        assert value.ring is not None and value.domain is not None, "function output missing ring/domain metadata"
        outputs.append((target.arg.slot, value.ring, value.domain))
    # Simplification can introduce new temporaries in this scope.
    body = rewrite(prepared, rules.number_allocs(), bottom_up=True)
    linear, _ = _schedule_body(body, tile_size)
    return linear, tuple(outputs)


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
def _schedule_body(root: Node, tile_size: int) -> tuple[Node, tuple[Node, ...]]:
    # First decide materialization boundaries, then lower them to STORE/AFTER.
    root = rules.bufferize(root)
    root = rewrite(root, _kernelize_rules, name="kernelize")
    root = root.map(rules.prepare_kernel, enter_calls=True)
    root = rules.fuse_dots(root, tile_size)

    return Node(Op.LINEAR, src=tuple(node for node in root.toposort() if node.op is Op.CALL)), root.src


def schedule(root: Node) -> tuple[Node, dict[Node, Node]]:
    """Schedule the graph as a LINEAR of CALLs, leaving temporary ALLOCs for the memory planner."""
    assert root.op is Op.SINK, f"schedule expects SINK root, got {root.op}"

    original_outputs = root.src
    outputs = tuple(value.bufferize() if value._device is not None and not value.has_buffer_identity else value for value in original_outputs)
    root = _prepare_body(root.replace(src=outputs))
    prepared_outputs = root.src
    bindings: list[Node] = []
    body = rewrite(root, rules.capture(bindings), bottom_up=True, name="export")
    linear, output_nodes = _schedule_body(body, DOT_TILE.value)
    # Result buffers outlive this schedule.
    held = {value.storage_base for value in output_nodes}
    root = rewrite(Node.sink(linear, *output_nodes), rules.instantiate(bindings, held), name="instantiate")
    root = rewrite(root, rules.resolve_calls, name="resolve_calls")
    linear, output_nodes = root.src[0], root.src[1:]
    calls = (node for node in linear.toposort() if node.op is Op.CALL)
    linear = Node(Op.LINEAR, src=tuple(call.body.call(*(arg.buffer_binding for arg in call.inputs)) for call in calls))
    if DEBUG:
        for call in linear.src:
            # Registers are private to the kernel; only device storage has to arrive through PARAMs.
            nodes = call.body.toposort(enter_calls=True)
            assert all(n.op is not Op.BUFFER or n.arg.addrspace is AddrSpace.REG for n in nodes), "CALL body must not contain device BUFFER nodes"

    if DEBUG >= 2:
        print(f"schedule: ops={len(linear.src)}")

    outputs: dict[Node, Node] = {}
    for original, prepared, value in zip(original_outputs, prepared_outputs, output_nodes, strict=True):
        ring, domain = prepared.ring, prepared.domain
        assert ring is not None and domain is not None, "materialized output missing ring/domain metadata"
        # Return constants directly without changing storage needed by execution.
        base = prepared.base
        outputs[original] = (base if base.op is Op.CONST else value.buffer_binding).as_ring(ring, domain)
    return linear, outputs
