from functools import lru_cache

from ren.context import DEBUG, DOT_TILE
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.engine.rules.simplify import simplify_graph
from ren.engine.rules.callify import transform_to_call
from ren.ir import Op
from ren.ir.node import Node, ParamArg


@lru_cache(maxsize=256)
def _prepare_function(body: Node) -> Node:
    return _prepare_body(body)


def _prepare_body(root: Node) -> Node:
    root = rewrite(root, simplify_graph, name="simplify")
    return rewrite(root, rules.domain.inject + rules.prepare_calls(_prepare_function), name="prepare")


_store_rules = rules.bufferize_to_store + rules.buffer_views + rules.copy + rules.algebraic + rules.ring + rules.domain.simplify


def _schedule(root: Node) -> tuple[Node, tuple[Node, ...]]:
    allocations = (node for node in root.toposort() if node.op is Op.ALLOC)
    root = root.substitute({node: node.replace(arg=ParamArg(-slot - 1, node.arg.size, node.arg.device)) for slot, node in enumerate(allocations)})
    return _schedule_body(root, DOT_TILE.value)


@lru_cache(maxsize=256)
def _schedule_body(root: Node, tile_size: int) -> tuple[Node, tuple[Node, ...]]:
    # First decide materialization boundaries, then lower them to STORE/AFTER.
    bplan = rules.bufferize_plan(root)
    reuse_outputs = rules.reuse_outputs(root)
    root = rewrite(root, rules.bufferize(bplan) + reuse_outputs, bottom_up=True, name="bufferize")
    root = rewrite(root, _store_rules + rules.kernelize(reuse_outputs), name="kernelize")
    root = root.map(rules.prepare_kernel, enter_calls=True)
    root = rules.fuse_dots(root, tile_size)

    return Node(Op.LINEAR, src=tuple(node for node in root.toposort() if node.op is Op.CALL)), root.src


def schedule(root: Node) -> tuple[Node, dict[Node, Node]]:
    """Schedule a computation graph into an ordered LINEAR of CALLs."""
    assert root.op is Op.SINK, f"schedule expects SINK root, got {root.op}"

    original_outputs = root.src
    outputs = tuple(value.bufferize() if value._device is not None and not value.has_buffer_identity else value for value in original_outputs)
    root = _prepare_body(root.replace(src=outputs))
    prepared_outputs = root.src
    root = rewrite(root, rules.schedule_calls(lambda body: _schedule(body)[0]), enter_calls=True, name="schedule_calls")
    call = transform_to_call(root)
    linear, output_nodes = _schedule(call.src[0])
    root = rewrite(Node.sink(linear, *output_nodes).call(*call.inputs), rules.resolve_calls, name="resolve_calls")
    linear, output_nodes = root.src[0], root.src[1:]
    calls = (node for node in linear.toposort() if node.op is Op.CALL)
    linear = Node(Op.LINEAR, src=tuple(call.src[0].call(*(arg.buffer_binding for arg in call.inputs)) for call in calls))
    if DEBUG:
        for kernel in linear.src:
            assert all(n.op is not Op.BUFFER for n in kernel.src[0].toposort(enter_calls=True)), "CALL body must not contain BUFFER nodes"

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
