from collections.abc import Iterable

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


def get_output_slots(body: Node) -> tuple[int, ...]:
    """Distinct output buffer positions for a lowered kernel, program, or copy."""
    if body.op is Op.PROGRAM:
        return body.arg.outs
    assert body.op in {Op.SINK, Op.STORE} and body.src, "call body must contain STOREs"
    targets = (store_target(store) for store in body.stores)
    return tuple(dict.fromkeys(target.arg.slot for target in targets if target.op is Op.PARAM))


def store_target(store: Node) -> Node:
    """Storage a STORE writes, through its INDEX and any ordering wrappers."""
    target = store.src[0]
    return (target.src[0] if target.op is Op.INDEX else target).base


__all__ = ["kernel_params", "program_bindings", "buffer_bindings", "get_output_slots", "store_target"]
