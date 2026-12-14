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
    """Output buffer positions for a lowered kernel, program, or copy."""
    if body.op is Op.COPY:
        return (0,)
    if body.op is Op.PROGRAM:
        return body.arg.outs
    assert body.op is Op.SINK and body.src, "compute body must contain STOREs"
    targets = tuple(store.src[0].src[0] if store.src[0].op is Op.INDEX else store.src[0] for store in body.src)
    assert all(store.op is Op.STORE for store in body.src) and all(target.op is Op.PARAM for target in targets)
    return tuple(target.arg.slot for target in targets)


__all__ = ["kernel_params", "program_bindings", "buffer_bindings", "get_output_slots"]
