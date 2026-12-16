from collections.abc import Sequence
from itertools import count
from typing import Literal

from ren.engine.pattern import Gate, RuleSet, pat, rewrite, rules
from ren.ir import Node, Op, ParamArg


_param = pat.param(Op.PARAM)
_alloc = pat.alloc(Op.ALLOC)


def number_allocs() -> RuleSet:
    slots = count(-1, -1)
    return rules([(_alloc, lambda alloc: Gate(alloc.replace(arg=ParamArg(next(slots), alloc.arg.size, alloc.arg.device))))])


def capture(bindings: list[Node], op: Literal[Op.PARAM, Op.EXTERN] = Op.PARAM, *, outputs: tuple[Node, ...] = ()) -> RuleSet:
    """Lift storage into local call parameters or external buffer slots."""

    destinations = {out.storage_base for out in outputs}

    def bind(node: Node) -> Gate | None:
        # Forwarding must see reads through views of a destination.
        if node.op is Op.BUFFER_VIEW and node.storage_base in destinations:
            return None
        slot = len(bindings)
        bindings.append(node)
        return Gate(node.as_extern(slot) if op is Op.EXTERN else Node.param(slot, node))

    return rules([(pat(Op.BUFFER).unwrap(Op.BUFFER_VIEW, outer="node"), bind)]) + number_allocs()


allocate = rules([(_alloc, lambda alloc: Gate(Node.alloc(alloc.device, alloc.size, alloc.dtype)))])


def instantiate(sources: Sequence[Node]) -> RuleSet:
    """Bind local parameters and give each temporary a fresh identity for this call."""

    def bind_param(param: Node) -> Gate:
        slot = param.arg.slot
        if slot >= len(sources):
            raise RuntimeError(f"ren.function: missing argument for parameter {slot}")
        source = sources[slot]
        if Node.param(slot, source) is not param:
            raise ValueError(f"ren.function: argument {slot} does not match its parameter")
        return Gate(source)

    return rules([(_param, bind_param)]) + allocate


resolve_calls = rules([
    (pat.call(Op.CALL, src=(pat(Op.LINEAR), ...)), lambda call: rewrite(call.body, instantiate(call.inputs))),
])
