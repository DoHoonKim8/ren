from collections.abc import Collection, Sequence
from itertools import count

from ren.engine.pattern import Gate, RuleSet, pat, rewrite, rules
from ren.ir import Node, Op, ParamArg


_param = pat.param(Op.PARAM)
_alloc = pat.alloc(Op.ALLOC)


def number_allocs() -> RuleSet:
    slots = count(-1, -1)
    return rules([(_alloc, lambda alloc: Gate(alloc.replace(arg=ParamArg(next(slots), alloc.arg.size, alloc.arg.device))))])


def capture(bindings: list[Node]) -> RuleSet:
    """Lift concrete storage into call arguments and number temporaries within this body."""

    def bind(node: Node) -> Gate:
        slot = len(bindings)
        bindings.append(node)
        return Gate(Node.param(slot, node))

    return rules([(pat(Op.BUFFER).unwrap(Op.BUFFER_VIEW, outer="node"), bind)]) + number_allocs()


def instantiate(sources: Sequence[Node], held: Collection[Node] = ()) -> RuleSet:
    """Bind a scheduled body to the arguments of one call.

    Give each held ALLOC a dedicated buffer and each remaining ALLOC a fresh
    identity for the memory planner.
    """

    def bind_param(param: Node) -> Gate:
        slot = param.arg.slot
        if slot >= len(sources):
            raise RuntimeError(f"ren.function: missing argument for parameter {slot}")
        source = sources[slot]
        if Node.param(slot, source) is not param:
            raise ValueError(f"ren.function: argument {slot} does not match its parameter")
        return Gate(source)

    def bind_alloc(alloc: Node) -> Gate:
        make = Node.new_buffer if alloc in held else Node.alloc
        return Gate(make(alloc.device, alloc.size, alloc.dtype))

    return rules([(_param, bind_param), (_alloc, bind_alloc)])


resolve_calls = rules([
    (pat.call(Op.CALL, src=(pat(Op.LINEAR), ...)), lambda call: rewrite(call.body, instantiate(call.inputs))),
])
