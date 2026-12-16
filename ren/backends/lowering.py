from collections.abc import Sequence

from ren.engine.pattern import Pat, pat
from ren.ir import Node, Op
from ren.ir.node import KernelInfo, ProgramInfo


def program(
    source: str,
    name: str,
    inputs: Sequence[Node],
    *,
    outs: tuple[int, ...],
    threads: int = 0,
    global_size: tuple[int, ...] = (),
    local_size: tuple[int, ...] = (),
    shared_mem: int = 0,
) -> Node:
    """Bind each argument of a handwritten kernel launch to a CALL slot."""
    params = tuple(Node.param(i, arg) for i, arg in enumerate(inputs))
    sink = Node.sink(*params).replace(arg=KernelInfo(inputs[outs[0]].device, name=name))
    info = ProgramInfo(params, outs, threads, global_size, local_size, shared_mem)
    return Node(Op.PROGRAM, src=(sink, Node(Op.SOURCE, arg=source)), arg=info).call(*inputs)


def specialized(op: Op | set[Op]) -> Pat:
    """Bind the output parameter for both direct and indexed stores."""
    return pat.kernel.sink(pat.out(Op.PARAM).unwrap(Op.INDEX).store(pat.node(op)))


__all__ = ["program", "specialized"]
