from functools import cache

from ren.dtype import DType, dtypes
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.ir import Node, Op, spec
from ren.ir.node import ProgramInfo
from ren.ir.call import get_output_slots, kernel_params
from ren.backend import Renderer


def to_program(body: Node, renderer: Renderer) -> Node:
    """Return the executable program for a compute call."""
    return body if body.op is Op.PROGRAM else _compile_kernel(body, renderer)


@cache
def _compile_kernel(body: Node, renderer: Renderer) -> Node:
    sink = lower_kernel(body, renderer.supported_dtypes)
    nodes = sink.toposort()
    params = kernel_params(nodes)
    info = ProgramInfo(params, get_output_slots(sink), threads=sink.arg.ring.storage_size)
    ordered = (*params, *(n for n in nodes if n.op is not Op.PARAM))
    source = renderer.render(ordered)
    return Node(Op.PROGRAM, src=(sink,) if source is None else (sink, Node(Op.SOURCE, arg=source)), arg=info)


@cache
def lower_kernel(kernel: Node, supported: frozenset[DType]) -> Node:
    """Validate a scheduled kernel and lower its arithmetic for the target."""
    nodes = tuple(kernel.toposort())
    if any(rules.kernel_constants.match(n) is not None for n in nodes):
        kernel = rewrite(kernel, rules.kernel_constants)
        nodes = tuple(kernel.toposort())
    spec.validate_kernel(nodes)
    normalized = kernel
    if any(n.op is Op.MOD_REDUCE for n in nodes):
        kernel = rules.lower_modular(nodes)
        nodes = tuple(kernel.toposort())
    if dtypes.uint128 not in supported and any(n.dtype is dtypes.uint128 for n in nodes):
        kernel = rewrite(kernel, rules.lower_dtypes() + rules.fold)
        nodes = tuple(kernel.toposort())
    if kernel is not normalized:
        spec.validate(nodes, spec.scalar)
    if not {n.dtype for n in nodes} <= supported | {dtypes.weakint, dtypes.void}:
        raise ValueError("Unsupported kernel dtype")
    return kernel
