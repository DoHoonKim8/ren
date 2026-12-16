from functools import cache

from ren.backend import Renderer
from ren.device import Device
from ren.dtype import DType, dtypes
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.ir import Node, Op, spec
from ren.ir.call import get_output_slots, kernel_params, linearize
from ren.ir.node import ProgramInfo


def lower_calls(linear: Node) -> Node:
    """Expand scheduled kernels before capture and memory planning."""

    # Keep the cache local because expansions hold device table buffers.
    @cache
    def expand_kernel(body: Node) -> Node | None:
        if body.op is not Op.SINK:
            return None
        kernel = _prepare_kernel(body)[-1]
        lowering = Device[body.arg.device].call_lowering
        if lowering is not None and (expanded := lowering.match(kernel)) is not None:
            return expanded
        return rules.rns_lowerings.match(kernel)

    spec.validate(linear.src, spec.scheduled_call)
    calls = []
    for call in linear.src:
        if (expanded := expand_kernel(call.body)) is not None:
            calls.extend(rewrite(expanded, rules.instantiate(call.inputs)).src)
        else:
            calls.append(call)
    return linear.replace(src=tuple(calls))


def to_program(body: Node, renderer: Renderer) -> Node:
    """Return the executable program for a compute call."""
    return body if body.op is Op.PROGRAM else _compile_kernel(body, renderer)


@cache
def _compile_kernel(body: Node, renderer: Renderer) -> Node:
    sink = lower_kernel(body, renderer.supported_dtypes)
    nodes = linearize(sink)
    params = kernel_params(nodes)
    info = ProgramInfo(sink.arg.name, sink.arg.device, params, get_output_slots(sink), threads=sink.arg.ring.storage_size)
    ordered = (*params, *(n for n in nodes if n.op is not Op.PARAM))
    source = renderer.render(ordered)
    payload = sink if source is None else Node(Op.SOURCE, arg=source)
    return Node(Op.PROGRAM, src=(payload,), arg=info)


@cache
def _prepare_kernel(kernel: Node) -> tuple[Node, ...]:
    """Fold constants before validating the kernel used by expansion and lowering."""
    nodes = tuple(kernel.toposort())
    if any(rules.kernel_constants.match(n) is not None for n in nodes):
        nodes = tuple(rewrite(kernel, rules.kernel_constants).toposort())
    spec.validate_kernel(nodes)
    return nodes


def lower_kernel(kernel: Node, supported: frozenset[DType]) -> Node:
    """Lower arithmetic in a surviving call to types its backend supports."""
    nodes = _prepare_kernel(kernel)
    normalized = kernel = nodes[-1]
    if any(n.op is Op.MOD_REDUCE for n in nodes):
        kernel = rules.lower_modular(nodes)
        nodes = tuple(kernel.toposort())
    if dtypes.uint128 not in supported and any(n.dtype is dtypes.uint128 for n in nodes):
        if any(n.op is Op.BUFFER for n in nodes):
            kernel = rewrite(kernel, rules.order_register_reads)
        kernel = rewrite(kernel, rules.lower_dtypes() + rules.fold)
        nodes = tuple(kernel.toposort())
    if kernel is not normalized:
        spec.validate(nodes, spec.scalar)
    if not {n.dtype for n in nodes} <= supported | {dtypes.weakint, dtypes.void}:
        raise ValueError("Unsupported kernel dtype")
    return kernel
