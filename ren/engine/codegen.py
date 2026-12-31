from collections.abc import Sequence
from functools import cache

from ren.backend import Renderer
from ren.device import Device
from ren.dtype import dtypes
from ren.engine import rules
from ren.engine.pattern import rewrite
from ren.ir import AxisType, Node, Op, spec
from ren.ir.call import get_output_slots, kernel_params
from ren.ir.node import ProgramInfo
from ren.ir.ranges import iteration_size, range_scopes, split_work_ranges
from ren.prof import trace
from ren.utils import unwrap


def lower_calls(linear: Node) -> Node:
    """Expand scheduled kernels before capture and memory planning."""
    return lower_functions([linear])[0]


def lower_functions(linears: Sequence[Node]) -> list[Node]:
    """Expand each distinct kernel once across the supplied functions."""

    def num_primes(body: Node) -> int:
        return len(body.arg.ring.moduli) if body.arg.ring is not None else 0

    # Expand larger rings first so smaller rings can reuse their tables. Keep execution order unchanged.
    bodies = dict.fromkeys(call.body for linear in linears for call in linear.src if call.body.op is Op.SINK)
    expansions = {}
    for body in sorted(bodies, key=num_primes, reverse=True):
        kernel = _prepare_kernel(body)[-1]
        lowering = Device.renderer_for(body.arg.device).call_lowering
        if lowering is not None and (expanded := lowering.match(kernel)) is not None:
            expansions[body] = expanded
        else:
            expansions[body] = rules.rns_lowerings.match(kernel)

    lowered = []
    for linear in linears:
        calls = []
        for call in linear.src:
            if (expanded := expansions.get(call.body)) is not None:
                calls.extend(rewrite(expanded, rules.instantiate(call.inputs)).src)
            else:
                calls.append(call)
        lowered.append(linear.replace(src=tuple(calls)))
    return lowered


@cache
def to_program(body: Node, renderer: Renderer) -> Node:
    """Compile a kernel or a lowered PROGRAM without loading it on a device."""
    program = render_kernel(body, renderer)
    if program.src[-1].op is Op.SOURCE and renderer.compiler is not None:
        sink, source = program.src
        with trace(f"compile:{sink.arg.name}", device=sink.arg.device):
            binary = renderer.compiler.compile(source.arg, sink.arg.name)
        return program.replace(src=(*program.src, Node(Op.BINARY, arg=binary)))
    return program


def render_kernel(body: Node, renderer: Renderer) -> Node:
    """Render a kernel or a PROGRAM whose SINK is already lowered."""
    if body.op is Op.PROGRAM and body.arg is not None:
        return body
    if body.op is Op.PROGRAM:
        sink = body.src[0]
        # A bare PROGRAM bypasses lower_kernel. Validate its axes before linearization.
        lowered = tuple(sink.toposort())
        if any(n.op is Op.SPECIAL or (n.op is Op.RANGE and n.axis_type in (AxisType.GLOBAL, AxisType.LOCAL)) for n in lowered):
            spec.validate_kernel(lowered, lowered=True)
            if any(n.op is Op.SPECIAL and n.axis_type not in renderer.supported_special_axes for n in lowered):
                raise ValueError("renderer does not support these workgroup axes")
    else:
        sink = lower_kernel(body, renderer)
    nodes = linearize(sink)
    params = kernel_params(nodes)
    outs = get_output_slots(body.unwrap(Op.PROGRAM))
    if threads := iteration_size(nodes):
        info = ProgramInfo(params, outs, threads=threads)
    else:
        grid, block = [1, 1, 1], [1, 1, 1]
        for node in nodes:
            if node.op is Op.SPECIAL:
                sizes = grid if node.axis_type is AxisType.GLOBAL else block
                sizes[node.axis_id] = unwrap(node.src[0].const_val)
        info = ProgramInfo(params, outs, global_size=tuple(grid), local_size=tuple(block))
    ordered = (*params, *(n for n in nodes if n.op is not Op.PARAM))
    source = renderer.render(ordered)
    return Node(Op.PROGRAM, src=(sink,) if source is None else (sink, Node(Op.SOURCE, arg=source)), arg=info)


@cache
def _prepare_kernel(kernel: Node) -> tuple[Node, ...]:
    """Fold constants before validating the kernel used by expansion and lowering."""
    nodes = tuple(kernel.toposort())
    if any(rules.kernel_constants.match(n) is not None for n in nodes):
        nodes = tuple(rewrite(kernel, rules.kernel_constants).toposort())
    spec.validate_kernel(nodes)
    return nodes


def lower_kernel(kernel: Node, renderer: Renderer) -> Node:
    """Lower arithmetic and map independent iterations to the target's work items."""
    supported = renderer.supported_dtypes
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

    axes, effects = split_work_ranges(kernel)
    if not axes:
        return kernel
    if axes[0].axis_type is AxisType.WEAK:
        if AxisType.WEAK not in renderer.supported_special_axes:
            return kernel
        (idx,) = axes
        indices = {idx: idx.replace(op=Op.SPECIAL, arg=(AxisType.WEAK, 0))}
    else:
        if any(axis.axis_type not in renderer.supported_special_axes for axis in axes):
            raise ValueError("renderer does not support explicit workgroup axes")
        indices = {axis: axis.replace(op=Op.SPECIAL) for axis in axes}
    return kernel.replace(src=effects).substitute(indices)


def linearize(sink: Node) -> tuple[Node, ...]:
    """Order a kernel so that the body of each loop lies between its RANGE and its END.

    A node is placed in the innermost loop it runs in, so a value that depends
    only on outer loops is computed outside the inner ones. Nodes of the same
    block keep their dependency order. A kernel without loops keeps its toposort.
    """
    nodes = tuple(sink.toposort())
    if not any(node.op is Op.RANGE for node in nodes):
        return nodes
    ranges, ends = range_scopes(nodes)

    # The END stands for its whole loop in the enclosing block.
    items: dict[Node | None, list[Node]] = {loop: [] for loop in (None, *ends)}
    for node in nodes:
        if node.op is not Op.RANGE:
            # The innermost active range closes first.
            loop = min(ranges[node], key=ends.__getitem__, default=None)
            items[loop].append(node)

    order: list[Node] = []

    def emit(loop: Node | None) -> None:
        for node in items[loop]:
            if node.op is Op.END:
                order.append(node.src[1])
                emit(node.src[1])
            order.append(node)

    emit(None)
    return tuple(order)
