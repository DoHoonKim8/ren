from ren.context import DEBUG
from ren.engine.pattern import Gate, RuleSet, pat, rewrite, rules
from ren.ir import GroupOp, Op
from ren.ir.node import KernelInfo, Node
from ren.dtype import dtypes

from .indexing import indexify, is_conversion_store_value
from .lowering import lower_ops, strip_ring
from .ring_lowering import analyze_ring_lowering, lower_ring
from .rns import rns_lowerings


def add_buffer(bindings: dict[Node, tuple[Node, Node]], dep: Node) -> Node:
    """Add a buffer argument and return its parameter, preserving all producer dependencies."""
    buf = dep.base
    if buf not in bindings:
        bindings[buf] = (Node.param(len(bindings), buf), dep)
    param, prior = bindings[buf]
    if prior is not dep and dep is not buf:
        bindings[buf] = (param, dep if prior is buf else buf.after(prior, dep))
    return param


def _parameterize(bindings: dict[Node, tuple[Node, Node]]) -> RuleSet:
    """Replace buffer references with positional parameters in kernel IR.

    Storage inputs become positional PARAM nodes before kernel lowering.
    Their ring/domain annotations remain available to the lowering passes.
    AFTER nodes retain producer dependencies in the CALL arguments.

    Example:
        STORE(INDEX(BUFFER_0, gidx), LOAD(INDEX(BUFFER_1, gidx)))
      -> STORE(INDEX(PARAM(0), gidx), LOAD(INDEX(PARAM(1), gidx)))
    with bindings recording {BUFFER_0: (PARAM(0), BUFFER_0), BUFFER_1: (PARAM(1), dep_of_BUFFER_1)}.
    """

    def parameter(node: Node) -> Gate:
        param = add_buffer(bindings, node)
        return Gate(param.as_ring(node.ring, node.domain) if node.ring is not None else param)

    def handle_after(after: Node) -> Gate | None:
        if after._device is None:
            raise RuntimeError("AFTER at a kernel boundary requires storage")
        if after.base.op in GroupOp.Defines | {Op.BUFFER_VIEW}:
            return parameter(after)
        return None

    return rules([
        (pat.node(GroupOp.Defines | {Op.BUFFER_VIEW}), parameter),
        (pat.after(Op.AFTER), handle_after),
    ])


def _split_store(store: Node) -> Node | None:
    """Turn a STORE into a compute or copy CALL, with the output buffer in slot 0."""
    target = store.src[0]
    out_buf = (target.src[0] if target.op is Op.INDEX else target).base
    if out_buf.op not in GroupOp.Defines:
        return None

    bindings: dict[Node, tuple[Node, Node]] = {}
    add_buffer(bindings, out_buf)

    lowered = rewrite(store, lower_ops(store.device) + _parameterize(bindings), bottom_up=True)
    stored, target_base = lowered.src[1].base, lowered.src[0].base
    inputs = [dep for _, dep in bindings.values()]
    if stored.op is Op.RANDOM:
        stream = Node.const(stored.arg.stream_id, dtypes.uint64)
        sampler = stored.replace(src=(*stored.src, Node.param(len(inputs), stream)), arg=stored.arg.dist)
        inputs.append(stream)
        lowered = lowered.substitute({stored: sampler})
    if target_base.op is Op.PARAM and stored.op is Op.PARAM:
        lowered = stored.copy_to_device(target_base.device)
    elif stored.op is Op.COPY:
        lowered = stored
    else:
        value = lowered.src[1]
        conv_src = stored.src[0] if is_conversion_store_value(value) and stored.src else None
        ring = conv_src.ring if conv_src is not None and conv_src.ring is not None else value.ring
        domain = conv_src.domain if conv_src is not None else value.domain
        assert ring is not None
        info = KernelInfo(device=store.device, ring=ring, domain=domain, name=f"ren_kernel_{stored.op.name.lower()}")
        lowered = Node(Op.SINK, dtypes.void, src=(lowered,), arg=info)

    return lowered.call(*inputs)


kernelize = rules([(pat.store(Op.STORE), _split_store)])


def prepare_kernel(body: Node) -> Node | None:
    """Lower ring operations and index a kernel's buffer accesses before dot fusion."""
    if body.op is Op.LINEAR:
        return body  # Nested function calls already have scheduled kernels.
    if body.op is not Op.SINK or not isinstance(body.arg, KernelInfo):
        return None
    if DEBUG:
        for n in body.toposort():
            assert n.op not in GroupOp.Lowered, f"{n.op} should not exist after lower_ops"
    # Analyze polynomial bounds before expanding constants and indexing views.
    analysis = analyze_ring_lowering(body)
    body = rewrite(body, lower_ring(analysis), bottom_up=True, name="lower_ring")
    body = rewrite(body, indexify, name="indexify")
    # Quotient views need the ring to compute their offsets in indexify.
    body = rewrite(body, strip_ring, name="strip_ring")
    # FROM_RNS expands to machine-word arithmetic, which the ring lowering above must not reinterpret.
    return expanded if (expanded := rns_lowerings.match(body)) is not None else body
