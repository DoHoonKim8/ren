from ren.context import DEBUG
from ren.engine.pattern import Gate, RuleSet, pat, rewrite, rules
from ren.ir import GroupOp, Op
from ren.ir.node import KernelInfo, Node
from ren.dtype import dtypes

from .indexing import indexify, is_conversion_store_value
from .lowering import lower_ops, strip_ring
from .ring_lowering import lower_ring
from .simplify import simple


_storage_ops = GroupOp.Defines | {Op.BUFFER_VIEW}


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
        STORE(INDEX(BUFFER_0, idx), LOAD(INDEX(BUFFER_1, idx)))
      -> STORE(INDEX(PARAM(0), idx), LOAD(INDEX(PARAM(1), idx)))
    with bindings recording {BUFFER_0: (PARAM(0), BUFFER_0), BUFFER_1: (PARAM(1), dep_of_BUFFER_1)}.
    """

    def parameter(node: Node) -> Gate:
        param = add_buffer(bindings, node)
        return Gate(param.as_ring(node.ring, node.domain) if node.ring is not None else param)

    def handle_after(after: Node) -> Gate | None:
        if after._device is None:
            raise RuntimeError("AFTER at a kernel boundary requires storage")
        if after.base.op in _storage_ops:
            return parameter(after)
        return None

    return rules([
        (pat.node(_storage_ops), parameter),
        (pat.after(Op.AFTER), handle_after),
    ])


def _split_store(store: Node) -> Node | None:
    """Turn a STORE into a compute or copy CALL, with the output buffer in slot 0."""
    dst, src = store.src
    if dst.base.op not in _storage_ops:
        return None

    src = src.unwrap(Op.AS_RING, Op.COPY)
    if src.base.op in _storage_ops:
        return dst.store_call(src)

    bindings: dict[Node, tuple[Node, Node]] = {}
    add_buffer(bindings, dst.base)

    lowered = rewrite(store, lower_ops + _parameterize(bindings), bottom_up=True)
    _, value = lowered.unwrap(Op.END).src
    stored = value.base
    inputs = [dep for _, dep in bindings.values()]
    if stored.op is Op.RANDOM:
        stream = Node.const(stored.arg.stream_id, dtypes.uint64)
        sampler = stored.replace(src=(*stored.src, Node.param(len(inputs), stream)), arg=stored.arg.dist)
        inputs.append(stream)
        lowered = lowered.substitute({stored: sampler})

    operand = stored.src[0] if is_conversion_store_value(value) else value
    info = KernelInfo(store.device, operand.ring or value.ring, operand.domain, name=f"ren_kernel_{stored.op.name.lower()}")
    return Node(Op.SINK, src=(lowered,), arg=info).call(*inputs)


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
    if body.arg.ring is not None:
        body = rewrite(body, lower_ring(body), bottom_up=True, name="lower_ring")
    body = rewrite(body, indexify, bottom_up=True, name="indexify")
    # Fold nested view offsets from the inside out after propagating indices.
    return rewrite(body, strip_ring + simple, name="strip_ring")
