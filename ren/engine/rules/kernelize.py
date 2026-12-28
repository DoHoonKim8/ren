from ren.context import DEBUG
from ren.engine.pattern import pat, rewrite, rules
from ren.ir import GroupOp, Op
from ren.ir.node import KernelInfo, Node
from ren.dtype import dtypes

from .bufferize import bufferize, bufferize_to_store, buffer_views
from .indexing import indexify
from .modular import insert_mod_reductions
from .simplify import simple


def add_buffer(bindings: dict[Node, tuple[Node, Node]], dep: Node) -> Node:
    """Add a buffer argument and return its parameter, preserving all producer dependencies."""
    buf = dep.base
    if buf not in bindings:
        bindings[buf] = (Node.param(len(bindings), buf), dep)
    param, prior = bindings[buf]
    if prior is not dep and dep is not buf:
        bindings[buf] = (param, dep if prior is buf else buf.after(prior, dep))
    return param


def _split_kernel(effect: Node) -> Node:
    """Replace storage references with kernel parameters and bind them at the call site."""
    target, value = effect.unwrap(Op.END).src
    if effect.op is Op.STORE and (src := value.unwrap(Op.AS_RING, Op.COPY)).has_buffer_identity:
        return target.store_call(src)

    bindings: dict[Node, tuple[Node, Node]] = {}

    def parameter(node: Node) -> Node | None:
        buf = node.base
        if buf.op not in GroupOp.Defines and buf.op is not Op.BUFFER_VIEW:
            return None
        return add_buffer(bindings, node)

    body = effect.map(parameter)
    inputs = [dep for _, dep in bindings.values()]
    stored = value.base
    if stored.op is Op.RANDOM:
        stream = Node.const(stored.arg.stream_id, dtypes.uint64)
        sampler = body.src[1].base
        sampler = sampler.replace(src=(*sampler.src, Node.param(len(inputs), stream)), arg=stored.arg.dist)
        inputs.append(stream)
        body = body.src[0].store(sampler)

    dest = target.unwrap(Op.INDEX)
    source = stored.src[0].unwrap(Op.AFTER) if stored.op in GroupOp.Conversion else dest
    ring, domain = source.arg if source.op is Op.AS_RING else (dest.ring, dest.domain)
    info = KernelInfo(dest.device, ring, domain, name=f"ren_kernel_{stored.op.name.lower()}")
    return Node.sink(body).replace(arg=info).call(*inputs)


split_kernels = rules([(pat.effect({Op.STORE, Op.END}), _split_kernel)])


def kernelize(root: Node) -> Node:
    """Decide which values need buffers and split their indexed stores into kernel calls."""
    root = bufferize(root)
    root = rewrite(root, bufferize_to_store + buffer_views, name="stores")
    root = rewrite(root, indexify, bottom_up=True, name="indexify")
    root = rewrite(root, simple, name="simplify")
    if DEBUG:
        assert not any(n.op in {Op.ROTATE, Op.AUTOMORPHISM} for n in root.toposort()), "unindexed ring operation"
    root = rewrite(root, split_kernels, bottom_up=True, name="split kernels")
    return root.map(insert_mod_reductions, enter_calls=True)
