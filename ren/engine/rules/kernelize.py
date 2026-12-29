from ren.context import DEBUG
from ren.engine.pattern import pat, rewrite, rules
from ren.ir import GroupOp, Op
from ren.ir.node import KernelInfo, Node
from ren.dtype import dtypes

from .bufferize import bufferize, bufferize_to_store, buffer_views
from .indexing import indexify
from .modular import insert_mod_reductions
from .pointwise_fusion import fuse_pointwise
from .simplify import simple


def _split_kernel(effect: Node) -> Node:
    """Bind one store or a group of stores to a single set of kernel parameters."""
    target, value = effect.unwrap(Op.END, Op.SINK).src
    if effect.op is Op.STORE and (src := value.unwrap(Op.AS_RING, Op.COPY)).has_buffer_identity:
        return target.store_call(src)

    bindings: dict[Node, tuple[Node, Node]] = {}

    def parameter(node: Node) -> Node | None:
        buf = node.base
        if buf.op not in GroupOp.Defines and buf.op is not Op.BUFFER_VIEW:
            return None
        if buf not in bindings:
            bindings[buf] = (Node.param(len(bindings), buf), node)
        param, bound_arg = bindings[buf]
        if node not in (bound_arg, buf):
            bindings[buf] = (param, node if bound_arg is buf else buf.after(bound_arg, node))
        return param

    body = effect.map(parameter)
    inputs = [arg for _, arg in bindings.values()]
    stored = value.base
    if stored.op is Op.RANDOM:
        stream = Node.const(stored.arg.stream_id, dtypes.uint64)
        sampler = body.src[1].base
        sampler = sampler.replace(src=(*sampler.src, Node.param(len(inputs), stream)), arg=stored.arg.dist)
        inputs.append(stream)
        body = body.src[0].store(sampler)

    dst = target.unwrap(Op.INDEX)
    src_ring = stored.src[0].ring if stored.op in GroupOp.Conversion else None
    info = KernelInfo(dst.device, src_ring or dst.ring, name=f"ren_kernel_{stored.op.name.lower()}")
    return Node.sink(body).replace(arg=info).call(*inputs)


split_kernels = rules([(pat.effect({Op.STORE, Op.END}), _split_kernel)])


def kernelize(root: Node, tile_size: int) -> Node:
    """Decide which values need buffers and split their indexed stores into kernel calls."""
    root = bufferize(root)
    root = rewrite(root, bufferize_to_store + buffer_views, name="stores")
    root = rewrite(root, indexify, bottom_up=True, name="indexify")
    root = rewrite(root, simple, name="simplify")
    if DEBUG:
        assert not any(n.op in {Op.ROTATE, Op.AUTOMORPHISM} for n in root.toposort()), "unindexed ring operation"
    split = fuse_pointwise(root, tile_size) + split_kernels if tile_size > 1 else split_kernels
    root = rewrite(root, split, bottom_up=True, name="split kernels")
    return root.map(insert_mod_reductions, enter_calls=True)
