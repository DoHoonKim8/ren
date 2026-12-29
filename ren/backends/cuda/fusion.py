"""Optional fusions on private CUDA allocations before memory planning."""

from collections import defaultdict
from dataclasses import replace

from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Node, Op
from ren.ir.call import get_output_slots
from ren.ring import Domain


def _conversion(call: Node, op: Op) -> bool:
    if call.body.op != Op.SINK or len(call.body.src) != 1 or len(call.inputs) != 2:
        return False
    store = call.body.src[0]
    if store.op != Op.STORE:
        return False
    dst, value = store.src
    return (
        value.op == op
        and dst.op == Op.PARAM
        and dst.arg.slot == 0
        and value.src[0].op == Op.PARAM
        and value.src[0].arg.slot == 1
        and value.dtype == dtypes.uint32
        and Device.is_cuda(call.body.arg.device)
    )


def _uses(linear: Node) -> dict[Node, list[int]]:
    uses = defaultdict(list)
    for i, call in enumerate(linear.src):
        for x in call.inputs:
            uses[x.storage_base].append(i)
    return uses


def fuse_permutations(linear: Node) -> Node:
    """Scatter a pointwise producer's results directly into their NTT automorphism outputs."""
    uses = _uses(linear)
    calls = list(linear.src)
    omit = set()
    for i, producer in enumerate(calls):
        body = producer.body
        if body.op is not Op.SINK or body.arg.domain is not Domain.NTT or not Device.is_cuda(producer.device):
            continue
        ring = body.arg.ring
        if not ring or ring.dtype != dtypes.uint32:
            continue
        if i in omit or any(store.op is not Op.STORE for store in body.src):
            continue
        slots = get_output_slots(body)
        if len(set(slots)) != len(body.src):
            continue
        inputs = list(producer.inputs)
        stores = []
        for store in body.src:
            target, value = store.src
            stores.append(store)
            if target.op is not Op.INDEX or target.src[0].op is not Op.PARAM or target.src[1] is not Node.gidx(ring.storage_size):
                continue
            param, idx = target.src
            slot = param.arg.slot
            tmp = inputs[slot]
            if tmp.op is not Op.ALLOC or len(uses[tmp]) != 2 or uses[tmp][0] != i:
                continue
            j = uses[tmp][1]
            reader = calls[j]
            if reader.body.op is not Op.SINK or len(reader.body.src) != 1 or reader.body.src[0].op is not Op.STORE or len(reader.inputs) != 2:
                continue
            dst, src = reader.inputs
            if src is not tmp or dst.op is not Op.ALLOC or uses[dst][0] != j or reader.device != producer.device:
                continue
            info = reader.body.arg
            if info.domain is not Domain.NTT or info.ring != body.arg.ring or dst.size != tmp.size:
                continue
            out, read = reader.body.src[0].src
            if (
                out.op is not Op.INDEX
                or out.src[0].op is not Op.PARAM
                or out.src[0].arg.slot != 0
                or read is not Node.param(1, tmp).index(idx).load()
            ):
                continue
            scatter = out.src[1]
            if any(n.op in {Op.PARAM, Op.LOAD} for n in scatter.toposort()):
                continue
            stores[-1] = param.index(scatter).store(value)
            inputs[slot] = dst
            omit.add(j)
        if tuple(stores) != body.src:
            calls[i] = body.replace(src=tuple(stores), arg=replace(body.arg, name="ren_fused_scatter")).call(*inputs)
    return linear.replace(src=tuple(c for i, c in enumerate(calls) if i not in omit))


def fuse_transform_views(linear: Node) -> Node:
    """Evaluate overlapping transforms once when a single call covers all requested limbs."""
    uses = _uses(linear)
    writes = defaultdict(list)
    for i, c in enumerate(linear.src):
        for s in get_output_slots(c.body):
            writes[c.inputs[s].storage_base].append(i)
    groups = defaultdict(list)
    for i, c in enumerate(linear.src):
        if not (_conversion(c, Op.NTT) or _conversion(c, Op.INTT)):
            continue
        out, src = c.inputs
        base, start = src.buffer_view
        if (
            out.op is not Op.ALLOC
            or uses[out][0] != i
            or base.op is not Op.ALLOC
            or writes[out] != [i]
            or len(writes[base]) != 1
            or writes[base][0] >= i
        ):
            continue
        ring = c.body.arg.ring
        groups[c.device, base, start, c.body.src[0].src[1].op, ring.n].append(i)
    calls = list(linear.src)
    remap = {}
    omit = set()
    for ids in groups.values():
        if len(ids) < 2:
            continue
        full = max(ids, key=lambda i: calls[i].inputs[0].size)
        whole = calls[full]
        ring = whole.body.arg.ring
        if not all(calls[i].body.arg.ring.moduli == ring.moduli[: len(calls[i].body.arg.ring.moduli)] for i in ids):
            continue
        for i in ids:
            if i != full:
                tmp = calls[i].inputs[0]
                remap[tmp] = whole.inputs[0].view(tmp.size, 0)
        calls[ids[0]] = whole
        omit.update(ids[1:])
    return linear.replace(src=tuple(c for i, c in enumerate(calls) if i not in omit)).substitute(remap)


def schedule_fusion(linear: Node, *, tuned: bool, triple: bool = True) -> Node:
    """Experimental schedules for private uint32 work on Blackwell. Use before lowering."""
    from ren.backends.cuda.ntt_fusion import schedule_rows
    from ren.backends.cuda.renderer import CUDARenderer
    from ren.backends.cuda.rescale_bconv import fuse_rescale_bconv
    from ren.backends.cuda.rescale_fusion import fuse_rescales

    devices = {c.device for c in linear.src}
    if len(devices) != 1 or not Device.is_cuda(device := devices.pop()):
        return linear
    renderer = Device.renderer_for(device)
    if not isinstance(renderer, CUDARenderer) or renderer.arch != "sm_120":
        return linear
    linear = fuse_transform_views(linear)
    linear = fuse_rescale_bconv(linear, 3, specialize=True)
    linear = fuse_permutations(linear)
    linear = fuse_rescales(linear, standalone=tuned)
    return schedule_rows(linear, fuse=True, streaming=tuned, triple=triple)
