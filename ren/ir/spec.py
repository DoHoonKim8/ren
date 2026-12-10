"""Structural rules for compute kernels and type rules for scalar expressions."""

from collections import defaultdict
from collections.abc import Iterable, Sequence

from ren.dtype import dtypes
from ren.engine.pattern import RuleSet, pat, rules
from ren.engine.rules.indexing import gidx_offset
from ren.ir.node import Node, ParamArg, RandomArg, ToRingArg, ToRnsArg
from ren.ir.op import GroupOp, Op
from ren.kernel import KernelInfo, get_output_slots
from ren.ring import RingSpec


def validate(nodes: Iterable[Node], ruleset: RuleSet) -> None:
    for node in nodes:
        if ruleset.match(node) is not True:
            raise ValueError(f"Invalid IR node: {node.op} ({node.dtype.name})")


_indexed_output = pat(Op.PARAM).index(pat(dtype=dtypes.index))


_storage = rules([
    (pat.n(Op.STORE, (pat.target, pat.value)), lambda n, target, value: None if n.dtype is target.dtype is value.dtype else False),
    (pat.n(Op.SINK, pat(Op.STORE)), lambda n: isinstance(n.arg, KernelInfo) and n.arg.ring is not None and bool(n.src)),
    (pat.n(Op.PARAM, (), dtype=dtypes.uints), lambda n: isinstance(n.arg, ParamArg)),
    (pat.n(Op.DEVICE, (), dtype=dtypes.void), lambda n: isinstance(n.arg, str)),
    (pat.n(Op.GIDX, (), dtype=dtypes.index), lambda n: n.arg in (None, 0)),
    (pat.n(Op.INDEX, (pat.buf({Op.PARAM, Op.CONST_ARRAY}), pat(dtype=dtypes.index))), lambda n, buf: n.dtype is buf.dtype),
])

_scalar = pat(GroupOp.Elementwise | {Op.GIDX, Op.LOAD, Op.CONST, Op.AFTER})
scalar = _storage + rules([
    (_indexed_output.store(_scalar), lambda: True),
    (pat.n(Op.PARAM, (), dtype=dtypes.float64), lambda n: isinstance(n.arg, ParamArg)),
    (pat.n(Op.CONST, (), dtype=dtypes.float64), lambda n: isinstance(n.arg, float)),
    (
        pat.n(Op.CONST_ARRAY, (), dtype=(dtypes.uint32, dtypes.uint64)),
        lambda n: isinstance(n.arg, tuple) and bool(n.arg) and all(isinstance(v, int) and 0 <= v < 1 << (n.dtype.itemsize * 8) for v in n.arg),
    ),
    (pat.n(Op.CONST, (), dtype=dtypes.weakint), lambda n: isinstance(n.arg, int)),
    (pat.n(Op.CAST, (pat.x(dtype=dtypes.float64),)), lambda n, x: n.dtype in dtypes.uints),
    (pat(Op.CAST, (_scalar,), dtype=(*dtypes.uints, dtypes.uint128, dtypes.index, dtypes.bool)), lambda: True),
    (pat.n(Op.CAST, (_scalar,), dtype=dtypes.float64), lambda n: n.src[0].dtype in (*dtypes.uints, dtypes.weakint)),
    (pat.n(Op.LOAD, (pat.ptr(Op.INDEX),)), lambda n, ptr: n.dtype is ptr.dtype),
    (pat.n(Op.AFTER, _scalar), lambda n: len(n.src) >= 2 and n.dtype is n.src[0].dtype),
    (
        pat.n(Op.BITREVERSE, (_scalar,), dtype=dtypes.index),
        lambda n: n.src[0].dtype is dtypes.index and isinstance(n.arg, int) and 0 < n.arg <= 64,
    ),
    (pat.n(Op.NEG, (_scalar,), dtype=(*dtypes.uints, dtypes.uint128, dtypes.index)), lambda n: n.dtype is n.src[0].dtype),
    (pat.n({Op.CMPEQ, Op.CMPLT}, (_scalar, _scalar), dtype=dtypes.bool), lambda n: n.src[0].dtype is n.src[1].dtype),
    (pat.n(Op.WHERE, (_scalar, _scalar, _scalar)), lambda n: n.src[0].dtype is dtypes.bool and n.dtype is n.src[1].dtype is n.src[2].dtype),
    (pat.n(Op.FDIV, (_scalar, _scalar), dtype=dtypes.float64), lambda n: n.src[0].dtype is n.src[1].dtype is dtypes.float64),
    (
        pat.n(GroupOp.Binary - {Op.CMPEQ, Op.CMPLT, Op.FDIV}, (_scalar, _scalar)),
        lambda n: n.dtype is n.src[0].dtype is n.src[1].dtype and (n.dtype is not dtypes.float64 or n.op in {Op.ADD, Op.SUB, Op.MUL}),
    ),
])

specialized_ops = frozenset({Op.NTT, Op.INTT, Op.RESCALE, Op.TO_RING, Op.TO_RNS, Op.FROM_RNS, Op.RANDOM})
specialized = _storage + rules([
    (pat(Op.PARAM).store(pat(specialized_ops)), lambda: True),
    (_indexed_output.store(pat(specialized_ops)), lambda: True),
    (pat.n({Op.NTT, Op.INTT}, (pat.x(Op.PARAM),)), lambda n, x: n.arg is None and n.dtype is x.dtype),
    (pat.n(Op.RESCALE, (pat.x(Op.PARAM),)), lambda n, x: isinstance(n.arg, RingSpec) and n.dtype is x.dtype is n.arg.dtype),
    (pat.n(Op.TO_RING, (pat.x(Op.PARAM),)), lambda n, x: isinstance(n.arg, ToRingArg) and n.dtype is x.dtype is n.arg.ring.dtype),
    (
        pat.n(Op.TO_RNS, (pat(Op.PARAM, dtype=dtypes.uint32),)),
        lambda n: isinstance(n.arg, ToRnsArg) and n.arg.limb_count > 0 and n.dtype is n.arg.ring.dtype,
    ),
    (pat.n(Op.FROM_RNS, (pat(Op.PARAM),), dtype=dtypes.uint32), lambda n: n.arg is None),
    (pat.n(Op.RANDOM, (pat(Op.PARAM, dtype=dtypes.uint32),), dtype=dtypes.uints), lambda n: isinstance(n.arg, RandomArg)),
])

modular = scalar + rules([
    (
        pat.n(Op.MOD_REDUCE, (_scalar,), dtype=dtypes.uints),
        lambda n: n.arg is None and n.src[0].dtype in (n.dtype, dtypes.weakint),
    ),
])


_specialized_kernel = rules([(pat().sink(pat().store(pat(specialized_ops))), lambda: True)])


def _validate_packed_stores(kernel: Node) -> None:
    """Repeated stores to one parameter must each write a separate, in-bounds GIDX plane."""
    extent = kernel.arg.ring.storage_size
    indices: defaultdict[Node, list[Node]] = defaultdict(list)
    for store in kernel.src:
        buf, idx = store.src[0].src
        indices[buf].append(idx)
    for buf, writes in indices.items():
        if len(writes) == 1:
            continue
        seen: set[int] = set()
        for idx in writes:
            # Each aligned offset writes [offset, offset + extent).
            offset = gidx_offset(idx, extent)
            if offset is None or offset in seen or offset + extent > buf.arg.size:
                raise ValueError("generated kernel requires disjoint in-bounds stores to a shared output slot")
            seen.add(offset)


def validate_kernel(nodes: Sequence[Node]) -> None:
    """Check the structure, argument slots, and dependencies of a compute kernel."""
    kernel = nodes[-1]
    if kernel.op is not Op.SINK:
        raise ValueError("kernel requires a SINK")
    is_specialized = _specialized_kernel.match(kernel) is True
    validate(nodes, specialized if is_specialized else modular)
    slots = [n.arg.slot for n in nodes if n.op is Op.PARAM]
    if len(set(slots)) != len(slots):
        raise ValueError("kernel requires one PARAM definition per slot")
    if {n for n in nodes if n.op is Op.STORE} != set(kernel.src):
        raise ValueError("kernel must contain only top-level STOREs")

    if is_specialized:
        return

    outputs = set(get_output_slots(kernel))
    if len(outputs) != len(kernel.src):
        _validate_packed_stores(kernel)
    definitions = {s for n in nodes if n.op is Op.AFTER for s in n.src[1:]}
    for node in nodes:
        if node.op is Op.LOAD:
            buffer = node.src[0].src[0]
            if buffer.op is Op.PARAM and buffer.arg.slot in outputs:
                raise ValueError("generated kernel cannot read its output slots")
        if node.op is Op.MOD_REDUCE:
            (value,) = node.src
            if value.base.op in GroupOp.ReducedInputs and (value.op is Op.AFTER or value in definitions):
                raise ValueError("AFTER cannot split a modular instruction")
