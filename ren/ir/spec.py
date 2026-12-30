"""Structural rules for scheduled calls and compute kernels, and type rules for scalar expressions."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence

from ren.dtype import dtypes
from ren.engine.pattern import RuleSet, pat, rules
from ren.ir.node import AddrSpace, KernelInfo, Node, ParamArg, ProgramInfo, ToRingArg, ToRnsArg, python_alu
from ren.ir.op import AxisType, GroupOp, Op
from ren.ir.call import get_output_slots, store_target
from ren.ir.ranges import range_scopes, split_work_ranges
from ren.polydist import PolyDist
from ren.ring import RingSpec
from ren.utils import unwrap


def validate(nodes: Iterable[Node], ruleset: RuleSet) -> None:
    for node in nodes:
        if ruleset.match(node) is not True:
            raise ValueError(f"Invalid IR node: {node.op} ({node.dtype.name})")


scheduled_call = rules([
    (pat(Op.CALL, src=(pat.body(Op.SINK), ...)), lambda body: isinstance(body.arg, KernelInfo)),
    (pat(Op.CALL, src=(pat.body(Op.PROGRAM), ...)), lambda body: isinstance(body.arg, ProgramInfo)),
    (pat(Op.CALL, (pat.out(Op.PARAM).store(pat(Op.PARAM)), pat.dst, pat())), lambda out, dst: dst.device == out.device),
])


# AFTER orders accesses without changing the storage they name.
_buffer = pat({Op.BUFFER, Op.PARAM}).unwrap(Op.AFTER)


_storage = rules([
    (pat.n(Op.STORE, (pat.target, pat.value)), lambda n, target, value: None if n.dtype is dtypes.void and target.dtype is value.dtype else False),
    (pat.n(Op.SINK, pat({Op.STORE, Op.END}), dtype=dtypes.void), lambda n: bool(n.src)),
    (
        pat.n(Op.PARAM, (), dtype=dtypes.uints),
        lambda n: n.arg.addrspace is AddrSpace.GLOBAL if isinstance(n.arg, ParamArg) and n.arg.size is not None else None,
    ),
])

_scalar = pat(GroupOp.Elementwise | {Op.LOAD, Op.CONST, Op.AFTER, Op.RANGE, Op.SPECIAL})
scalar = _storage + rules([
    (pat.n(Op.CONST, (), dtype=dtypes.weakint), lambda n: isinstance(n.arg, int)),
    (pat.n(Op.INDEX, (pat.buf(Op.CONST_ARRAY), pat(dtype=dtypes.index))), lambda n, buf: n.dtype is buf.dtype),
    (pat.n(Op.INDEX, (_buffer, pat(dtype=dtypes.index))), lambda n: n.dtype is n.src[0].dtype),
    (_buffer.index(pat(dtype=dtypes.index)).store(_scalar), lambda: True),
    (pat.n(Op.AFTER, (pat.dst(Op.PARAM), pat({Op.END, Op.STORE}))), lambda n, dst: n.dtype is dst.dtype),
    # Registers hold one word type; wider values stay temporaries of a single iteration.
    (pat.n(Op.BUFFER, (), dtype=dtypes.uints), lambda n: isinstance(n.arg, ParamArg) and n.arg.addrspace is AddrSpace.REG and n.arg.buffer is None),
    (
        pat.n(Op.AFTER),
        lambda n: (
            None
            if n.src[0].base.op is not Op.BUFFER
            else n.dtype is n.src[0].dtype and len(n.src) >= 2 and all(dep.op in {Op.STORE, Op.END, Op.RANGE, Op.SPECIAL} for dep in n.src[1:])
        ),
    ),
    (
        pat.n({Op.RANGE, Op.SPECIAL}, (pat.size(_scalar.op, dtype=dtypes.index),), dtype=dtypes.index),
        lambda n, size: (
            isinstance(n.arg, tuple)
            and len(n.arg) == 2
            and isinstance(n.axis_type, AxisType)
            and isinstance(n.axis_id, int)
            and (n.axis_type is AxisType.LOOP or (size.const_val or 0) > 0)
        ),
    ),
    (pat.n(Op.END, (pat({Op.STORE, Op.END, Op.SINK}), pat(Op.RANGE)), dtype=dtypes.void), lambda n: n.arg is None),
    (
        pat.n(Op.CONST_ARRAY, (), dtype=(dtypes.uint32, dtypes.uint64)),
        lambda n: isinstance(n.arg, tuple) and bool(n.arg) and all(isinstance(v, int) and 0 <= v < 1 << (n.dtype.itemsize * 8) for v in n.arg),
    ),
    (pat(Op.CAST, (_scalar,), dtype=(*dtypes.uints, dtypes.uint128, dtypes.index, dtypes.bool)), lambda: True),
    (pat.n(Op.LOAD, (pat.ptr(Op.INDEX),)), lambda n, ptr: n.dtype is ptr.dtype),
    (pat.n(Op.AFTER, _scalar), lambda n: len(n.src) >= 2 and n.dtype is n.src[0].dtype),
    (
        pat.n(Op.BITREVERSE, (_scalar,), dtype=dtypes.index),
        lambda n: n.src[0].dtype is dtypes.index and isinstance(n.arg, int) and 0 < n.arg <= 64,
    ),
    (pat.n(Op.NEG, (_scalar,), dtype=(*dtypes.uints, dtypes.uint128, dtypes.index)), lambda n: n.dtype is n.src[0].dtype),
    (pat.n({Op.CMPEQ, Op.CMPLT}, (_scalar, _scalar), dtype=dtypes.bool), lambda n: n.src[0].dtype is n.src[1].dtype),
    (pat.n(Op.WHERE, (_scalar, _scalar, _scalar)), lambda n: n.src[0].dtype is dtypes.bool and n.dtype is n.src[1].dtype is n.src[2].dtype),
    (pat.n(GroupOp.Binary - {Op.CMPEQ, Op.CMPLT}, (_scalar, _scalar)), lambda n: n.dtype is n.src[0].dtype is n.src[1].dtype),
])

specialized_ops = GroupOp.Conversion | {Op.RANDOM}
specialized = _storage + rules([
    (pat(Op.PARAM).store(pat(specialized_ops)), lambda: True),
    (pat.n({Op.NTT, Op.INTT}, (pat.x(Op.PARAM),)), lambda n, x: n.arg is None and n.dtype is x.dtype),
    (pat.n(Op.RESCALE, (pat.x(Op.PARAM),)), lambda n, x: isinstance(n.arg, RingSpec) and n.dtype is x.dtype is n.arg.dtype),
    (pat.n(Op.TO_RING, (pat.x(Op.PARAM),)), lambda n, x: isinstance(n.arg, ToRingArg) and n.dtype is x.dtype is n.arg.ring.dtype),
    (
        pat.n(Op.TO_RNS, (pat.x(Op.PARAM, dtype=dtypes.uint32),)),
        lambda n, x: (
            isinstance(n.arg, ToRnsArg) and n.arg.limb_count > 0 and x.size == n.arg.ring.n * n.arg.limb_count and n.dtype is n.arg.ring.dtype
        ),
    ),
    (pat.n(Op.FROM_RNS, (pat(Op.PARAM),), dtype=dtypes.uint32), lambda n: n.arg is None),
    (pat.n(Op.PARAM, (), dtype=dtypes.uint64), lambda n: n.is_scalar_param or None),
    (
        pat.n(Op.RANDOM, (pat.key(Op.PARAM, dtype=dtypes.uint32), pat.stream(Op.PARAM, dtype=dtypes.uint64)), dtype=dtypes.uints),
        lambda n, key, stream: isinstance(n.arg, PolyDist) and not key.is_scalar_param and stream.is_scalar_param,
    ),
])

modular = scalar + rules([
    (
        pat.n(Op.MOD_REDUCE, (_scalar,), dtype=dtypes.uints),
        lambda n: n.arg is None and n.src[0].dtype in (n.dtype, dtypes.weakint),
    ),
])


_specialized_kernel = rules([(pat().sink(pat().store(pat(specialized_ops))), lambda: True)])


def _evaluate(node: Node, env: dict[Node, int]) -> int:
    """Value of an expression that is the same for every work item, given its loop variables."""
    if node.op is Op.RANGE and node.axis_type is AxisType.LOOP:
        return env[node]
    if node.op is Op.CONST:
        return node.arg
    if node.op is Op.LOAD and node.src[0].src[0].op is Op.CONST_ARRAY:
        table, index = node.src[0].src
        if not 0 <= (i := _evaluate(index, env)) < len(table.arg):
            raise ValueError("constant table index out of range")
        return table.arg[i]
    if node.op is Op.WHERE:
        return _evaluate(node.src[1 if _evaluate(node.src[0], env) else 2], env)
    if node.op is Op.CAST:
        value = _evaluate(node.src[0], env)
    elif node.op in python_alu:
        try:
            value = python_alu[node.op](*(_evaluate(source, env) for source in node.src))
        except ZeroDivisionError:
            raise ValueError("division by zero in a loop bound or index") from None
    else:
        raise ValueError(f"{node.op} differs between work items")
    # Python uses signed int64 indices and C/CUDA use uint64. Intermediates must agree too.
    if node.dtype is dtypes.index and not 0 <= value < 1 << 63:
        raise ValueError("loop bound or index must be in [0, 2**63)")
    return node.dtype.const(value)


def _iterations(loops: Sequence[Node], env: dict[Node, int], last_only: set[Node]) -> Iterator[dict[Node, int]]:
    """Assign the loop variables in turn, outermost first."""
    if not loops:
        yield env
        return
    loop = loops[0]
    indices = range(_evaluate(loop.src[0], env))
    for value in indices[-1:] if loop in last_only else indices:
        env[loop] = value
        yield from _iterations(loops[1:], env, last_only)


def _validate_structure(nodes: Sequence[Node], axes: tuple[Node, ...], mutable: Node | None) -> None:
    """Check loops, registers, and the planes written to shared or looped outputs."""
    ranges, ends = range_scopes(nodes)
    if ranges[nodes[-1]]:
        raise ValueError("kernel uses a RANGE that no END closes")

    def values(expr: Node, user: Node | None = None, *, bounds_only: bool = False) -> list[int]:
        """Enumerate the serial iterations only. Each work item uses the same offset."""
        active = ranges[expr if user is None else user].difference(axes)
        loops = sorted(active, key=ends.__getitem__, reverse=True)
        # An index using a loop variable only in nonnegative index adds/multiplies
        # is largest on its last iteration. Keep enumerating dependent bounds.
        last_only = set(loops) if bounds_only else set()
        if last_only:
            for node in expr.toposort():
                if node.op is Op.RANGE:
                    last_only.difference_update(ranges[node.src[0]])
                elif node.dtype is not dtypes.index or node.op not in {Op.ADD, Op.MUL}:
                    last_only.difference_update(ranges[node])
        return [_evaluate(expr, env) for env in _iterations(loops, {}, last_only)]

    register_slots = []
    for pos, node in enumerate(nodes):
        if node.op is Op.BUFFER:
            register_slots.append(node.arg.slot)
        elif node.op is Op.END:
            body, loop = node.src
            if ends[loop] != pos or loop not in ranges[body]:
                raise ValueError("END must close one active RANGE exactly once")
    loops = [loop for loop in ends if loop.axis_type in (AxisType.LOOP, AxisType.WEAK)]
    if len({loop.axis_id for loop in loops}) != len(loops) or len(set(register_slots)) != len(register_slots):
        raise ValueError("kernel requires one RANGE per loop id and one BUFFER per register slot")
    for loop in ends:
        values(loop.src[0])

    # Lowering owns initialization, bounds and work-item isolation for mutable
    # outputs. Here we check that AFTER orders accesses from one initial STORE.
    if mutable is not None and (nodes[-1].arg.device != "c" or len(axes) != 1 or axes[0].axis_type is not AxisType.WEAK):
        raise ValueError("mutable output requires an outer work range in a C kernel")

    # Two accesses to mutable storage, one of them a STORE, need a dependency path.
    accesses: defaultdict[Node, list[Node]] = defaultdict(list)
    own: dict[Node, int] = {}
    reached: dict[Node, int] = {}  # Accesses a node depends on, as a set of their bits.
    for node in nodes if register_slots or mutable is not None else ():
        seen = 0
        for i, source in enumerate(node.src):
            seen |= reached[source]
            if source.op in {Op.BUFFER, Op.AFTER} and source.base.op is Op.BUFFER and (i or node.op not in {Op.INDEX, Op.AFTER}):
                raise ValueError("a register can only be indexed or ordered with AFTER")
            if source.op is Op.AFTER and source.base is mutable and (i or node.op is not Op.INDEX):
                raise ValueError("a mutable output must be indexed after AFTER")
        if node.op is Op.AFTER and node.base is mutable:
            prev = node.src[1].unwrap(Op.END)
            if prev.op is not Op.STORE or store_target(prev) is not mutable:
                raise ValueError("AFTER must follow a STORE to the same output")
        if node.op in {Op.LOAD, Op.STORE} and ((buf := node.src[0].src[0].base).op is Op.BUFFER or buf is mutable):
            ptr, idx = node.src[0].src
            if buf is mutable:
                if ptr is mutable and (node.op is not Op.STORE or accesses[buf] or axes[0] not in ranges[node]):
                    raise ValueError("mutable output requires one direct STORE per work item")
            elif not all(0 <= i < buf.arg.size for i in values(idx, bounds_only=True)):
                raise ValueError("register index out of range")
            own[node] = 1 << len(own)
            seen |= own[node]
            accesses[buf].append(node)
        reached[node] = seen
    for group in accesses.values():
        for store in (node for node in group if node.op is Op.STORE):
            if any(other is not store and not (reached[other] & own[store] or reached[store] & own[other]) for other in group):
                raise ValueError("accesses around a STORE must be ordered by dependencies")

    # Each iteration writes a plane. Planes written to one parameter must not overlap.
    # Construct the dense work-item index symbolically, with local x varying fastest.
    axis, extent = None, 1
    for a in sorted(axes, key=lambda a: (a.axis_type, -a.axis_id)):
        size = unwrap(a.src[0].const_val)
        axis = a if axis is None else axis * size + a
        extent *= size
    explicit = bool(axes and axes[0].axis_type is not AxisType.WEAK)
    outputs = [s for s in nodes[-1].stores if (buf := store_target(s)).op is Op.PARAM and buf is not mutable]
    # A single contiguous row per work item is also disjoint by construction.
    if not explicit and axis is not None and len(outputs) == 1 and len(serial := ranges[outputs[0]] - {axis}) == 1:
        (loop,) = serial
        length, store = loop.src[0].const_val, outputs[0]
        if length and extent * length <= min(store_target(store).arg.size, 1 << 63) and store.src[0].src[1] is axis * length + loop:
            return
    planes: defaultdict[Node, list[int]] = defaultdict(list)
    checked: set[Node] = set()
    for store in outputs:
        buf = store_target(store)
        idx = store.src[0].src[1]
        base, offset = idx, Node.const(0, dtypes.index)
        if idx is not axis and idx.op is Op.ADD:
            base, offset = idx.src if idx.src[0] is axis else idx.src[::-1]
        try:
            written = values(offset, store) if base is axis else None
        except ValueError:
            written = None
        if explicit or ranges[store].difference(axes) or planes[buf]:
            checked.add(buf)
        planes[buf].extend(written if written is not None else [-1])
    for buf in checked:
        written = planes[buf]
        if len(set(written)) != len(written) or any(offset < 0 or offset % extent or offset + extent > buf.arg.size for offset in written):
            raise ValueError("generated kernel requires disjoint in-bounds stores to a shared output slot")


def validate_kernel(nodes: Sequence[Node], *, lowered: bool = False) -> None:
    """Check the structure, argument slots, and dependencies of a compute kernel."""
    kernel = nodes[-1]
    if kernel.op is not Op.SINK or not isinstance(kernel.arg, KernelInfo):
        raise ValueError("kernel requires a SINK with KernelInfo")
    is_specialized = _specialized_kernel.match(kernel) is True
    validate(nodes, specialized if is_specialized else modular)
    slots = [n.arg.slot for n in nodes if n.op is Op.PARAM]
    if len(set(slots)) != len(slots):
        raise ValueError("kernel requires one PARAM definition per slot")
    ops = {n.op for n in nodes}

    if kernel.arg.ring is None and (is_specialized or Op.MOD_REDUCE in ops):
        raise ValueError("polynomial kernels require a ring")
    if is_specialized:
        (store,) = kernel.src
        if (value := store.src[1]).op is Op.TO_RING:
            # TO_RING launches one work item per source coefficient and writes every destination plane.
            src, dst = kernel.arg.ring, value.arg.ring
            if src.n != dst.n:
                raise ValueError(f"ring degree mismatch: {src.n} != {dst.n}")
            if src.dtype is not dst.dtype:
                raise ValueError(f"ring dtype mismatch: {src.dtype} != {dst.dtype}")
            if value.src[0].arg.size != src.storage_size:
                raise ValueError("TO_RING input size must match the source ring")
            if store.src[0].arg.size != dst.storage_size:
                raise ValueError("TO_RING output size must match the destination ring")
        return

    if lowered:
        axes, effects = tuple(n for n in nodes if n.op is Op.SPECIAL), kernel.src
        if any(axis.axis_type not in (AxisType.GLOBAL, AxisType.LOCAL) for axis in axes):
            raise ValueError("SPECIAL requires a GLOBAL or LOCAL axis")
    else:
        if Op.SPECIAL in ops:
            raise ValueError("SPECIAL is only valid in a lowered kernel")
        axes, effects = split_work_ranges(kernel)
    inner_axes = {n.axis_type for n in nodes if n.op is Op.RANGE and n not in axes}
    weak = any(axis.axis_type is AxisType.WEAK for axis in axes)
    if AxisType.WEAK in inner_axes or (weak and len(axes) != 1):
        raise ValueError("a kernel supports one outer work range")
    if inner_axes - {AxisType.LOOP} or (not weak and any(axis.axis_id not in range(3) for axis in axes)):
        raise ValueError("workgroup axes must be outer ranges with dimensions 0, 1 or 2")
    if len({axis.arg for axis in axes}) != len(axes):
        raise ValueError("duplicate workgroup axis")
    if Op.MOD_REDUCE in ops and (not weak or axes[0].src[0].const_val != kernel.arg.ring.storage_size):
        raise ValueError("work range must match the ring's storage size for modular arithmetic")
    outputs = set(get_output_slots(kernel))
    ordered = {n.base for n in nodes if n.op is Op.AFTER and n.base.op is Op.PARAM}
    if ordered and (len(ordered) != 1 or outputs != {p.arg.slot for p in ordered}):
        raise ValueError("AFTER requires a single mutable output")
    if ordered or Op.BUFFER in ops or inner_axes or (axes and not weak) or len(outputs) != len(kernel.stores):
        _validate_structure(nodes, axes, next(iter(ordered), None))
    elif set(kernel.stores) != set(effects):
        raise ValueError("kernel must contain only top-level STOREs")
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
