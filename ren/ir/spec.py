"""Structural rules for scheduled calls and compute kernels, and type rules for scalar expressions."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from functools import cache
from math import prod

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


def _buffer_after(n: Node) -> bool | None:
    buf, *deps = n.src
    if buf.base.op is not Op.BUFFER:
        return None
    if n.dtype is not buf.dtype or not deps:
        return False
    if buf.base.arg.addrspace is AddrSpace.LOCAL:
        return buf.op is Op.BUFFER and len(deps) == 1 and deps[0].op is Op.BARRIER
    return all(dep.op in {Op.STORE, Op.END, Op.RANGE, Op.SPECIAL} for dep in deps)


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
    # Internal buffers hold one word type. Wider values stay temporaries.
    (
        pat.n(Op.BUFFER, (), dtype=dtypes.uints),
        lambda n: (
            isinstance(n.arg, ParamArg)
            and n.arg.buffer is None
            and isinstance(n.arg.size, int)
            and (n.arg.addrspace is AddrSpace.REG or (n.arg.addrspace is AddrSpace.LOCAL and isinstance(n.arg.slot, int) and n.arg.slot >= 0))
        ),
    ),
    (pat.n(Op.AFTER), _buffer_after),
    (pat.n(Op.BARRIER, pat(Op.STORE), dtype=dtypes.void), lambda n: bool(n.src) and n.arg is None),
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


def _iterations(loops: Sequence[Node], env: dict[Node, int]) -> Iterator[dict[Node, int]]:
    """Assign the loop variables in turn, outermost first."""
    if not loops:
        yield env
        return
    for value in range(_evaluate(loops[0].src[0], env)):
        env[loops[0]] = value
        yield from _iterations(loops[1:], env)


type _Layout = tuple[tuple[int, ...], tuple[int, ...]]


class _Workgroup:
    """Prove addresses as a grid stride per GLOBAL axis and an offset per LOCAL lane."""

    def __init__(self, axes: tuple[Node, ...]):
        self.grid = {a: unwrap(a.src[0].const_val) for a in axes if a.axis_type is AxisType.GLOBAL}
        local = {a: unwrap(a.src[0].const_val) for a in axes if a.axis_type is AxisType.LOCAL}
        self.width = prod(local.values())
        if self.width > 1024:
            raise ValueError("a workgroup supports at most 1024 lanes")
        self.zeros = (0,) * len(self.grid)
        self.layouts: dict[Node, _Layout] = {}
        for axis in self.grid:
            self.layouts[axis] = tuple(int(a is axis) for a in self.grid), (0,) * self.width
        step = 1
        for axis, size in local.items():
            self.layouts[axis] = self.zeros, tuple(i // step % size for i in range(self.width))
            step *= size

    def _maximum(self, strides: tuple[int, ...], offsets: tuple[int, ...]) -> int:
        return max(offsets) + sum(s * (size - 1) for s, size in zip(strides, self.grid.values(), strict=True))

    def layout(self, n: Node) -> _Layout:
        if n in self.layouts:
            return self.layouts[n]
        if n.op is Op.SHL:
            shift = _evaluate(n.src[1], {})
            if not 0 <= shift < 63:
                raise ValueError("invalid shift in workgroup address")
            return self.layout(n.src[0] * (1 << shift))
        if n.op not in (Op.ADD, Op.MUL, Op.IDIV, Op.MOD):
            # Includes casts and constants. Reject expressions with unmodelled lane or grid dependencies.
            return self.zeros, (_evaluate(n, {}),) * self.width
        (sx, x), (sy, y) = map(self.layout, n.src)
        if n.op is Op.ADD:
            strides = tuple(a + b for a, b in zip(sx, sy, strict=True))
        elif not any(sx) and not any(sy):
            strides = self.zeros
        elif n.op is Op.MUL and not any(sy) and min(y) == max(y):
            strides = tuple(a * y[0] for a in sx)
        elif n.op is Op.MUL and not any(sx) and min(x) == max(x):
            strides = tuple(b * x[0] for b in sy)
        else:
            raise ValueError("workgroup addresses must be affine in grid coordinates")
        if n.op in (Op.IDIV, Op.MOD) and 0 in y:
            raise ValueError("division by zero in workgroup address")
        offsets = tuple(map(python_alu[n.op], x, y))
        if self._maximum(strides, offsets) >= 1 << 63:
            raise ValueError("workgroup index overflow")
        self.layouts[n] = strides, offsets
        return strides, offsets

    def address(self, access: Node) -> _Layout:
        buf, idx = access.src[0].src
        strides, offsets = self.layout(idx)
        if self._maximum(strides, offsets) >= buf.base.arg.size:
            raise ValueError("workgroup access out of bounds")
        if buf.base.op is Op.BUFFER and any(strides):
            raise ValueError("shared offsets must be independent of the block")
        return strides, offsets


def _validate_shared(group: _Workgroup, shared: list[Node], barriers: list[Node]) -> None:
    writes = {n for n in shared if n.op is Op.STORE}
    deps = [s for barrier in barriers for s in barrier.src]
    if not writes or set(deps) != writes or len(deps) != len(writes):
        raise ValueError("each shared store must feed exactly one barrier")

    # A barrier publishes one round. Later rounds reuse exactly the same locations.
    writers: list[dict[tuple[Node, int], tuple[int, Node]]] = []
    for r, barrier in enumerate(barriers):
        current = {}
        for store in barrier.src:
            buf = store.src[0].src[0]
            expected = buf.base.after(barriers[r - 1]) if r else buf.base
            if buf is not expected:
                raise ValueError("shared stores must follow the previous barrier")
            _, offsets = group.address(store)
            for lane, offset in enumerate(offsets):
                key = (buf.base, offset)
                if key in current:
                    raise ValueError("shared stores must be disjoint")
                current[key] = lane, store
        if r and current.keys() != writers[-1].keys():
            raise ValueError("shared reuse must preserve the initialized locations")
        writers.append(current)

    @cache
    def dependencies(store: Node):
        return store.toposort()

    for read in shared:
        if read.op is not Op.LOAD:
            continue
        buf = read.src[0].src[0]
        if buf.op is not Op.AFTER:
            raise ValueError("shared reads require a barrier")
        r = barriers.index(buf.src[1])
        _, offsets = group.address(read)
        for lane, offset in enumerate(offsets):
            key = (buf.base, offset)
            if key not in writers[r]:
                raise ValueError("shared reads must address a published location")
            if r + 1 < len(writers):
                owner, store = writers[r + 1][key]
                if lane != owner or read not in dependencies(store):
                    raise ValueError("a reused location must be read by its next writer before overwrite")


def _validate_global(group: _Workgroup, nodes: Sequence[Node], barriers: list[Node], reads: set[Node]) -> None:
    if reads:
        # A common barrier must depend on every old value and precede every global write.
        stores = [s for s in nodes[-1].stores if store_target(s).op is Op.PARAM]
        before = [b for b in barriers if reads.issubset(b.toposort())]
        if not any(all(b in s.toposort() for s in stores) for b in before):
            raise ValueError("in-place output reads and writes must be separated by a common barrier")

    # Each grid coordinate occupies its own mixed-radix digit. Local offsets must leave these digits clear.
    layouts = {}
    owned: defaultdict[Node, set[int]] = defaultdict(set)
    loaded: defaultdict[Node, set[int]] = defaultdict(set)
    for access in nodes:
        if access.op not in (Op.STORE, Op.LOAD) or (buf := access.src[0].src[0]).op is not Op.PARAM:
            continue
        strides, offsets = group.address(access)
        if access.op is Op.LOAD and access not in reads:
            continue
        if layouts.setdefault(buf, strides) != strides:
            raise ValueError("output accesses require consistent block strides")
        if access.op is Op.LOAD:
            loaded[buf].update(offsets)
            continue
        prev = 1
        for stride, extent in sorted(zip(strides, group.grid.values(), strict=True)):
            if extent == 1:
                continue
            if not stride or stride % prev or any(offset // stride % extent for offset in offsets):
                raise ValueError("output addresses must be disjoint across blocks")
            prev = stride * extent
        if len(set(offsets)) != group.width or not owned[buf].isdisjoint(offsets):
            raise ValueError("output stores overlap within the block")
        owned[buf].update(offsets)
    if any(owned[buf] != offsets for buf, offsets in loaded.items()):
        raise ValueError("in-place reads must match the locations owned by the writing block")


def _validate_structure(nodes: Sequence[Node], axes: tuple[Node, ...], mutable: set[Node], reads: set[Node]) -> None:
    """Check loops, registers, shared exchanges and output structure."""
    ranges, ends = range_scopes(nodes)
    if ranges[nodes[-1]]:
        raise ValueError("kernel uses a RANGE that no END closes")

    def values(expr: Node, user: Node | None = None) -> list[int]:
        """Enumerate the serial iterations only. Each work item uses the same offset."""
        active = ranges[expr if user is None else user].difference(axes)
        loops = sorted(active, key=ends.__getitem__, reverse=True)
        return [_evaluate(expr, env) for env in _iterations(loops, {})]

    buffer_slots = []
    barriers = []
    for pos, node in enumerate(nodes):
        if node.op is Op.BUFFER:
            buffer_slots.append((node.arg.addrspace, node.arg.slot))
        elif node.op is Op.BARRIER:
            barriers.append(node)
        elif node.op is Op.END:
            body, loop = node.src
            if ends[loop] != pos or loop not in ranges[body]:
                raise ValueError("END must close one active RANGE exactly once")
    loops = [loop for loop in ends if loop.axis_type in (AxisType.LOOP, AxisType.WEAK)]
    if len({loop.axis_id for loop in loops}) != len(loops) or len(set(buffer_slots)) != len(buffer_slots):
        raise ValueError("kernel requires one RANGE per loop id and one BUFFER per address space and slot")
    for loop in ends:
        values(loop.src[0])

    # Lowering owns mutable output bounds, initialization and access ordering.
    if mutable:
        if nodes[-1].arg.device != "c":
            raise ValueError("mutable outputs require a C kernel")
        for node in nodes:
            for i, source in enumerate(node.src):
                if source.op is Op.AFTER and source.base in mutable and (i or node.op is not Op.INDEX):
                    raise ValueError("a mutable output must be indexed after AFTER")

    # Two accesses to a register, one of them a STORE, need a dependency path between
    # them. Every valid order then reads and writes the register in the same sequence.
    accesses: defaultdict[Node, list[Node]] = defaultdict(list)
    own: dict[Node, int] = {}
    reached: dict[Node, int] = {}  # Accesses a node depends on, as a set of their bits.
    shared: list[Node] = []
    for node in nodes if buffer_slots else ():
        seen = 0
        for i, source in enumerate(node.src):
            seen |= reached[source]
            if source.op in {Op.BUFFER, Op.AFTER} and source.base.op is Op.BUFFER and (i or node.op not in {Op.INDEX, Op.AFTER}):
                raise ValueError("a kernel buffer can only be indexed or ordered with AFTER")
        if node.op in {Op.LOAD, Op.STORE} and node.src[0].op is Op.INDEX and (buf := node.src[0].src[0].base).op is Op.BUFFER:
            if buf.arg.addrspace is AddrSpace.LOCAL:
                if ranges[node].difference(axes):
                    raise ValueError("shared accesses must occur outside serial loops")
                shared.append(node)
            else:
                if not all(0 <= i < buf.arg.size for i in values(node.src[0].src[1])):
                    raise ValueError("register index out of range")
                own[node] = 1 << len(own)
                seen |= own[node]
                accesses[buf].append(node)
        reached[node] = seen
    for group in accesses.values():
        for store in (node for node in group if node.op is Op.STORE):
            if any(other is not store and not (reached[other] & own[store] or reached[store] & own[other]) for other in group):
                raise ValueError("register accesses around a STORE must be ordered by dependencies")

    explicit = bool(axes and axes[0].axis_type is not AxisType.WEAK)
    if shared or barriers or explicit:
        if reads and loops:
            raise ValueError("in-place workgroups do not support serial loops")
        workgroup = _Workgroup(axes)
        if shared or barriers:
            if not any(a.axis_type is AxisType.LOCAL for a in axes):
                raise ValueError("shared memory requires a LOCAL axis")
            _validate_shared(workgroup, shared, barriers)
        if not loops:
            _validate_global(workgroup, nodes, barriers, reads)
            return

    # Serial loops may write separate planes of the dense work-item index.
    axis, extent = None, 1
    for a in sorted(axes, key=lambda a: (a.axis_type, -a.axis_id)):
        size = unwrap(a.src[0].const_val)
        axis = a if axis is None else axis * size + a
        extent *= size
    planes: defaultdict[Node, list[int]] = defaultdict(list)
    checked: set[Node] = set()
    for store in nodes[-1].stores:
        if (buf := store_target(store)).op is not Op.PARAM or buf in mutable:
            continue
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
        if axes and Op.GIDX in ops:
            raise ValueError("a kernel cannot mix GIDX and SPECIAL axes")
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
    mutable = {n.base for n in nodes if n.op is Op.AFTER and n.base.op is Op.PARAM}
    if any(p.arg.slot not in outputs for p in mutable):
        raise ValueError("AFTER requires an output parameter")
    reads = {n for n in nodes if n.op is Op.LOAD and (buf := n.src[0].src[0]).op is Op.PARAM and buf.arg.slot in outputs}
    if reads and (kernel.arg.device.partition(":")[0] != "cuda" or Op.BARRIER not in ops):
        raise ValueError("generated kernel cannot read its output slots")
    if mutable or Op.BUFFER in ops or Op.BARRIER in ops or inner_axes or (axes and not weak) or len(outputs) != len(kernel.stores):
        _validate_structure(nodes, axes, mutable, reads)
    elif set(kernel.stores) != set(effects):
        raise ValueError("kernel must contain only top-level STOREs")
    definitions = {s for n in nodes if n.op is Op.AFTER for s in n.src[1:]}
    for node in nodes:
        if node.op is Op.MOD_REDUCE:
            (value,) = node.src
            if value.base.op in GroupOp.ReducedInputs and (value.op is Op.AFTER or value in definitions):
                raise ValueError("AFTER cannot split a modular instruction")
