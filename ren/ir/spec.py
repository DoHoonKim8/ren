"""Structural rules for scheduled calls and compute kernels, and type rules for scalar expressions."""

from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence

from ren.dtype import dtypes
from ren.engine.pattern import RuleSet, pat, rules
from ren.ir.node import AddrSpace, KernelInfo, Node, ParamArg, ProgramInfo, ToRingArg, ToRnsArg, python_alu
from ren.ir.op import GroupOp, Op
from ren.ir.call import get_output_slots, linearize, loop_ranges, store_target
from ren.polydist import PolyDist
from ren.ring import RingSpec


def validate(nodes: Iterable[Node], ruleset: RuleSet) -> None:
    for node in nodes:
        if ruleset.match(node) is not True:
            raise ValueError(f"Invalid IR node: {node.op} ({node.dtype.name})")


scheduled_call = rules([
    (pat(Op.CALL, src=(pat.body(Op.SINK), ...)), lambda body: isinstance(body.arg, KernelInfo)),
    (pat(Op.CALL, src=(pat.body(Op.PROGRAM), ...)), lambda body: isinstance(body.arg, ProgramInfo)),
    (pat(Op.CALL, (pat(Op.COPY, (pat(), pat.dev(Op.DEVICE))), pat.dst, pat())), lambda dev, dst: dst.device == dev.arg),
])


_indexed_output = pat(Op.PARAM).index(pat(dtype=dtypes.index))
# AFTER orders the accesses to a register without changing what it names.
_register = pat(Op.BUFFER).unwrap(Op.AFTER)


_storage = rules([
    (pat.n(Op.STORE, (pat.target, pat.value)), lambda n, target, value: None if n.dtype is target.dtype is value.dtype else False),
    (pat.n(Op.SINK, pat({Op.STORE, Op.END})), lambda n: isinstance(n.arg, KernelInfo) and n.arg.ring is not None and bool(n.src)),
    (
        pat.n(Op.PARAM, (), dtype=dtypes.uints),
        lambda n: n.arg.addrspace is AddrSpace.GLOBAL if isinstance(n.arg, ParamArg) and n.arg.size is not None else None,
    ),
    (pat.n(Op.DEVICE, (), dtype=dtypes.void), lambda n: isinstance(n.arg, str)),
    (pat.n(Op.GIDX, (), dtype=dtypes.index), lambda n: n.arg in (None, 0)),
    (pat.n(Op.INDEX, (pat.buf({Op.PARAM, Op.CONST_ARRAY}), pat(dtype=dtypes.index))), lambda n, buf: n.dtype is buf.dtype),
])

_scalar = pat(GroupOp.Elementwise | {Op.GIDX, Op.LOAD, Op.CONST, Op.AFTER, Op.RANGE})
scalar = _storage + rules([
    (_indexed_output.store(_scalar), lambda: True),
    # Registers hold one word type; wider values stay temporaries of a single iteration.
    (pat.n(Op.BUFFER, (), dtype=dtypes.uints), lambda n: isinstance(n.arg, ParamArg) and n.arg.addrspace is AddrSpace.REG and n.arg.buffer is None),
    (pat.n(Op.INDEX, (_register, pat(dtype=dtypes.index))), lambda n: n.dtype is n.src[0].dtype),
    (_register.index(pat(dtype=dtypes.index)).store(_scalar), lambda: True),
    (
        pat.n(Op.AFTER),
        lambda n: (
            None
            if n.src[0].base.op is not Op.BUFFER
            else n.dtype is n.src[0].dtype and len(n.src) >= 2 and all(dep.op in {Op.STORE, Op.END, Op.RANGE} for dep in n.src[1:])
        ),
    ),
    (pat.n(Op.RANGE, (_scalar,), dtype=dtypes.index), lambda n: n.src[0].dtype is dtypes.index and isinstance(n.arg, int)),
    (pat.n(Op.END, (pat({Op.STORE, Op.END}), pat(Op.RANGE)), dtype=dtypes.void), lambda n: n.arg is None),
    (
        pat.n(Op.CONST_ARRAY, (), dtype=(dtypes.uint32, dtypes.uint64)),
        lambda n: isinstance(n.arg, tuple) and bool(n.arg) and all(isinstance(v, int) and 0 <= v < 1 << (n.dtype.itemsize * 8) for v in n.arg),
    ),
    (pat.n(Op.CONST, (), dtype=dtypes.weakint), lambda n: isinstance(n.arg, int)),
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

specialized_ops = frozenset({Op.NTT, Op.INTT, Op.RESCALE, Op.TO_RING, Op.TO_RNS, Op.FROM_RNS, Op.RANDOM})
specialized = _storage + rules([
    (pat(Op.PARAM).store(pat(specialized_ops)), lambda: True),
    (_indexed_output.store(pat(specialized_ops)), lambda: True),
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
    if node.op is Op.RANGE:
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


def _validate_structure(kernel: Node, nodes: Sequence[Node]) -> None:
    """Check loops, registers, and the planes written to shared or looped outputs."""
    looped = any(n.op is Op.RANGE for n in nodes)
    position = {node: i for i, node in enumerate(linearize(kernel))} if looped else {}
    ranges = loop_ranges(nodes) if looped else {}

    def values(expr: Node, user: Node | None = None) -> list[int]:
        """Each value the expression takes over the iterations of the loops its user runs in."""
        loops = sorted(ranges.get(expr if user is None else user, ()), key=position.__getitem__)
        return [_evaluate(expr, env) for env in _iterations(loops, {})]

    loops = [n for n in nodes if n.op is Op.RANGE]
    registers = [n for n in nodes if n.op is Op.BUFFER]
    if len({loop.arg for loop in loops}) != len(loops) or len({reg.arg.slot for reg in registers}) != len(registers):
        raise ValueError("kernel requires one RANGE per loop id and one BUFFER per register slot")
    for loop in loops:
        values(loop.src[0])

    # Two accesses to a register, one of them a STORE, need a dependency path between
    # them. Every valid order then reads and writes the register in the same sequence.
    accesses: defaultdict[Node, list[Node]] = defaultdict(list)
    own: dict[Node, int] = {}
    reached: dict[Node, int] = {}  # Accesses a node depends on, as a set of their bits.
    for node in nodes if registers else ():
        seen = 0
        for i, source in enumerate(node.src):
            seen |= reached[source]
            if source.op in {Op.BUFFER, Op.AFTER} and source.base.op is Op.BUFFER and (i or node.op not in {Op.INDEX, Op.AFTER}):
                raise ValueError("a register can only be indexed or ordered with AFTER")
        if node.op in {Op.LOAD, Op.STORE} and node.src[0].op is Op.INDEX and (reg := node.src[0].src[0].base).op is Op.BUFFER:
            if not all(0 <= i < reg.arg.size for i in values(node.src[0].src[1])):
                raise ValueError("register index out of range")
            own[node] = 1 << len(own)
            seen |= own[node]
            accesses[reg].append(node)
        reached[node] = seen
    for group in accesses.values():
        for store in (node for node in group if node.op is Op.STORE):
            if any(other is not store and not (reached[other] & own[store] or reached[store] & own[other]) for other in group):
                raise ValueError("register accesses around a STORE must be ordered by dependencies")

    # A STORE writes one GIDX plane per iteration. Planes written to one parameter must not overlap.
    extent = kernel.arg.ring.storage_size
    planes: defaultdict[Node, list[int]] = defaultdict(list)
    checked: set[Node] = set()
    for store in nodes:
        if store.op is not Op.STORE or (buf := store_target(store)).op is not Op.PARAM:
            continue
        idx = store.src[0].src[1]
        gidx, offset = (idx.src if idx.src[0].op is Op.GIDX else idx.src[::-1]) if idx.op is Op.ADD else (idx, Node.const(0, dtypes.index))
        try:
            written = values(offset, store) if gidx.op is Op.GIDX else None
        except ValueError:
            written = None
        if ranges.get(store) or planes[buf]:
            checked.add(buf)
        planes[buf].extend(written if written is not None else [-1])
    for buf in checked:
        written = planes[buf]
        if len(set(written)) != len(written) or any(offset < 0 or offset % extent or offset + extent > buf.arg.size for offset in written):
            raise ValueError("generated kernel requires disjoint in-bounds stores to a shared output slot")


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
    structured = any(n.op in {Op.RANGE, Op.END, Op.BUFFER} for n in nodes)
    if not structured and set(kernel.stores) != set(kernel.src):
        raise ValueError("kernel must contain only top-level STOREs")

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
            if store_target(store).arg.size != dst.storage_size:
                raise ValueError("TO_RING output size must match the destination ring")
        return

    outputs = set(get_output_slots(kernel))
    if structured or len(outputs) != len(kernel.src):
        _validate_structure(kernel, nodes)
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
