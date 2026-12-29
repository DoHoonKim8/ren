"""Generate coefficient-local CUDA kernels for rescale and its pointwise neighbours."""

from collections import defaultdict
from functools import cache

from ren import tables
from ren.backends.cuda.fusion import _conversion, _uses
from ren.backends.lowering import program
from ren.device import Device
from ren.dtype import dtypes
from ren.ir import Node, Op
from ren.ir.call import get_output_slots
from ren.montgomery import context
from ren.ring import Domain, RingSpec


def _pointwise(expr: Node, idx: Node) -> bool:
    if expr.op is Op.LOAD:
        param, index = expr.src[0].src
        return param.op is Op.PARAM and param.arg.slot != 0 and index is idx and param.dtype == dtypes.uint32
    if expr.op is not Op.MOD_REDUCE:
        return False
    (x,) = expr.src
    return x.op is Op.CONST or (x.op in {Op.ADD, Op.SUB, Op.MUL} and all(_pointwise(s, idx) for s in x.src))


def _eligible(call: Node) -> bool:
    body = call.body
    if body.op is not Op.SINK or len(body.src) != 1 or body.arg.domain is not Domain.COEFF or not Device.is_cuda(call.device):
        return False
    if body.src[0].op is not Op.STORE:
        return False
    ring = body.arg.ring
    if not ring or ring.dtype != dtypes.uint32 or len(ring.moduli) > 64 or call.inputs[0].op is not Op.ALLOC:
        return False
    if _conversion(call, Op.RESCALE):
        return body.src[0].src[1].arg.is_quotient_of(ring)
    target, value = body.src[0].src
    idx = Node.gidx(ring.storage_size)
    return target is Node.param(0, call.inputs[0]).index(idx) and _pointwise(value, idx)


def _mod(q: int) -> str:
    return f"{q}U, {context(dtypes.uint32, q).p_inv}U"


def _rescale(lines: list[str], src: RingSpec, dst: RingSpec, rows: list[str], prefix: str) -> list[str]:
    """Rescale by P, the product of removed primes. Use the same CRT rounding as rescale.cu."""
    rs = tables.rescale(src, dst)
    removed = rs.removed.moduli
    product = rs.removed.q
    partials = []
    for i, (p, j) in enumerate(zip(removed, rs.removed_src_indices, strict=True)):
        inv = pow(product // p, -1, p)
        t = f"{prefix}t{i}"
        lines.append(f"const unsigned {t} = ren_mont_mul({rows[j]}, {inv}U, {_mod(p)});")
        partials.append(t)
    if len(removed) == 1:
        rounding = f"{partials[0]} > {removed[0] // 2}U"
    else:
        # Keep division and accumulation order. Reciprocal multiplication can change ties.
        terms = " + ".join(f"(double){t} / (double){p}U" for t, p in zip(partials, removed, strict=True))
        rounding = f"llround({terms})"
    lines.append(f"const unsigned {prefix}c = {rounding};")

    outputs = []
    for j, (q, pos) in enumerate(zip(dst.moduli, rs.dst_src_indices, strict=True)):
        assert pos is not None
        # Fold division by P into the lift weights. The source is Montgomery encoded,
        # while each t and the correction are ordinary integers.
        ctx = context(dtypes.uint32, q)
        terms = [(rows[pos], pow(product, -1, q) * ctx.radix % q, q - 1), (f"{prefix}c", ctx.r2, len(removed))]
        terms += [(t, -pow(p, -1, q) * ctx.r2 % q, p - 1) for t, p in zip(partials, removed, strict=True)]
        groups, parts, bound = [], [], 0
        for x, factor, limit in terms:
            if bound + limit * factor >= q * ctx.radix:
                groups.append(" + ".join(parts))
                parts, bound = [], 0
            parts.append(f"(unsigned long long){x} * {factor}U")
            bound += limit * factor
        groups.append(" + ".join(parts))
        acc = f"redc({groups[0]}, {_mod(q)})"
        for g in groups[1:]:
            acc = f"ren_mod_add({acc}, redc({g}, {_mod(q)}), {q}U)"
        name = f"{prefix}r{j}"
        lines.append(f"const unsigned {name} = {acc};")
        outputs.append(name)
    return outputs


def _scalar(expr: Node, inputs: list[list[str]], j: int, q: int) -> str:
    if expr.op is Op.LOAD:
        return inputs[expr.src[0].src[0].arg.slot - 1][j]
    (x,) = expr.src
    if x.op is Op.CONST:
        return f"{(x.arg << 32) % q}U"
    a, b = (_scalar(s, inputs, j, q) for s in x.src)
    if x.op is Op.MUL:
        return f"ren_mont_mul({a}, {b}, {_mod(q)})"
    fn = "ren_mod_add" if x.op is Op.ADD else "ren_mod_sub"
    return f"{fn}({a}, {b}, {q}U)"


@cache
def _kernel(name: str, steps: tuple[tuple[Node, tuple[int, ...]], ...], nargs: int) -> str:
    n = steps[0][0].arg.ring.n
    args = ["unsigned *dst"] + [f"const unsigned *__restrict__ src{i}" for i in range(nargs)]
    lines = [
        '#include "common.cuh"',
        _REDC,
        f'extern "C" __global__ void {name}({", ".join(args)}) {{',
        "const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;",
        f"if (idx >= {n}U) return;",
    ]
    values = []
    for k, (body, slots) in enumerate(steps):
        ring, expr = body.arg.ring, body.src[0].src[1]
        inputs = [values[~s] if s < 0 else [f"__ldg(src{s} + {j * n}ULL + idx)" for j in range(len(ring.moduli))] for s in slots]
        if expr.op is Op.RESCALE:
            rows = _rescale(lines, ring, expr.arg, inputs[0], f"s{k}")
        else:
            rows = []
            for j, q in enumerate(ring.moduli):
                row = f"s{k}r{j}"
                lines.append(f"const unsigned {row} = {_scalar(expr, inputs, j, q)};")
                rows.append(row)
        values.append(rows)
    for j, x in enumerate(values[-1]):
        lines.append(f"dst[{j * n}ULL + idx] = {x};")
    return "\n".join([*lines, "}"])


def fuse_rescales(linear: Node, *, standalone: bool = False, chain: bool = True) -> Node:
    """Join a tree of single-consumer rescale and coefficient arithmetic at the last call."""
    uses = _uses(linear)
    writes = defaultdict(list)
    for i, call in enumerate(linear.src):
        for s in get_output_slots(call.body):
            writes[call.inputs[s].storage_base].append(i)
    eligible = {i for i, c in enumerate(linear.src) if _eligible(c)}
    calls = list(linear.src)
    omit = set()
    for end in sorted(eligible, reverse=True):
        if end in omit:
            continue
        root = calls[end]
        steps, external, group = [], {}, []

        def visit(i):
            call = calls[i]
            slots = []
            for x in call.inputs[1:]:
                j = uses[x.storage_base][0]
                if chain and j in eligible and j < i and uses[x.storage_base] == [j, i] and calls[j].inputs[0] is x:
                    pred = calls[j]
                    value = pred.body.src[0].src[1]
                    dst = value.arg if value.op is Op.RESCALE else pred.body.arg.ring
                    if dst == call.body.arg.ring and pred.device == root.device:
                        slots.append(~visit(j))
                        continue
                external.setdefault(x, len(external))
                slots.append(external[x])
            steps.append((call.body, tuple(slots)))
            group.append(i)
            return len(steps) - 1

        visit(end)
        if (len(group) < 2 and not standalone) or not any(b.src[0].src[1].op is Op.RESCALE for b, _ in steps):
            continue
        # Moving all reads to the final instruction must preserve their versions, including aliases.
        reads = ((i, x) for i in group for x in calls[i].inputs[1:] if x in external)
        if any(any(i <= w <= end for w in writes[x.storage_base]) for i, x in reads):
            continue
        name = "ren_fused_rescale" if len(steps) > 1 else "ren_specialized_rescale"
        source = _kernel(name, tuple(steps), len(external))
        calls[end] = program(source, name, (root.inputs[0], *external), outs=(0,), threads=root.body.arg.ring.n)
        omit.update(group[:-1])
    return linear.replace(src=tuple(c for i, c in enumerate(calls) if i not in omit))


_REDC = """
__device__ __forceinline__ unsigned redc(unsigned long long z, unsigned q, unsigned pinv) {
  const unsigned t = (unsigned)z * pinv;
  return ren_mod_reduce((unsigned)((z + (unsigned long long)t * q) >> 32), q);
}"""


@cache
def bconv_source(src, mid, parts):
    from ren.backends.cuda.rescale_bconv import _digit

    args = [f"unsigned *dst{i}" for i in range(len(parts))] + ["const unsigned *__restrict__ src"]
    lines = [
        '#include "common.cuh"',
        _REDC,
        f'extern "C" __global__ void ren_fused_rescale_bconv({", ".join(args)}) {{',
        "const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;",
        f"if (idx >= {src.n}U) return;",
    ]
    rows = _rescale(lines, src, mid, [f"__ldg(src + {i * src.n}ULL + idx)" for i in range(len(src.moduli))], "v")
    for k, (start, body) in enumerate(parts):
        portion = rows[start : start + len(body.arg.ring.moduli)]
        lines.extend(["{", f"unsigned *buf0 = dst{k};", f"unsigned buf1[] = {{{', '.join(portion)}}};", _digit(body), "}"])
    return "\n".join([*lines, "}"])
