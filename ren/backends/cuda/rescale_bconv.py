"""Optional coefficient-local fusion on the scheduled CUDA graph before memory planning."""

from collections.abc import Callable
from functools import cache

from ren import tables
from ren.backends.lowering import program
from ren.backends.cuda.fusion import _conversion, _uses
from ren.engine.rules.rns import bconv_stores
from ren.ir import Node, Op
from ren.montgomery import context
from ren.renderer.cstyle import CStyleRenderer
from ren.ring import RingSpec


def fuse_rescale_bconv(linear: Node, mode: int, *, select: Callable[[str], bool] | None = None, specialize: bool = False) -> Node:
    """Replace a private rescale and ALL its readers with a single multi-output program."""
    if mode not in (0, 1, 2, 3):
        raise ValueError("RESCALE_BCONV must be 0, 1, 2 or 3")
    uses = _uses(linear)

    replace: dict[int, Node] = {}
    omit: set[int] = set()
    for i, producer in enumerate(linear.src):
        if not _conversion(producer, Op.RESCALE):
            continue
        tmp, src = producer.inputs
        if tmp.op != Op.ALLOC or uses[tmp][0] != i:
            continue
        readers = uses[tmp][1:]
        if not 1 <= len(readers) <= 4 or not mode & (1 if len(readers) == 1 else 2):
            continue
        consumers = tuple(linear.src[j] for j in readers)
        if not all(_conversion(c, Op.TO_RING) and c.device == producer.device for c in consumers):
            continue

        # All outputs are written at the original rescale position. Never move an
        # observable overwrite, read through another alias, or clobber a live input.
        outputs = tuple(c.inputs[0] for c in consumers)
        if any(out.op not in (Op.ALLOC, Op.PARAM, Op.EXTERN) or uses[out][0] != j for j, out in zip(readers, outputs, strict=True)):
            continue
        if len(set(outputs)) != len(outputs) or src.storage_base in outputs:
            continue
        mid = producer.body.src[0].src[1].arg
        parts = []
        for c in consumers:
            ring = c.body.arg.ring
            target = c.body.src[0].src[1].arg.ring
            base, byte_offset = c.inputs[1].buffer_view
            first, rem = divmod(byte_offset, mid.n * mid.dtype.itemsize)
            last = first + len(ring.moduli)
            if (
                base is not tmp
                or rem
                or ring.moduli != mid.moduli[first:last]
                or ring.n != mid.n
                or c.inputs[1].size != ring.storage_size
                or target.is_quotient_of(ring)
            ):
                break
            parts.append((first, last))
        else:
            # Require disjoint digit ranges covering the complete temporary, in any order.
            ranges = sorted(parts)
            if ranges[0][0] or ranges[-1][1] != len(mid.moduli) or any(a[1] != b[0] for a, b in zip(ranges, ranges[1:])):
                continue
            if select is not None:
                digits = sorted(
                    (part[0], part[1] - part[0], len(c.body.src[0].src[1].arg.ring.moduli)) for part, c in zip(parts, consumers, strict=True)
                )
                shape = f"{len(producer.body.arg.ring.moduli)}-{len(mid.moduli)}-" + "+".join(f"{width}x{dst}" for _, width, dst in digits)
                if not select(shape):
                    continue
            details = tuple((part[0], c.body) for part, c in zip(parts, consumers, strict=True))
            if specialize and mid.is_quotient_of(producer.body.arg.ring):
                from ren.backends.cuda.rescale_fusion import bconv_source

                source, constants = bconv_source(producer.body.arg.ring, mid, details), ()
            else:
                source, constants = _source(producer.body.arg.ring, mid, details)
            replace[i] = program(source, "ren_fused_rescale_bconv", (*outputs, src, *constants), outs=tuple(range(len(outputs))), threads=mid.n)
            omit.update(readers)
    return linear.replace(src=tuple(replace.get(i, c) for i, c in enumerate(linear.src) if i not in omit)) if replace else linear


@cache
def _digit(body: Node) -> str:
    """Use REN's exact Garner, signed correction, and delayed reduction unchanged.

    In this scope buf0 is the actual output, buf1 is a per-thread digit. Replace
    each global plane load by its constant local row index before rendering.
    """
    out, conversion = body.src[0].src
    stores, _ = bconv_stores(body.arg.ring, conversion.arg, out, conversion.src[0], local=True)
    sink = Node.sink(*stores)
    nodes = tuple(sink.toposort())
    assert all(n.src[0].src[1].const_val is not None for n in nodes if n.op == Op.LOAD)
    arrays, _, lines = CStyleRenderer().render_body(nodes)
    assert not arrays
    return "\n".join(f"    {line}" for line in lines)


@cache
def _source(src: RingSpec, mid: RingSpec, parts: tuple[tuple[int, Node], ...]) -> tuple[str, tuple[Node, ...]]:
    """One thread per coefficient. Reuse the removed basis across all digit outputs."""
    rs = tables.rescale(src, mid)
    change = rs.base_change
    mixed = not mid.is_quotient_of(src)
    count = len(rs.removed.moduli)
    constants = dict(inv=change.inv_src, mi=change.mi_r2_scaled, prod=change.prod_r2_scaled, div_mont=rs.inv_prod_mont)
    if mixed:
        constants.update(added_r=rs.added_prod_removed_mont, added_q=rs.added_prod_dst_mont)
    args = [f"unsigned int* dst{k}" for k in range(len(parts))]
    args.extend(f"const unsigned int* __restrict__ {name}" for name in ("src", *constants))
    lines = [
        '#include "common.cuh"',
        f'extern "C" __global__ void ren_fused_rescale_bconv({", ".join(args)}) {{',
        "  const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;",
        f"  if (idx >= {src.n}ULL) return;",
        f"  unsigned long long partials[{count}];",
    ]
    # Preserve rescale.cu's exact rounding order, including the single-prime integer path.
    single = count == 1 and not mixed
    if not single:
        lines.append("  double acc = 0.0;")
    for i, pos in enumerate(rs.removed_src_indices):
        p = src.moduli[pos]
        mod = f"{p}U, {context(src.dtype, p).p_inv}U"
        term = f"__ldg(&src[{pos * src.n}ULL + idx])"
        if mixed:
            term = f"ren_mont_mul({term}, __ldg(&added_r[{i}]), {mod})"
        lines.append(f"  partials[{i}] = ren_mont_mul({term}, __ldg(&inv[{i}]), {mod});")
        if not single:
            lines.append(f"  acc += (double)partials[{i}] / (double){p}U;")
    rounding = f"partials[0] > {rs.removed.moduli[0] // 2}ULL" if single else "llround(acc)"
    lines.append(f"  const long long correction = {rounding};")
    for k, (first, body) in enumerate(parts):
        width = len(body.arg.ring.moduli)
        lines += ["  {", f"    unsigned int* buf0 = dst{k};", f"    unsigned int buf1[{width}];"]
        for j in range(first, first + width):
            q = mid.moduli[j]
            mod = f"{q}U, {context(mid.dtype, q).p_inv}U"
            pos = rs.dst_src_indices[j]
            term = "0U" if pos is None else f"__ldg(&src[{pos * src.n}ULL + idx])"
            if mixed and pos is not None:
                term = f"ren_mont_mul({term}, __ldg(&added_q[{j}]), {mod})"
            lift = f"ren_lift_partials_exact<unsigned int, {count}>(partials, correction, {mod}, &mi[{j * count}], __ldg(&prod[{j}]))"
            lines.append(f"    buf1[{j - first}] = ren_mont_mul(ren_mod_sub({term}, {lift}, {q}U), __ldg(&div_mont[{j}]), {mod});")
        lines.extend([_digit(body), "  }"])
    lines.append("}")
    return "\n".join(lines), tuple(constants.values())
