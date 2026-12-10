from collections import Counter
from collections.abc import Sequence
import math
import struct

from ren.dtype import DType, dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.kernel import get_output_slots, kernel_params


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


def _c_type(dtype: DType) -> str:
    if dtype is dtypes.uint128:
        return "unsigned __int128"
    return "unsigned long long" if dtype is dtypes.index else dtype.name


def _literal(n: Node) -> str:
    value = n.const_val
    assert value is not None
    if n.dtype is dtypes.bool:
        return "true" if value else "false"
    if n.dtype is dtypes.float64:
        if not math.isfinite(value):
            return f"__longlong_as_double(0x{int.from_bytes(struct.pack('>d', value)):016x}ULL)"
        return float(value).hex()
    assert isinstance(value, int)
    if n.dtype is dtypes.uint128:
        return f"((((unsigned __int128){value >> 64}ULL) << 64) + {value & ((1 << 64) - 1)}ULL)"
    return f"{value}{'U' if n.dtype is dtypes.uint32 else 'ULL'}"


_ALU_FORMATS = {
    Op.ADD: "({} + {})",
    Op.SUB: "({} - {})",
    Op.MUL: "({} * {})",
    Op.IDIV: "({} / {})",
    Op.FDIV: "({} / {})",
    Op.MOD: "({} % {})",
    Op.AND: "({} & {})",
    Op.CMPLT: "({} < {})",
    Op.CMPEQ: "({} == {})",
    Op.SHL: "({} << {})",
    Op.SHR: "({} >> {})",
    Op.NEG: "(-{})",
    Op.WHERE: "({} ? {} : {})",
}

_expr_rules = rules([
    (pat(Op.CONST, dtype=dtypes.weakint).cast(name="n"), lambda n, values: _literal(n)),
    # Index arithmetic wraps as unsigned; widening preserves the signed index value.
    (pat.x(dtype=dtypes.index).cast(dtypes.uint128), lambda x, values: f"((unsigned __int128)((long long){values[x]}))"),
    (pat.x.cast(name="n"), lambda n, x, values: f"(({_c_type(n.dtype)}){values[x]})"),
    # Keep multiplication rounded at this IR node if the result feeds an addition.
    (pat(Op.MUL, (pat.x, pat.y), dtype=dtypes.float64), lambda x, y, values: f"__dmul_rn({values[x]}, {values[y]})"),
    (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(__brevll({values[x]}) >> (64 - {n.arg}))"),
    (pat.buf.index(pat.idx), lambda buf, idx, values: f"{values[buf]}[{values[idx]}]"),
    (pat.ptr.load(), lambda ptr, values: f"__ldg(&{values[ptr]})"),
    (pat.ptr.store(pat.value), lambda ptr, value, values: f"{values[ptr]} = {values[value]};"),
    (pat(Op.GIDX), lambda values: "idx"),
    (pat.n(_ALU_FORMATS), lambda n, values: _ALU_FORMATS[n.op].format(*(values[s] for s in n.src))),
])


def _render_expr(program: Sequence[Node], tables: dict[Node, str]) -> tuple[list[str], dict[Node, str]]:
    materialize = {s for n in program if n.op is Op.AFTER for s in n.src[1:]}
    expr_for = tables.copy()
    lines: list[str] = []
    child_count = Counter(child for n in program for child in n.src if n.op is not Op.CAST or child.op is not Op.CONST)

    for n in program:
        if n.op is Op.PARAM:
            expr_for[n] = f"buf{n.arg.slot}"
            continue
        if n.op is Op.CONST and n.dtype is dtypes.float64:
            expr_for[n] = _literal(n)
        elif n.op is Op.CONST and child_count[n]:
            raise ValueError("CUDA requires a concrete dtype for weakint operands")
        if n.op in {Op.CONST, Op.CONST_ARRAY, Op.SINK, Op.DEVICE}:
            continue
        if n.op is Op.AFTER:
            expr = expr_for[n.src[0]]
        else:
            render = _expr_rules.dispatch(n)
            if render is None:
                raise NotImplementedError(f"Unsupported CUDA scalar operation: {n.op}")
            expr = render(values=expr_for)
        expr_for[n] = expr
        if n.op is Op.INDEX or (n.op is Op.AFTER and n.src[0] in materialize):
            continue
        if n.op is Op.STORE:
            lines.append(expr)
        elif n in materialize or (n.op is not Op.GIDX and child_count[n] > 1):
            var = f"t{len(lines)}"
            lines.append(f"{_c_type(n.dtype)} {var} = {expr};")
            expr_for[n] = var

    return lines, expr_for


def _constexpr_array(name: str, values, dtype: str) -> str:
    suffix = {"unsigned int": "U", "unsigned long long": "ULL"}.get(dtype, "")
    arr = ", ".join(f"{v}{suffix}" for v in values)
    return f"__device__ constexpr {dtype} {name}[] = {{{arr}}};"


def _kernel_params(nodes: Sequence[Node], names: dict[Node, str]) -> str:
    outputs = set(get_output_slots(nodes[-1]))
    parts = []
    for param in kernel_params(nodes):
        writable = param.arg.slot in outputs
        const = "" if writable else "const "
        restrict = "" if writable else "__restrict__ "
        parts.append(f"{const}{param.dtype.name}* {restrict}{names[param]}")
    return ", ".join(parts)


class CUDARenderer:
    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables = {n: f"table{i}" for i, n in enumerate(n for n in nodes if n.op is Op.CONST_ARRAY)}
        lines, expr_for = _render_expr(nodes, tables)
        params = _kernel_params(nodes, expr_for)
        arrays = "\n".join(_constexpr_array(name, node.arg, _c_type(node.dtype)) for node, name in tables.items())
        return "\n".join([
            '#include "common.cuh"',
            arrays,
            f'extern "C" __global__ void {sink.arg.name}({params}) {{',
            f"  unsigned long long idx = {_THREAD_IDX_1D};",
            f"  if (idx >= {sink.arg.ring.storage_size}ULL) return;",
            *(f"  {line}" for line in lines),
            "}\n",
        ])
