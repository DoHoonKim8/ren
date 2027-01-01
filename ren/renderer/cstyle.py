from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from typing import ClassVar

from ren.dtype import DType, dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.ir.call import program_bindings, store_target


def _literal(n: Node) -> str:
    value = n.const_val
    assert value is not None
    # C's true/false can be ints, and -2147483648 can be wider than int.
    if n.dtype in (dtypes.bool, dtypes.int32):
        return f"(({n.dtype.name}){value})"
    if n.dtype is dtypes.index and value < 0:
        return f"({value}ULL)"  # Keep a surrounding negation from forming a -- token.
    if n.dtype is dtypes.uint128:
        return f"((((unsigned __int128){value >> 64}ULL) << 64) + {value & ((1 << 64) - 1)}ULL)"
    return f"{value}{'U' if n.dtype is dtypes.uint32 else 'ULL'}"


_ALU_FORMATS = {
    Op.ADD: "({} + {})",
    Op.SUB: "({} - {})",
    Op.MUL: "({} * {})",
    Op.IDIV: "({} / {})",
    Op.MOD: "({} % {})",
    Op.AND: "({} & {})",
    Op.CMPLT: "({} < {})",
    Op.CMPEQ: "({} == {})",
    Op.SHL: "({} << {})",
    Op.SHR: "({} >> {})",
    Op.NEG: "(-{})",
    Op.WHERE: "({} ? {} : {})",
}


def _render_alu(n: Node, values: dict[Node, str]) -> str:
    args = []
    for src in n.src:
        expr = values[src]
        # Flatten unsigned sums so long reductions stay below Clang's nesting limit.
        if n.op is src.op is Op.ADD and n.dtype in dtypes.uints and expr.startswith("("):
            expr = expr[1:-1]
        args.append(expr)
    return _ALU_FORMATS[n.op].format(*args)


cstyle_rules = rules([
    (pat.buf.index(pat.idx), lambda buf, idx, values: f"{values[buf]}[{values[idx]}]"),
    (pat.ptr.load(), lambda ptr, values: values[ptr]),
    (pat.ptr.store(pat.value), lambda ptr, value, values: f"{values[ptr]} = {values[value]}"),
    (pat.n(_ALU_FORMATS), _render_alu),
])


def c_args(call: Node, address: Callable[[Node], str]) -> Iterator[str]:
    """Use compound literals so callers can take the address of scalar arguments."""
    for param, arg in program_bindings(call):
        yield f"({CStyleRenderer.render_dtype(param.dtype)}){{{_literal(arg)}}}" if param.is_scalar_param else address(arg)


def c_array(name: str, values, dtype: str) -> str:
    suffix = {"unsigned int": "U", "unsigned long long": "ULL"}.get(dtype, "")
    arr = ", ".join(f"{v}{suffix}" for v in values)
    return f"{dtype} {name}[] = {{{arr}}};"


class CStyleRenderer:
    """Renders a lowered kernel's scalar program as C statements.

    Each backend wraps the statements in a function and can override type names and expression rules.
    """

    supported_dtypes = frozenset({dtypes.bool, dtypes.index, dtypes.uint32, dtypes.uint64})
    _rules = cstyle_rules
    type_map: ClassVar[dict[DType, str]] = {dtypes.index: dtypes.uint64.name, dtypes.uint128: "unsigned __int128"}

    @classmethod
    def render_dtype(cls, dtype: DType) -> str:
        return cls.type_map.get(dtype, dtype.name)

    def render_buffer(self, n: Node) -> tuple[str, str]:
        """Return the buffer name and its declaration."""
        name = f"reg{n.arg.slot}"
        return name, f"{self.render_dtype(n.dtype)} {name}[{n.arg.size}];"

    def render_body(self, nodes: Sequence[Node]) -> tuple[list[str], list[str], list[str]]:
        """Return the table declarations, the parameter list, and the kernel statements."""
        writable = {store_target(n) for n in nodes if n.op is Op.STORE}
        materialize = {s for n in nodes if n.op is Op.AFTER for s in n.src[1:]}
        child_count = Counter(child for n in nodes for child in n.inputs if n.op is not Op.CAST or child.op is not Op.CONST)
        expr_for: dict[Node, str] = {}
        tables: list[str] = []
        params: list[str] = []
        lines: list[str] = []

        # A value that a deeper loop reads is computed once, where the linearizer placed it.
        hoisted: set[Node] = set()
        depth: dict[Node, int] = {}
        level = 0
        for n in nodes:
            # The condition of a loop reads the bound in every iteration.
            level += (n.op is Op.RANGE) - (n.op is Op.END)
            depth[n] = level
            hoisted.update(s.src[1] if s.op is Op.INDEX else s for s in n.inputs if depth[s] < level)

        indent = ""
        for n in nodes:
            dtype = self.render_dtype(n.dtype)
            if n.op is Op.PARAM:
                name = expr_for[n] = f"buf{n.arg.slot}"
                params.append(f"{dtype}* {name}" if n in writable else f"const {dtype}* __restrict__ {name}")
                continue
            if n.op is Op.CONST_ARRAY:
                name = expr_for[n] = f"table{len(tables)}"
                tables.append(c_array(name, n.arg, dtype))
                continue
            if n.op is Op.CONST and child_count[n]:
                raise ValueError("Rendering requires a concrete dtype for weakint operands")
            if n.op in {Op.CONST, Op.SINK}:
                continue
            if n.op is Op.BUFFER:
                expr_for[n], declaration = self.render_buffer(n)
                lines.append(indent + declaration)
                continue
            if n.op is Op.RANGE:
                var = expr_for[n] = f"i{n.axis_id}"
                lines.append(f"{indent}for ({dtype} {var} = 0; {var} < {expr_for[n.src[0]]}; {var}++) {{")
                indent += "  "
                continue
            if n.op is Op.END:
                indent = indent[2:]
                lines.append(f"{indent}}}")
                continue
            mutable_load = n.op is Op.LOAD and n.src[0].src[0].base in writable
            if n.op is Op.CAST:
                x = n.src[0]
                if x.op is Op.CONST:
                    expr_for[n] = _literal(n)
                    continue
                # Index arithmetic wraps as unsigned. Widen through a signed cast to preserve negative indices.
                src = f"((long long){expr_for[x]})" if x.dtype is dtypes.index and n.dtype is dtypes.uint128 else expr_for[x]
                expr = f"(({dtype}){src})"
            elif n.op is Op.AFTER:
                expr = expr_for[n.src[0]]
            elif mutable_load:
                # Writable storage must not use CUDA's read-only cache.
                expr = expr_for[n.src[0]]
            else:
                render = self._rules.dispatch(n)
                if render is None:
                    raise NotImplementedError(f"Unsupported scalar operation: {n.op}")
                expr = render(values=expr_for)
            expr_for[n] = expr
            if n.op in {Op.INDEX, Op.GIDX} or (n.op is Op.AFTER and (n.src[0] in materialize or n.base.op in {Op.BUFFER, Op.PARAM})):
                continue
            if n.dtype is dtypes.void:
                lines.append(f"{indent}{expr};")
            # Snapshot mutable loads before a later STORE can change the result.
            elif n.op is Op.CALL or mutable_load or n in materialize or child_count[n] > 1 or (n in hoisted and n.const_val is None):
                var = f"t{len(lines)}"
                lines.append(f"{indent}{dtype} {var} = {expr};")
                expr_for[n] = var

        return tables, params, lines


__all__ = ["CStyleRenderer", "c_args", "c_array", "cstyle_rules"]
