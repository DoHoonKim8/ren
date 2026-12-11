from collections import Counter
from collections.abc import Sequence

from ren.dtype import DType, dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.kernel import get_output_slots, kernel_params


def _c_type(dtype: DType) -> str:
    if dtype is dtypes.uint128:
        return "unsigned __int128"
    return "unsigned long long" if dtype is dtypes.index else dtype.name


def _literal(n: Node) -> str:
    value = n.const_val
    assert value is not None
    if n.dtype is dtypes.bool:
        return "true" if value else "false"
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

cstyle_rules = rules([
    (pat(Op.CONST).cast(name="n"), lambda n, values: _literal(n)),
    # Index arithmetic wraps as unsigned; widening preserves the signed index value.
    (pat.x(dtype=dtypes.index).cast(dtypes.uint128), lambda x, values: f"((unsigned __int128)((long long){values[x]}))"),
    (pat.x.cast(name="n"), lambda n, x, values: f"(({_c_type(n.dtype)}){values[x]})"),
    (pat.buf.index(pat.idx), lambda buf, idx, values: f"{values[buf]}[{values[idx]}]"),
    (pat.ptr.load(), lambda ptr, values: values[ptr]),
    (pat.ptr.store(pat.value), lambda ptr, value, values: f"{values[ptr]} = {values[value]};"),
    (pat(Op.GIDX), lambda values: "idx"),
    (pat.n(_ALU_FORMATS), lambda n, values: _ALU_FORMATS[n.op].format(*(values[s] for s in n.src))),
])


def c_array(name: str, values, dtype: str) -> str:
    suffix = {"unsigned int": "U", "unsigned long long": "ULL"}.get(dtype, "")
    arr = ", ".join(f"{v}{suffix}" for v in values)
    return f"{dtype} {name}[] = {{{arr}}};"


def _params(nodes: Sequence[Node], names: dict[Node, str]) -> str:
    outputs = set(get_output_slots(nodes[-1]))
    parts = []
    for param in kernel_params(nodes):
        writable = param.arg.slot in outputs
        const = "" if writable else "const "
        restrict = "" if writable else "__restrict__ "
        parts.append(f"{const}{param.dtype.name}* {restrict}{names[param]}")
    return ", ".join(parts)


class CStyleRenderer:
    """Renders a lowered kernel's scalar program as C statements over `idx`.

    Targets supply the function around the statements and add rules for the spellings that differ.
    """

    _rules = cstyle_rules

    def render_body(self, nodes: Sequence[Node]) -> tuple[list[str], str, list[str]]:
        """Return the table declarations, the parameter list, and the statements for element `idx`."""
        tables = {n: f"table{i}" for i, n in enumerate(n for n in nodes if n.op is Op.CONST_ARRAY)}
        lines, expr_for = self._render_expr(nodes, tables)
        arrays = [c_array(name, node.arg, _c_type(node.dtype)) for node, name in tables.items()]
        return arrays, _params(nodes, expr_for), lines

    def _render_expr(self, program: Sequence[Node], tables: dict[Node, str]) -> tuple[list[str], dict[Node, str]]:
        materialize = {s for n in program if n.op is Op.AFTER for s in n.src[1:]}
        expr_for = tables.copy()
        lines: list[str] = []
        child_count = Counter(child for n in program for child in n.src if n.op is not Op.CAST or child.op is not Op.CONST)

        # A value that a deeper loop reads is computed once, where the linearizer placed it.
        hoisted: set[Node] = set()
        depth: dict[Node, int] = {}
        level = 0
        for n in program:
            # The condition of a loop reads the bound in every iteration.
            level += (n.op is Op.RANGE) - (n.op is Op.END)
            depth[n] = level
            hoisted.update(s.src[1] if s.op is Op.INDEX else s for s in n.src if depth[s] < level)

        indent = ""
        for n in program:
            if n.op is Op.PARAM:
                expr_for[n] = f"buf{n.arg.slot}"
                continue
            if n.op is Op.CONST and child_count[n]:
                raise ValueError("Rendering requires a concrete dtype for weakint operands")
            if n.op in {Op.CONST, Op.CONST_ARRAY, Op.SINK, Op.DEVICE}:
                continue
            if n.op is Op.BUFFER:
                expr_for[n] = f"reg{n.arg.slot}"
                lines.append(f"{indent}{_c_type(n.dtype)} reg{n.arg.slot}[{n.arg.size}];")
                continue
            if n.op is Op.RANGE:
                var = expr_for[n] = f"i{n.arg}"
                lines.append(f"{indent}for ({_c_type(n.dtype)} {var} = 0; {var} < {expr_for[n.src[0]]}; {var}++) {{")
                indent += "  "
                continue
            if n.op is Op.END:
                indent = indent[2:]
                lines.append(f"{indent}}}")
                continue
            if n.op is Op.AFTER:
                expr = expr_for[n.src[0]]
            else:
                render = self._rules.dispatch(n)
                if render is None:
                    raise NotImplementedError(f"Unsupported scalar operation: {n.op}")
                expr = render(values=expr_for)
            expr_for[n] = expr
            if n.op is Op.INDEX or (n.op is Op.AFTER and (n.src[0] in materialize or n.base.op is Op.BUFFER)):
                continue
            if n.op is Op.STORE:
                lines.append(indent + expr)
            # A register can change after a LOAD, so the value is read where the LOAD is placed.
            elif (
                n in materialize
                or (n.op is not Op.GIDX and (child_count[n] > 1 or (n in hoisted and n.const_val is None)))
                or (n.op is Op.LOAD and n.src[0].src[0].base.op is Op.BUFFER)
            ):
                var = f"t{len(lines)}"
                lines.append(f"{indent}{_c_type(n.dtype)} {var} = {expr};")
                expr_for[n] = var

        return lines, expr_for


__all__ = ["CStyleRenderer", "cstyle_rules"]
