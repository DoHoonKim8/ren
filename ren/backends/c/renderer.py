from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import AxisType, Node, Op
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules

from .compiler import CCompiler
from . import lowering


_PRELUDE = """\
#ifndef REN_BITREVERSE_H
#define REN_BITREVERSE_H
#include <stdbool.h>

static inline __attribute__((unused)) unsigned long long bitreverse64(unsigned long long x) {
  x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
  x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
  x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
  return __builtin_bswap64(x);
}
#endif
"""


def _render_native(call: Node, fn: Node, values: dict[Node, str]) -> str:
    args = [values[a] for a in call.inputs]
    if fn.arg.inline:
        return fn.arg.code.format(*args)
    return f"{fn.arg.code}({', '.join(args)})"


class CRenderer(CStyleRenderer):
    compiler = CCompiler()
    call_lowering = lowering.call_lowering
    supported_special_axes: frozenset[AxisType] = frozenset()
    supported_dtypes = CStyleRenderer.supported_dtypes | {dtypes.uint128}
    _rules = (
        rules([
            (pat.call(Op.CALL, (pat.fn(Op.NATIVE), ...)), _render_native),
            (pat(Op.GETADDR, (pat.x(Op.INDEX),)), lambda x, values: f"((unsigned long long)&{values[x]})"),
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(bitreverse64({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        if sink.dtype is dtypes.int32:
            lines.append("return 0;")
        decls = dict.fromkeys(
            f"extern {self.render_dtype(n.dtype)} {n.body.arg.code}({', '.join(self.render_dtype(a.dtype) for a in n.inputs) or 'void'});"
            for n in nodes
            if n.op is Op.CALL and not n.body.arg.inline
        )
        return "\n".join([
            _PRELUDE,
            *decls,
            f"REN_KERNEL {self.render_dtype(sink.dtype)} {sink.arg.name}({', '.join(params)}) {{",
            *(f"  static const {decl}" for decl in tables),
            *(f"  {line}" for line in lines),
            "}\n",
        ])


renderer = CRenderer()
