from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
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


class CRenderer(CStyleRenderer):
    compiler = CCompiler()
    call_lowering = lowering.call_lowering
    supports_gidx = False
    supported_dtypes = CStyleRenderer.supported_dtypes | {dtypes.uint128}
    _rules = (
        rules([
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(bitreverse64({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        return "\n".join([
            _PRELUDE,
            f"REN_KERNEL void {sink.arg.name}({', '.join(params)}) {{",
            *(f"  static const {decl}" for decl in tables),
            *(f"  {line}" for line in lines),
            "}\n",
        ])


renderer = CRenderer()
