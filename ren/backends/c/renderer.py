from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules


_PRELUDE = """\
#include <stdbool.h>

static inline unsigned long long ren_bitreverse64(unsigned long long x) {
  x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
  x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
  x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
  return __builtin_bswap64(x);
}
"""


class CRenderer(CStyleRenderer):
    supported_dtypes = frozenset({dtypes.bool, dtypes.index, dtypes.uint32, dtypes.uint64, dtypes.uint128})
    _rules = (
        rules([
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(ren_bitreverse64({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        return "\n".join([
            _PRELUDE,
            *(f"static const {decl}" for decl in tables),
            f"void {sink.arg.name}({params}) {{",
            f"  for (unsigned long long idx = 0; idx < {sink.arg.ring.storage_size}ULL; idx++) {{",
            *(f"    {line}" for line in lines),
            "  }",
            "}\n",
        ])
