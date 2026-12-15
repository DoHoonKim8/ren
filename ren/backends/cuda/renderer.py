from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.node import Node
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


class CUDARenderer(CStyleRenderer):
    supported_dtypes = frozenset({dtypes.bool, dtypes.index, dtypes.uint32, dtypes.uint64, dtypes.uint128})
    _rules = (
        rules([
            # A register is local to the thread, so only buffer reads go through __ldg.
            (pat.ptr(Op.INDEX, (pat(Op.BUFFER).unwrap(Op.AFTER), pat())).load(), lambda ptr, values: values[ptr]),
            (pat.ptr.load(), lambda ptr, values: f"__ldg(&{values[ptr]})"),
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(__brevll({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        arrays = "\n".join(f"__device__ constexpr {decl}" for decl in tables)
        return "\n".join([
            '#include "common.cuh"',
            arrays,
            f'extern "C" __global__ void {sink.arg.name}({params}) {{',
            f"  unsigned long long idx = {_THREAD_IDX_1D};",
            f"  if (idx >= {sink.arg.ring.storage_size}ULL) return;",
            *(f"  {line}" for line in lines),
            "}\n",
        ])
