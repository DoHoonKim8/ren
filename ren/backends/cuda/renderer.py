from functools import cache

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import Op
from ren.ir.ranges import iteration_size
from ren.ir.node import Node
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules

from . import lowering
from .compiler import CUDACompiler


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


class CUDARenderer(CStyleRenderer):
    supports_gidx = True
    supported_dtypes = CStyleRenderer.supported_dtypes | {dtypes.uint128}
    _rules = (
        rules([
            (pat(Op.GIDX), lambda values: "idx"),
            # A register is local to the thread, so only buffer reads go through __ldg.
            (pat.ptr(Op.INDEX, (pat(Op.BUFFER).unwrap(Op.AFTER), pat())).load(), lambda ptr, values: values[ptr]),
            (pat.ptr.load(), lambda ptr, values: f"__ldg(&{values[ptr]})"),
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(__brevll({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def __init__(self, arch: str, *, debug: bool = False):
        self.compiler = CUDACompiler(arch, debug=debug)
        self.call_lowering = lowering.call_lowering(arch)

    def render(self, nodes: tuple[Node, ...]) -> str:
        sink = nodes[-1]
        tables, params, lines = self.render_body(nodes)
        arrays = "\n".join(f"__device__ constexpr {decl}" for decl in tables)
        return "\n".join([
            '#include "common.cuh"',
            arrays,
            f'extern "C" __global__ void {sink.arg.name}({", ".join(params)}) {{',
            f"  unsigned long long idx = {_THREAD_IDX_1D};",
            f"  if (idx >= {iteration_size(nodes)}ULL) return;",
            *(f"  {line}" for line in lines),
            "}\n",
        ])


cuda_renderer = cache(CUDARenderer)
