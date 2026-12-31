from functools import cache

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import AxisType, Op
from ren.ir.ranges import iteration_size
from ren.ir.node import Node
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules

from . import lowering
from .compiler import CUDACompiler


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


def _coordinate(n: Node, values) -> str:
    if n.axis_type is AxisType.WEAK:
        return "idx"
    # Widen CUDA's 32-bit coordinates before multiplying them by the stride.
    base = "blockIdx" if n.axis_type is AxisType.GLOBAL else "threadIdx"
    return f"((unsigned long long){base}.{'xyz'[n.axis_id]})"


class CUDARenderer(CStyleRenderer):
    supported_special_axes = frozenset({AxisType.WEAK, AxisType.GLOBAL, AxisType.LOCAL})
    supported_dtypes = CStyleRenderer.supported_dtypes | {dtypes.uint128}
    _rules = (
        rules([
            (pat.n(Op.SPECIAL), _coordinate),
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
        if threads := iteration_size(nodes):
            lines[:0] = [f"unsigned long long idx = {_THREAD_IDX_1D};", f"if (idx >= {threads}ULL) return;"]
        arrays = "\n".join(f"__device__ constexpr {decl}" for decl in tables)
        return "\n".join([
            '#include "common.cuh"',
            arrays,
            f'extern "C" __global__ void {sink.arg.name}({", ".join(params)}) {{',
            *(f"  {line}" for line in lines),
            "}\n",
        ])


cuda_renderer = cache(CUDARenderer)
