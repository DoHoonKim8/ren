from functools import cache

from ren.dtype import dtypes
from ren.engine.pattern import pat, rules
from ren.ir import AxisType, Op
from ren.ir.ranges import iteration_size
from ren.ir.node import AddrSpace, Node
from ren.renderer.cstyle import CStyleRenderer, cstyle_rules

from . import lowering
from .compiler import CUDACompiler


_THREAD_IDX_1D = "blockIdx.x * blockDim.x + threadIdx.x"


def _coordinate(n: Node, values) -> str:
    # Widen CUDA's 32-bit coordinates before multiplying them by the stride.
    base = "blockIdx" if n.axis_type is AxisType.GLOBAL else "threadIdx"
    return f"((unsigned long long){base}.{'xyz'[n.axis_id]})"


class CUDARenderer(CStyleRenderer):
    supports_gidx = True
    supports_special = True
    supported_dtypes = CStyleRenderer.supported_dtypes | {dtypes.uint128}
    _rules = (
        rules([
            (pat(Op.GIDX), lambda values: "idx"),
            (pat.n(Op.SPECIAL), _coordinate),
            (pat(Op.BARRIER), lambda values: "__syncthreads()"),
            # Registers and shared arrays are read directly. Only global memory uses __ldg.
            (pat.ptr(Op.INDEX, (pat(Op.BUFFER).unwrap(Op.AFTER), pat())).load(), lambda ptr, values: values[ptr]),
            (pat.ptr.load(), lambda ptr, values: f"__ldg(&{values[ptr]})"),
            (pat.n(Op.BITREVERSE, pat.x), lambda n, x, values: f"(__brevll({values[x]}) >> (64 - {n.arg}))"),
        ])
        + cstyle_rules
    )

    def __init__(self, arch: str, *, debug: bool = False):
        self.compiler = CUDACompiler(arch, debug=debug)
        self.call_lowering = lowering.call_lowering(arch)

    def render_buffer(self, n: Node) -> tuple[str, str]:
        if n.arg.addrspace is AddrSpace.LOCAL:
            name = f"tile{n.arg.slot}"
            return name, f"__shared__ {self.render_dtype(n.dtype)} {name}[{n.arg.size}];"
        return super().render_buffer(n)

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
