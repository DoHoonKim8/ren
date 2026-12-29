"""Two-way CUDA output-prime tiling for exact basis conversion."""

from ren.backends.lowering import program
from ren.context import BCONV_SCHEDULE
from ren.engine.rules.rns import bconv_stores
from ren.ir import Node, Op
from ren.ir.node import ParamArg
from ren.renderer.cstyle import CStyleRenderer


def _statements(body: Node) -> str:
    # Normal pointer loads are valid in both address spaces. __ldg is global-only.
    tables, _, lines = CStyleRenderer().render_body(tuple(body.toposort()))
    assert not tables
    return "\n".join(f"    {line}" for line in lines)


def lower_bconv(kernel: Node, out: Node, node: Node) -> Node | None:
    """Each x handles a coefficient, each y writes half the new and half the copied limbs."""
    mode = BCONV_SCHEDULE.value
    if mode == 0:
        return None
    if mode not in (1, 2):
        raise ValueError("BCONV_SCHEDULE must be 0, 1, or 2")

    ring, target = kernel.arg.ring, node.arg.ring
    new = [q not in ring.moduli for q in target.moduli]
    if sum(new) < 2:
        return None  # Quotient or no useful parallelism across new moduli.

    # N is a power of two, so all lanes in the block participate in the barrier.
    width = min(64, ring.n)
    dtype = ring.dtype
    inputs = (out, node.src[0])
    stores, digits = bconv_stores(ring, node.arg, *(Node.param(i, arg) for i, arg in enumerate(inputs)))
    shared = ""
    if mode == 2:
        words = width * len(digits)
        if words * dtype.itemsize > 48 * 1024:
            return None
        # Slot 2 is a block-local array in the rendered fragments only, not a CALL argument.
        buf = Node(Op.PARAM, dtype, arg=ParamArg(2, words))
        lane = Node.gidx(ring.n) & (width - 1)
        ptrs = [buf.index(lane + i * width) for i in range(len(digits))]
        pairs = list(zip(digits, ptrs, strict=True))
        produce = Node.sink(*(ptr.store(value.cast(dtype)) for value, ptr in pairs))
        read = {value: ptr.load().cast(value.dtype) for value, ptr in pairs}
        stores = list(Node.sink(*stores).substitute(read).src)
        shared = f"""
  __shared__ {dtype.name} buf2[{words}];
  if (threadIdx.y == 0) {{
{_statements(produce)}
  }}
  __syncthreads();"""

    # Keep each output at its original address. Split expensive conversions
    # separately so that an embedded range of copied rows cannot skew the work.
    halves: tuple[list[Node], list[Node]] = ([], [])
    for convert in (True, False):
        group = [s for s, flag in zip(stores, new, strict=True) if flag == convert]
        cut = (len(group) + int(convert)) // 2
        halves[0].extend(group[:cut])
        halves[1].extend(group[cut:])

    name = "ren_bconv_shared" if mode == 2 else "ren_bconv_split"
    source = f"""extern "C" __global__ void {name}({dtype.name}* buf0, const {dtype.name}* __restrict__ buf1) {{
  const unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;{shared}
  if (threadIdx.y == 0) {{
{_statements(Node.sink(*halves[0]))}
  }} else {{
{_statements(Node.sink(*halves[1]))}
  }}
}}
"""
    return Node.linear(program(source, name, inputs, outs=(0,), global_size=(ring.n // width,), local_size=(width, 2)))
